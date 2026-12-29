import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Check,
  Eye,
  EyeOff,
  HardDrive,
  Images,
  Loader2,
  Palette,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Sliders,
  Sparkles,
  Star,
  Trash2,
  Wallet,
} from 'lucide-react';
import { DisclosureSection } from './ui/DisclosureSection';
import { MossImageSettingsSection } from './MossImageSettingsSection';
import {
  DEFAULT_IMAGE_GEN_CONFIG as API_DEFAULT_IMAGE_GEN_CONFIG,
  DEFAULT_IMAGE_GEN_PROXY_URL,
  DEFAULT_NEGATIVE_PROMPT,
  FALLBACK_DEFAULT_ARTIST_SLOTS,
  formatImageByteSize,
  imageGenApi,
  type ArtistSlot,
  type ImageGenBackend,
  type ImageGenConfig,
  type ImageGenConfigUpdatePayload,
  type ImageGenQuotaResponse,
  type MossImageBackendConfig,
  type MossLoraCatalogItem,
  type MossLoraCatalogResponse,
  type MossLoraSelection,
  type MossPostConfig,
} from '../lib/imageGenApi';
import {
  MOSS_MAX_LORA_MIX,
  MOSS_MAX_NEGATIVE_PROMPT_LENGTH,
  MOSS_POST_FIELDS,
  evaluateMossSamplingState,
  getMossLoraDefaultStrength,
  isValidMossLoraStrength,
  parseMossSize,
  validateMossCustomSize,
} from '../lib/mossImageHelpers';
import type { Character } from '../lib/types';
import { useAppStore } from '../stores/appStore';

const DEFAULT_IMAGE_GEN_CONFIG: ImageGenConfig = {
  ...API_DEFAULT_IMAGE_GEN_CONFIG,
  nai_native: { ...API_DEFAULT_IMAGE_GEN_CONFIG.nai_native, proxy_url: '' },
  gpt_image: { ...API_DEFAULT_IMAGE_GEN_CONFIG.gpt_image, proxy_url: '' },
  moss_image: {
    ...API_DEFAULT_IMAGE_GEN_CONFIG.moss_image,
    post: {},
    loras: [],
    proxy_url: '',
  },
};

const MAX_ARTIST_SLOTS = 30;

const CARD_CLS =
  'rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] p-4 sm:p-5 shadow-xs space-y-4';
const INSET_CLS =
  'rounded-xl border border-[#EAE2D7] bg-[#FAF7F2]/75 p-3.5 sm:p-4 space-y-3.5';
const LABEL_CLS = 'block text-xs font-medium text-[#5A4F47] mb-1';
const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-w-0 rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-sm text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] disabled:bg-[#F3EFE9] disabled:text-[#9C8F84]';

const pillCls = (active: boolean, compact = false) =>
  `inline-flex items-center gap-1.5 rounded-full border font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer ${
    compact ? 'px-2.5 py-0.5 text-[11px]' : 'px-3 py-1.5 text-xs'
  } ${
    active
      ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs'
      : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
  }`;

export const BACKENDS: Array<{ id: ImageGenBackend; label: string; desc: string }> = [
  { id: 'sta1n', label: 'sta1n 直连', desc: '免代理中文档位' },
  { id: 'nai_native', label: '官方 / 中转 NAI', desc: '原生 / 兼容协议' },
  { id: 'gpt_image', label: 'GPT Image', desc: 'OpenAI 图像接口' },
  { id: 'moss_image', label: 'MOSS Image', desc: '星桥自部署 · LoRA' },
];

export type SecretDraft = Record<
  'sta1nToken' | 'naiKey' | 'naiBackupKey' | 'gptKey' | 'mossKey',
  string
> &
  Record<
    'clearSta1nToken' | 'clearNaiKey' | 'clearNaiBackupKey' | 'clearGptKey' | 'clearMossKey',
    boolean
  >;

export const EMPTY_SECRETS: SecretDraft = {
  sta1nToken: '',
  clearSta1nToken: false,
  naiKey: '',
  clearNaiKey: false,
  naiBackupKey: '',
  clearNaiBackupKey: false,
  gptKey: '',
  clearGptKey: false,
  mossKey: '',
  clearMossKey: false,
};

const toNum = (raw: string, fallback: number, round = false) => {
  const n = Number(raw);
  return raw.trim() !== '' && Number.isFinite(n) ? (round ? Math.round(n) : n) : fallback;
};

const fmtMb = (bytes: number) =>
  `${((Number.isFinite(bytes) && bytes > 0 ? bytes : 0) / (1024 * 1024)).toFixed(2)} MB`;

function getBackendMeta(id: ImageGenBackend) {
  return BACKENDS.find((b) => b.id === id) ?? BACKENDS[0];
}

export function isNaiImageGenBackend(backend: ImageGenBackend): boolean {
  return backend === 'sta1n' || backend === 'nai_native';
}

export function isBackendConfigured(
  cfg: ImageGenConfig,
  secrets: SecretDraft,
  id: ImageGenBackend,
): boolean {
  if (id === 'sta1n') {
    return cfg.sta1n.has_token && !secrets.clearSta1nToken && Boolean(cfg.sta1n.base_url.trim());
  }
  if (id === 'nai_native') return cfg.nai_native.has_api_key && !secrets.clearNaiKey;
  if (id === 'moss_image') return cfg.moss_image.has_api_key && !secrets.clearMossKey;
  return cfg.gpt_image.has_api_key && !secrets.clearGptKey;
}

const TRUSTED_STARBRIDGE_HTTPS_ORIGINS = new Set<string>([
  'https://api.starbridge.zone:443',
  'https://aiapi.starbridge.zone:443',
  'https://ai-api.starbridge.zone:443',
]);

export function normalizeHttpOriginKey(rawUrl: string): string | null {
  const trimmed = typeof rawUrl === 'string' ? rawUrl.trim() : '';
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    const protocol = parsed.protocol.toLowerCase();
    if (protocol !== 'http:' && protocol !== 'https:') return null;
    const host = parsed.hostname.toLowerCase();
    if (!host) return null;
    const port = parsed.port || (protocol === 'https:' ? '443' : '80');
    return `${protocol}//${host}:${port}`;
  } catch {
    return null;
  }
}

export function isSameOrTrustedMossOrigin(savedUrl: string, targetUrl: string): boolean {
  const savedOrigin = normalizeHttpOriginKey(savedUrl);
  const targetOrigin = normalizeHttpOriginKey(targetUrl);
  if (!savedOrigin || !targetOrigin) return false;
  if (savedOrigin === targetOrigin) return true;
  return (
    TRUSTED_STARBRIDGE_HTTPS_ORIGINS.has(savedOrigin) &&
    TRUSTED_STARBRIDGE_HTTPS_ORIGINS.has(targetOrigin)
  );
}

export function isMossCrossOriginKeyRequired(params: {
  savedBaseUrl: string;
  draftBaseUrl: string;
  hasApiKey: boolean;
  apiKeyDraft: string;
  clearApiKey: boolean;
}): boolean {
  if (!params.hasApiKey) return false;
  if (params.clearApiKey || params.apiKeyDraft.trim().length > 0) return false;
  const trimmedSaved = params.savedBaseUrl.trim();
  const trimmedDraft = params.draftBaseUrl.trim();
  if (!trimmedSaved || !trimmedDraft) return false;
  return !isSameOrTrustedMossOrigin(trimmedSaved, trimmedDraft);
}

export function shouldInvalidateMossCatalogOnPatch(
  current: MossImageBackendConfig,
  patch: Partial<MossImageBackendConfig>,
): boolean {
  if (patch.base_url !== undefined && patch.base_url !== current.base_url) return true;
  if (patch.model !== undefined && patch.model !== current.model) return true;
  if (patch.group !== undefined && patch.group !== current.group) return true;
  return false;
}

export interface ReconcileMossLorasResult {
  loras: MossLoraSelection[];
  autoRemappedCount: number;
  unresolvedSlots: number[];
  canCommitCatalogVersion: boolean;
}

export function reconcileMossLorasWithCatalog(
  selected: MossLoraSelection[],
  catalog: MossLoraCatalogResponse,
): ReconcileMossLorasResult {
  if (!catalog || !catalog.ok) {
    return {
      loras: selected,
      autoRemappedCount: 0,
      unresolvedSlots: selected.map((sel) => sel.slot),
      canCommitCatalogVersion: false,
    };
  }
  if (selected.length === 0) {
    return {
      loras: [],
      autoRemappedCount: 0,
      unresolvedSlots: [],
      canCommitCatalogVersion: true,
    };
  }

  const bySlot = new Map<number, MossLoraCatalogItem>();
  const availableByName = new Map<string, MossLoraCatalogItem[]>();
  for (const item of catalog.items) {
    if (!bySlot.has(item.slot)) {
      bySlot.set(item.slot, item);
    }
    const trimmedName = item.name.trim();
    if (item.available && trimmedName) {
      const bucket = availableByName.get(trimmedName);
      if (bucket) {
        bucket.push(item);
      } else {
        availableByName.set(trimmedName, [item]);
      }
    }
  }

  const withCatalogMeta = (sel: MossLoraSelection, item: MossLoraCatalogItem): MossLoraSelection => ({
    ...sel,
    slot: item.slot,
    name: item.name,
    kind: item.kind,
    scope: item.scope,
    edit_format: item.edit_format ?? null,
    max_references: item.max_references ?? null,
  });

  const resolved: Array<MossLoraSelection | null> = new Array(selected.length).fill(null);
  const tentativeRemaps = new Map<number, MossLoraCatalogItem>();
  const fixedSlots = new Set<number>();
  const unresolvedIndices = new Set<number>();

  for (let i = 0; i < selected.length; i += 1) {
    const sel = selected[i];
    const selName = (sel.name ?? '').trim();
    const selKind = (sel.kind ?? '').trim().toLowerCase();
    const kindMatches = (item: MossLoraCatalogItem) =>
      !selKind || item.kind.trim().toLowerCase() === selKind;

    const slotItem = bySlot.get(sel.slot);
    if (selName) {
      if (slotItem && slotItem.available && slotItem.name.trim() === selName && kindMatches(slotItem)) {
        resolved[i] = withCatalogMeta(sel, slotItem);
        fixedSlots.add(sel.slot);
        continue;
      }
      const candidates = (availableByName.get(selName) ?? []).filter(kindMatches);
      if (candidates.length === 1) {
        tentativeRemaps.set(i, candidates[0]);
        continue;
      }
      resolved[i] = sel;
      fixedSlots.add(sel.slot);
      unresolvedIndices.add(i);
    } else {
      if (slotItem && slotItem.available && kindMatches(slotItem)) {
        resolved[i] = withCatalogMeta(sel, slotItem);
        fixedSlots.add(sel.slot);
      } else {
        resolved[i] = sel;
        fixedSlots.add(sel.slot);
        unresolvedIndices.add(i);
      }
    }
  }

  // Iteratively demote any tentative remap whose target slot collides with a fixed slot
  // or another tentative remap, so slot swaps (e.g. 1<->2) succeed while collisions stay safe.
  let changed = true;
  while (changed && tentativeRemaps.size > 0) {
    changed = false;
    const targetCounts = new Map<number, number>();
    for (const candidate of tentativeRemaps.values()) {
      targetCounts.set(candidate.slot, (targetCounts.get(candidate.slot) ?? 0) + 1);
    }
    for (const [idx, candidate] of Array.from(tentativeRemaps.entries())) {
      if (fixedSlots.has(candidate.slot) || (targetCounts.get(candidate.slot) ?? 0) > 1) {
        tentativeRemaps.delete(idx);
        resolved[idx] = selected[idx];
        fixedSlots.add(selected[idx].slot);
        unresolvedIndices.add(idx);
        changed = true;
      }
    }
  }

  let autoRemappedCount = 0;
  for (const [idx, candidate] of tentativeRemaps.entries()) {
    resolved[idx] = withCatalogMeta(selected[idx], candidate);
    autoRemappedCount += 1;
  }

  const unresolvedSlots: number[] = [];
  for (let i = 0; i < selected.length; i += 1) {
    if (unresolvedIndices.has(i)) {
      unresolvedSlots.push(selected[i].slot);
    }
  }

  return {
    loras: resolved.map((entry, idx) => entry ?? selected[idx]),
    autoRemappedCount,
    unresolvedSlots,
    canCommitCatalogVersion: unresolvedSlots.length === 0,
  };
}

export function acceptDriftedMossLora(
  mossCfg: MossImageBackendConfig,
  slot: number,
  item: MossLoraCatalogItem,
  catalog: MossLoraCatalogResponse | null,
): MossImageBackendConfig {
  const replacement: MossLoraSelection = {
    slot: item.slot,
    strength: getMossLoraDefaultStrength(item),
    name: item.name,
    kind: item.kind,
    scope: item.scope,
    edit_format: item.edit_format ?? null,
    max_references: item.max_references ?? null,
  };
  let found = false;
  const updatedLoras = mossCfg.loras.map((sel) => {
    if (sel.slot !== slot) return sel;
    found = true;
    return replacement;
  });
  if (!found) return mossCfg;

  if (catalog?.ok) {
    const check = reconcileMossLorasWithCatalog(updatedLoras, catalog);
    return {
      ...mossCfg,
      loras: check.loras,
      lora_catalog_version:
        check.canCommitCatalogVersion && catalog.catalog_version
          ? catalog.catalog_version
          : mossCfg.lora_catalog_version,
    };
  }
  return {
    ...mossCfg,
    loras: updatedLoras,
  };
}

export function applyMossLorasPatchWithCatalogSync(
  mossCfg: MossImageBackendConfig,
  nextLoras: MossLoraSelection[],
  catalog: MossLoraCatalogResponse | null,
): MossImageBackendConfig {
  if (catalog?.ok) {
    const check = reconcileMossLorasWithCatalog(nextLoras, catalog);
    return {
      ...mossCfg,
      loras: check.loras,
      lora_catalog_version:
        check.canCommitCatalogVersion && catalog.catalog_version
          ? catalog.catalog_version
          : mossCfg.lora_catalog_version,
    };
  }
  return {
    ...mossCfg,
    loras: nextLoras,
  };
}

function cleanMossPostForPayload(post: MossPostConfig | null | undefined): MossPostConfig {
  const cleaned: MossPostConfig = {};
  if (!post || typeof post !== 'object') return cleaned;
  for (const field of MOSS_POST_FIELDS) {
    const val = post[field.key];
    if (typeof val === 'number' && Number.isFinite(val) && val > 0) {
      cleaned[field.key] = Math.min(1, Math.round(val * 10000) / 10000);
    }
  }
  return cleaned;
}

export interface ValidateMossSaveOptions {
  catalog?: MossLoraCatalogResponse | null;
  customSizeError?: string | null;
  crossOriginNeedsKey?: boolean;
}

export function validateMossConfigBeforeSave(
  mossCfg: MossImageBackendConfig,
  opts?: ValidateMossSaveOptions,
): string | null {
  if (opts?.crossOriginNeedsKey) {
    return 'MOSS Image 接口已切换到新站点，请先填写新站点的 API Key 或勾选清除旧密钥后再保存';
  }

  if (opts?.customSizeError) {
    return `MOSS Image 自定义尺寸不合法：${opts.customSizeError}`;
  }

  const parsedSize = parseMossSize(mossCfg.size);
  if (!parsedSize) {
    return 'MOSS Image 输出尺寸格式无效，请使用 16 倍数宽高格式（如 768x1024）';
  }
  const sizeCheck = validateMossCustomSize(parsedSize.width, parsedSize.height);
  if (!sizeCheck.valid) {
    return `MOSS Image 自定义尺寸不合法：${sizeCheck.error ?? '请检查 16 对齐与像素范围'}`;
  }

  const sampling = evaluateMossSamplingState(mossCfg, { isEdit: false });
  if (sampling.overBudget) {
    const hint = sampling.suggestedTier
      ? `，请一键切到 ${sampling.suggestedTier} 档或调低步数 / CFG`
      : '，请降低步数 / CFG 或改用一阶采样器';
    return `MOSS Image 算力超限（当前 W=${sampling.work} > ${sampling.tier} 档上限 ${sampling.budget}）${hint}`;
  }

  if (mossCfg.negative_prompt.length > MOSS_MAX_NEGATIVE_PROMPT_LENGTH) {
    return `MOSS Image 自定义负面提示词不能超过 ${MOSS_MAX_NEGATIVE_PROMPT_LENGTH} 字符`;
  }

  if (mossCfg.loras.length > MOSS_MAX_LORA_MIX) {
    return `MOSS Image LoRA 最多同时混用 ${MOSS_MAX_LORA_MIX} 项`;
  }

  let editCount = 0;
  for (const lora of mossCfg.loras) {
    if (lora.kind === 'edit') editCount += 1;
    if (!isValidMossLoraStrength(lora.strength, lora.kind)) {
      return lora.kind === 'edit'
        ? `MOSS Image 人物一致性编辑 LoRA #${lora.slot} 权重须大于 0 且不超过 2`
        : `MOSS Image LoRA #${lora.slot} 权重须在 -2 至 2 之间且不能为 0`;
    }
  }
  if (editCount > 1) {
    return 'MOSS Image 人物一致性编辑 LoRA 每次最多选择 1 个';
  }

  if (opts?.catalog?.ok) {
    const reconciled = reconcileMossLorasWithCatalog(mossCfg.loras, opts.catalog);
    if (reconciled.unresolvedSlots.length > 0) {
      return `存在已变更或不可用的 LoRA 槽位（${reconciled.unresolvedSlots.map((s) => `#${s}`).join('、')}），请先确认替换或移除后再保存`;
    }
    if (reconciled.autoRemappedCount > 0) {
      return `存在 ${reconciled.autoRemappedCount} 项尚未同步新槽号的 MOSS LoRA，请先刷新或确认 LoRA 目录后再保存`;
    }
  }

  return null;
}

export function buildImageGenUpdatePayload(
  draft: ImageGenConfig,
  secrets: SecretDraft,
): ImageGenConfigUpdatePayload {
  return {
    enabled: draft.enabled,
    active_backend: draft.active_backend,
    cache_max_mb: draft.cache_max_mb,
    request_timeout: draft.request_timeout,
    sta1n: {
      base_url: draft.sta1n.base_url.trim(),
      model: draft.sta1n.model.trim(),
      size_tier: draft.sta1n.size_tier,
      bypass_system_proxy: draft.sta1n.bypass_system_proxy,
      ...(secrets.clearSta1nToken
        ? { clear_token: true }
        : secrets.sta1nToken.trim()
          ? { token: secrets.sta1nToken.trim() }
          : {}),
    },
    nai_native: {
      base_url: draft.nai_native.base_url.trim(),
      model: draft.nai_native.model.trim(),
      protocol_mode: draft.nai_native.protocol_mode,
      proxy_url: draft.nai_native.proxy_url.trim(),
      enable_fallback: draft.nai_native.enable_fallback,
      backup_base_url: draft.nai_native.backup_base_url.trim(),
      enable_char_reference: draft.nai_native.enable_char_reference,
      enable_user_char_reference: draft.nai_native.enable_user_char_reference,
      char_reference_strength: draft.nai_native.char_reference_strength,
      char_reference_fidelity: draft.nai_native.char_reference_fidelity,
      ...(secrets.clearNaiKey
        ? { clear_api_key: true }
        : secrets.naiKey.trim()
          ? { api_key: secrets.naiKey.trim() }
          : {}),
      ...(secrets.clearNaiBackupKey
        ? { clear_backup_api_key: true }
        : secrets.naiBackupKey.trim()
          ? { backup_api_key: secrets.naiBackupKey.trim() }
          : {}),
    },
    gpt_image: {
      base_url: draft.gpt_image.base_url.trim(),
      model: draft.gpt_image.model.trim(),
      api_mode: draft.gpt_image.api_mode,
      size: draft.gpt_image.size,
      quality: draft.gpt_image.quality,
      output_format: draft.gpt_image.output_format,
      background: draft.gpt_image.background,
      proxy_url: draft.gpt_image.proxy_url.trim(),
      ...(secrets.clearGptKey
        ? { clear_api_key: true }
        : secrets.gptKey.trim()
          ? { api_key: secrets.gptKey.trim() }
          : {}),
    },
    moss_image: {
      base_url: draft.moss_image.base_url.trim(),
      model: draft.moss_image.model.trim(),
      group: draft.moss_image.group.trim(),
      size: draft.moss_image.size.trim(),
      quality: draft.moss_image.quality,
      quality_preset: draft.moss_image.quality_preset,
      negative_preset: draft.moss_image.negative_preset,
      negative_prompt: draft.moss_image.negative_prompt,
      seed: draft.moss_image.seed,
      steps: draft.moss_image.steps,
      cfg: draft.moss_image.cfg,
      shift: draft.moss_image.shift,
      sampler: draft.moss_image.sampler.trim(),
      scheduler: draft.moss_image.scheduler.trim(),
      detail_amount: draft.moss_image.detail_amount,
      post: cleanMossPostForPayload(draft.moss_image.post),
      edit_strength: draft.moss_image.edit_strength,
      auto_high_on_edit: draft.moss_image.auto_high_on_edit,
      enable_char_reference: draft.moss_image.enable_char_reference,
      enable_user_char_reference: draft.moss_image.enable_user_char_reference,
      loras: draft.moss_image.loras.map((item) => ({
        slot: item.slot,
        strength: item.strength,
        name: item.name ?? '',
        kind: item.kind ?? 'standard',
        scope: item.scope ?? 'public',
        edit_format: item.edit_format ?? '',
        max_references: item.max_references ?? null,
      })),
      lora_catalog_version: draft.moss_image.lora_catalog_version.trim(),
      proxy_url: draft.moss_image.proxy_url.trim(),
      ...(secrets.clearMossKey
        ? { clear_api_key: true }
        : secrets.mossKey.trim()
          ? { api_key: secrets.mossKey.trim() }
          : {}),
    },
    artist_preset: draft.artist_preset,
    custom_artist: draft.custom_artist,
    enable_artist_slots: draft.enable_artist_slots,
    artist_slots: draft.artist_slots.map((slot) => ({
      id: slot.id,
      name: slot.name.trim(),
      model: slot.model.trim(),
      artists: slot.artists,
    })),
    active_artist_slot: draft.active_artist_slot,
    negative_prompt: draft.negative_prompt,
    resolution: draft.resolution,
    steps: draft.steps,
    scale: draft.scale,
    cfg_rescale: draft.cfg_rescale,
    sampler: draft.sampler,
    noise_schedule: draft.noise_schedule,
    seed: draft.seed,
  };
}

function createNextSlotId(slots: ArtistSlot[]): string {
  const existing = new Set(slots.map((s) => s.id));
  let seq = slots.length + 1;
  while (existing.has(`slot_${seq}`)) seq += 1;
  return `slot_${seq}`;
}

function SecretInput(p: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  hasSecret: boolean;
  hint: string | null;
  clear: boolean;
  onClearChange: (v: boolean) => void;
  placeholder: string;
  testId?: string;
}) {
  const [show, setShow] = useState(false);
  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
        <span className="text-xs font-medium text-[#5A4F47]">{p.label}</span>
        <span
          className={`text-[11px] px-2 py-0.5 rounded-full ${
            p.clear
              ? 'bg-[#FDF0EF] text-[#A63530]'
              : p.hasSecret
                ? 'bg-[#ECF4EE] text-[#355A44]'
                : 'bg-[#F3EFE9] text-[#7D7066]'
          }`}
        >
          {p.clear ? '保存后清除' : p.hasSecret ? `已保存 ${p.hint ?? '密文'}` : '未配置'}
        </span>
      </div>
      <div className="relative">
        <input
          type={show ? 'text' : 'password'}
          data-testid={p.testId}
          value={p.value}
          disabled={p.clear}
          autoComplete="new-password"
          onChange={(e) => p.onChange(e.target.value)}
          placeholder={p.hasSecret ? '留空保留已存密钥，输入新值覆盖' : p.placeholder}
          className={`${INPUT_CLS} pr-9`}
        />
        <button
          type="button"
          onClick={() => setShow((v) => !v)}
          aria-pressed={show}
          aria-label={show ? '隐藏密钥' : '显示密钥'}
          className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-0.5 text-[#9C8F84] hover:text-[#2C2520] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] cursor-pointer"
        >
          {show ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
        </button>
      </div>
      {p.hasSecret && (
        <label className="mt-1 inline-flex items-center gap-1.5 text-[11px] text-[#7D7066] cursor-pointer select-none">
          <input
            type="checkbox"
            checked={p.clear}
            onChange={(e) => {
              p.onClearChange(e.target.checked);
              if (e.target.checked) p.onChange('');
            }}
            className="rounded border-[#D4C8B8] text-[#C86D4E] focus:ring-[#C86D4E]"
          />
          清除已保存密钥
        </label>
      )}
    </div>
  );
}

function ProxyInput({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const trimmed = value.trim();
  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-1 mb-1">
        <label className="text-xs font-medium text-[#5A4F47]">代理地址 (proxy_url)</label>
        <p className="text-[11px] text-[#8C7F74]">默认留空直连；仅当服务器无法直连海外接口时按需填写本地代理。</p>
        <div className="flex flex-wrap gap-1">
          <button
            type="button"
            onClick={() => onChange(DEFAULT_IMAGE_GEN_PROXY_URL)}
            className={pillCls(trimmed === DEFAULT_IMAGE_GEN_PROXY_URL, true)}
          >
            本地 SOCKS5 代理 (127.0.0.1:1080)
          </button>
          <button type="button" onClick={() => onChange('')} className={pillCls(!trimmed, true)}>
            直连
          </button>
        </div>
      </div>
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="留空直连，如 socks5h://127.0.0.1:1080"
        className={INPUT_CLS}
      />
    </div>
  );
}

function SelectField({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: Array<string | { value: string; label: string }>;
  onChange: (v: string) => void;
}) {
  const items = options.map((o) => (typeof o === 'string' ? { value: o, label: o } : o));
  const full =
    value && !items.some((i) => i.value === value) ? [{ value, label: value }, ...items] : items;
  return (
    <div className="min-w-0">
      <label className={LABEL_CLS}>{label}</label>
      <select value={value} onChange={(e) => onChange(e.target.value)} className={INPUT_CLS}>
        {full.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

function NumField(p: {
  label: string;
  value: number;
  onChange: (n: number) => void;
  min?: number;
  max?: number;
  step?: number;
  round?: boolean;
  disabled?: boolean;
  testId?: string;
  className?: string;
}) {
  const inputId = useId();
  return (
    <div className={`min-w-0 ${p.className ?? ''}`}>
      <label htmlFor={inputId} className={LABEL_CLS}>
        {p.label}
      </label>
      <input
        id={inputId}
        type="number"
        data-testid={p.testId}
        min={p.min}
        max={p.max}
        step={p.step}
        disabled={p.disabled}
        value={p.value}
        onChange={(e) => p.onChange(toNum(e.target.value, p.value, p.round))}
        className={INPUT_CLS}
      />
    </div>
  );
}

export function ImageGenSettingsPanel({ characters: _characters }: { characters?: Character[] }) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const charRefToggleId = useId();
  const charRefDescId = useId();
  const userCharRefToggleId = useId();
  const userCharRefDescId = useId();

  const [draft, setDraft] = useState<ImageGenConfig>(DEFAULT_IMAGE_GEN_CONFIG);
  const [savedActiveBackend, setSavedActiveBackend] = useState<ImageGenBackend>(
    DEFAULT_IMAGE_GEN_CONFIG.active_backend,
  );
  const [savedMossBaseUrl, setSavedMossBaseUrl] = useState<string>(
    DEFAULT_IMAGE_GEN_CONFIG.moss_image.base_url,
  );
  const [editingBackend, setEditingBackend] = useState<ImageGenBackend>(
    DEFAULT_IMAGE_GEN_CONFIG.active_backend,
  );
  const [secrets, setSecrets] = useState<SecretDraft>(EMPTY_SECRETS);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [clearingCache, setClearingCache] = useState(false);
  const [artistSlotsOpen, setArtistSlotsOpen] = useState(false);
  const [quotaLoading, setQuotaLoading] = useState(false);
  const [quotaResult, setQuotaResult] = useState<ImageGenQuotaResponse | null>(null);
  const [mossCatalog, setMossCatalog] = useState<MossLoraCatalogResponse | null>(null);
  const [mossLorasLoading, setMossLorasLoading] = useState(false);
  const [mossLorasError, setMossLorasError] = useState<string | null>(null);
  const [mossCustomSizeError, setMossCustomSizeError] = useState<string | null>(null);
  const mossFetchSeqRef = useRef(0);

  const invalidateMossCatalog = useCallback(() => {
    mossFetchSeqRef.current += 1;
    setMossCatalog(null);
    setMossLorasError(null);
    setMossLorasLoading(false);
  }, []);

  const loadConfig = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    invalidateMossCatalog();
    setMossCustomSizeError(null);
    try {
      const cfg = await imageGenApi.getConfig();
      setDraft(cfg);
      setSavedActiveBackend(cfg.active_backend);
      setSavedMossBaseUrl(cfg.moss_image.base_url);
      setEditingBackend(cfg.active_backend);
      setSecrets(EMPTY_SECRETS);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : '加载生图配置失败');
      pushApiError(err, '加载生图配置失败');
    } finally {
      setLoading(false);
    }
  }, [invalidateMossCatalog, pushApiError]);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig]);

  const patchSta1n = (u: Partial<ImageGenConfig['sta1n']>) =>
    setDraft((p) => ({ ...p, sta1n: { ...p.sta1n, ...u } }));
  const patchNai = (u: Partial<ImageGenConfig['nai_native']>) =>
    setDraft((p) => ({ ...p, nai_native: { ...p.nai_native, ...u } }));
  const patchGpt = (u: Partial<ImageGenConfig['gpt_image']>) =>
    setDraft((p) => ({ ...p, gpt_image: { ...p.gpt_image, ...u } }));
  const patchMoss = (u: Partial<ImageGenConfig['moss_image']>) => {
    const invalidates = shouldInvalidateMossCatalogOnPatch(draft.moss_image, u);
    if (invalidates) {
      invalidateMossCatalog();
    }
    const activeCatalog = invalidates ? null : mossCatalog;
    setDraft((p) => {
      const merged: MossImageBackendConfig = { ...p.moss_image, ...u };
      const nextMoss =
        u.loras !== undefined
          ? applyMossLorasPatchWithCatalogSync(merged, u.loras, activeCatalog)
          : merged;
      return { ...p, moss_image: nextMoss };
    });
  };

  const handleAcceptDriftedLora = useCallback(
    (slot: number, item: MossLoraCatalogItem) => {
      setDraft((prev) => ({
        ...prev,
        moss_image: acceptDriftedMossLora(prev.moss_image, slot, item, mossCatalog),
      }));
      pushToast({
        type: 'info',
        message: `已确认将槽位 #${slot} 替换为「${item.name}」`,
      });
    },
    [mossCatalog, pushToast],
  );

  const mossCrossOriginNeedsKey = isMossCrossOriginKeyRequired({
    savedBaseUrl: savedMossBaseUrl,
    draftBaseUrl: draft.moss_image.base_url,
    hasApiKey: draft.moss_image.has_api_key,
    apiKeyDraft: secrets.mossKey,
    clearApiKey: secrets.clearMossKey,
  });

  const handleAddSlot = () => {
    setDraft((prev) => {
      if (prev.artist_slots.length >= MAX_ARTIST_SLOTS) return prev;
      const id = createNextSlotId(prev.artist_slots);
      const nextSlot: ArtistSlot = {
        id,
        name: `自定义画风 ${prev.artist_slots.length + 1}`,
        model: '',
        artists: '',
      };
      return {
        ...prev,
        artist_slots: [...prev.artist_slots, nextSlot],
      };
    });
  };

  const handleUpdateSlot = (slotId: string, patch: Partial<Omit<ArtistSlot, 'id'>>) => {
    setDraft((prev) => ({
      ...prev,
      artist_slots: prev.artist_slots.map((slot) =>
        slot.id === slotId ? { ...slot, ...patch } : slot,
      ),
    }));
  };

  const handleDeleteSlot = (slotId: string) => {
    setDraft((prev) => {
      if (prev.artist_slots.length <= 1) return prev;
      const remaining = prev.artist_slots.filter((slot) => slot.id !== slotId);
      const nextActive =
        prev.active_artist_slot === slotId
          ? (remaining[0]?.id ?? '')
          : prev.active_artist_slot;
      return {
        ...prev,
        artist_slots: remaining,
        active_artist_slot: nextActive,
      };
    });
  };

  const handleResetDefaultSlots = () => {
    setDraft((prev) => {
      const defaults = (
        prev.presets.default_artist_slots.length > 0
          ? prev.presets.default_artist_slots
          : FALLBACK_DEFAULT_ARTIST_SLOTS
      ).map((slot) => ({ ...slot }));
      return {
        ...prev,
        artist_slots: defaults,
        active_artist_slot: defaults[0]?.id ?? '1',
      };
    });
    pushToast({ type: 'info', message: '已恢复 6 套内置画风槽位，点击「保存生图配置」后生效' });
  };

  const buildPayload = useCallback(
    (): ImageGenConfigUpdatePayload => buildImageGenUpdatePayload(draft, secrets),
    [draft, secrets],
  );

  const isEditingNaiBackend = isNaiImageGenBackend(editingBackend);

  const handleSave = async () => {
    const mossErr = validateMossConfigBeforeSave(draft.moss_image, {
      catalog: mossCatalog,
      customSizeError: mossCustomSizeError,
      crossOriginNeedsKey: mossCrossOriginNeedsKey,
    });
    if (mossErr) {
      pushToast({ type: 'error', message: mossErr });
      return;
    }
    if (draft.enable_artist_slots) {
      const revealNaiArtistSlots = () => {
        if (!isEditingNaiBackend) {
          setEditingBackend(draft.active_backend === 'nai_native' ? 'nai_native' : 'sta1n');
        }
        setArtistSlotsOpen(true);
      };
      if (draft.artist_slots.length === 0) {
        revealNaiArtistSlots();
        pushToast({ type: 'error', message: '至少需要保留 1 个画风槽位' });
        return;
      }
      const emptySlot = draft.artist_slots.find((slot) => !slot.name.trim());
      if (emptySlot) {
        revealNaiArtistSlots();
        pushToast({ type: 'error', message: '请为所有画风槽位填写名称后再保存' });
        return;
      }
    }
    setSaving(true);
    try {
      const updated = await imageGenApi.updateConfig(buildPayload());
      setDraft(updated);
      setSavedActiveBackend(updated.active_backend);
      setSavedMossBaseUrl(updated.moss_image.base_url);
      setSecrets(EMPTY_SECRETS);
      pushToast({ type: 'success', message: '生图引擎配置已保存' });
    } catch (err) {
      pushApiError(err, '保存生图配置失败');
    } finally {
      setSaving(false);
    }
  };

  const handleFetchMossLoras = async (): Promise<MossLoraCatalogResponse> => {
    const trimmedKey = secrets.mossKey.trim();
    const crossOriginMissingKey =
      draft.moss_image.has_api_key &&
      !trimmedKey &&
      !isSameOrTrustedMossOrigin(savedMossBaseUrl, draft.moss_image.base_url);
    if (crossOriginMissingKey) {
      const msg = '目标接口地址与已保存密钥的站点不同，请先填写新站点的 API Key 再拉取 LoRA 目录';
      setMossLorasError(msg);
      pushToast({ type: 'error', message: msg });
      return {
        ok: false,
        model: draft.moss_image.model.trim() || 'moss-image',
        group: draft.moss_image.group.trim(),
        catalog_version: '',
        max_mix: MOSS_MAX_LORA_MIX,
        total: 0,
        public_count: 0,
        hidden_count: 0,
        edit_count: 0,
        items: [],
        message: msg,
      };
    }

    const seq = ++mossFetchSeqRef.current;
    setMossLorasLoading(true);
    setMossLorasError(null);
    try {
      const res = await imageGenApi.fetchMossLoras({
        base_url: draft.moss_image.base_url.trim() || undefined,
        model: draft.moss_image.model.trim() || undefined,
        group: draft.moss_image.group.trim(),
        proxy_url: draft.moss_image.proxy_url.trim(),
        ...(trimmedKey ? { api_key: trimmedKey } : {}),
      });
      if (seq !== mossFetchSeqRef.current) {
        return res;
      }
      if (res.ok) {
        setMossCatalog(res);
        const reconciledPreview = reconcileMossLorasWithCatalog(draft.moss_image.loras, res);
        setDraft((prev) => {
          const reconciled = reconcileMossLorasWithCatalog(prev.moss_image.loras, res);
          return {
            ...prev,
            moss_image: {
              ...prev.moss_image,
              loras: reconciled.loras,
              lora_catalog_version:
                reconciled.canCommitCatalogVersion && res.catalog_version
                  ? res.catalog_version
                  : prev.moss_image.lora_catalog_version,
            },
          };
        });
        if (reconciledPreview.unresolvedSlots.length > 0) {
          pushToast({
            type: 'info',
            message: `已拉取 MOSS LoRA 目录共 ${res.total} 项（公共 ${res.public_count} · 隐藏扩展 ${res.hidden_count} · 人物一致性 ${res.edit_count}）；注意：有 ${reconciledPreview.unresolvedSlots.length} 项已选 LoRA 槽位（${reconciledPreview.unresolvedSlots.map((s) => `#${s}`).join('、')}）已变更或不可用，请确认替换或移除后再保存`,
          });
        } else if (reconciledPreview.autoRemappedCount > 0) {
          pushToast({
            type: 'success',
            message: `已拉取 MOSS LoRA 目录共 ${res.total} 项（公共 ${res.public_count} · 隐藏扩展 ${res.hidden_count} · 人物一致性 ${res.edit_count}），已按名称自动迁移 ${reconciledPreview.autoRemappedCount} 项重排槽位`,
          });
        } else {
          pushToast({
            type: 'success',
            message: `已拉取 MOSS LoRA 目录共 ${res.total} 项（公共 ${res.public_count} · 隐藏扩展 ${res.hidden_count} · 人物一致性 ${res.edit_count}）`,
          });
        }
      } else {
        const msg = res.message || '拉取 MOSS LoRA 目录失败';
        setMossLorasError(msg);
        pushToast({ type: 'error', message: msg });
      }
      return res;
    } catch (err) {
      if (seq !== mossFetchSeqRef.current) {
        return {
          ok: false,
          model: draft.moss_image.model.trim() || 'moss-image',
          group: draft.moss_image.group.trim(),
          catalog_version: '',
          max_mix: MOSS_MAX_LORA_MIX,
          total: 0,
          public_count: 0,
          hidden_count: 0,
          edit_count: 0,
          items: [],
          message: '',
        };
      }
      const msg = err instanceof Error ? err.message : '拉取 MOSS LoRA 目录失败';
      setMossLorasError(msg);
      pushApiError(err, '拉取 MOSS LoRA 目录失败');
      throw err;
    } finally {
      if (seq === mossFetchSeqRef.current) {
        setMossLorasLoading(false);
      }
    }
  };

  const handleClearCache = async () => {
    if (clearingCache) return;
    setClearingCache(true);
    try {
      const res = await imageGenApi.clearAssets();
      let refreshed = false;
      try {
        const latest = await imageGenApi.getConfig();
        setDraft((p) => ({
          ...p,
          cache_files: latest.cache_files,
          cache_bytes: latest.cache_bytes,
        }));
        refreshed = true;
      } catch {
        // 刷新统计失败时用接口返回的释放量兜底
      }
      if (!refreshed) {
        setDraft((p) => ({
          ...p,
          cache_files: Math.max(0, p.cache_files - res.deleted_count),
          cache_bytes: Math.max(0, p.cache_bytes - res.freed_bytes),
        }));
      }
      pushToast({
        type: 'success',
        message: `已清空 ${res.deleted_count} 张缓存（释放 ${formatImageByteSize(res.freed_bytes)}）`,
      });
    } catch (err) {
      pushApiError(err, '清空生图缓存失败');
    } finally {
      setClearingCache(false);
    }
  };

  const handleQueryQuota = async () => {
    setQuotaLoading(true);
    try {
      setQuotaResult(
        await imageGenApi.queryQuota({
          base_url: draft.sta1n.base_url.trim() || undefined,
          bypass_system_proxy: draft.sta1n.bypass_system_proxy,
          ...(secrets.sta1nToken.trim() ? { token: secrets.sta1nToken.trim() } : {}),
        }),
      );
    } catch (err) {
      setQuotaResult({
        ok: false,
        value: null,
        balance: null,
        enabled: null,
        message: err instanceof Error ? err.message : '查询余额失败',
      });
      pushApiError(err, '查询 sta1n 余额失败');
    } finally {
      setQuotaLoading(false);
    }
  };

  const { presets } = draft;
  const activeBackendMeta = getBackendMeta(draft.active_backend);
  const editingBackendMeta = getBackendMeta(editingBackend);
  const activeChannelHasKey = isBackendConfigured(draft, secrets, draft.active_backend);
  const activeBackendDirty = draft.active_backend !== savedActiveBackend;

  const activeArtistObj = presets.artists.find((a) => a.id === draft.artist_preset);
  const activeSlotObj =
    draft.artist_slots.find((s) => s.id === draft.active_artist_slot) ?? draft.artist_slots[0];

  const artistPresetLabel =
    draft.artist_preset === 'custom'
      ? '自定义画师串'
      : draft.artist_preset === 'none'
        ? '无画师串'
        : activeArtistObj?.label || draft.artist_preset;
  const artistDisclosureSummary = draft.enable_artist_slots
    ? `当前「${activeSlotObj?.name.trim() || '未命名'}」· 共 ${draft.artist_slots.length} 组槽位`
    : `预设：${artistPresetLabel}`;
  const samplingDisclosureSummary = `${draft.resolution} · ${draft.steps} 步 · CFG ${draft.scale} · ${draft.sampler}`;
  const maintenanceDisclosureSummary = `超时 ${draft.request_timeout}s · 缓存 ${draft.cache_files} 张 / ${fmtMb(draft.cache_bytes)}`;
  const naiNetworkSummary = `${draft.nai_native.protocol_mode === 'legacy_openai' ? '兼容协议' : '原生协议'} · ${
    draft.nai_native.proxy_url.trim() ? '已配代理' : '直连'
  }${draft.nai_native.enable_fallback ? ' · 故障转移已开' : ''}`;
  const gptAdvancedSummary = `${draft.gpt_image.api_mode === 'chat_completions' ? 'Chat 兼容' : 'Images API'} · ${draft.gpt_image.output_format.toUpperCase()} · ${
    draft.gpt_image.proxy_url.trim() ? '已配代理' : '直连'
  }`;

  if (loading) {
    return (
      <div className={`${CARD_CLS} flex items-center justify-center py-10 text-sm text-[#7D7066]`}>
        <Loader2 className="w-4 h-4 mr-2 animate-spin text-[#C86D4E]" />
        正在加载生图引擎配置…
      </div>
    );
  }

  return (
    <div className="space-y-4 min-w-0">
      {loadError && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#F3C4C1] bg-[#FDF0EF] px-3.5 py-2.5 text-xs text-[#9E2F2A]">
          <span>配置加载失败：{loadError}</span>
          <button
            type="button"
            onClick={() => void loadConfig()}
            className={`inline-flex items-center gap-1 rounded-lg border border-[#EBC4B5] bg-white px-2.5 py-1 font-medium hover:bg-[#FDF5F4] cursor-pointer ${FOCUS_RING_CLS}`}
          >
            <RefreshCw className="w-3.5 h-3.5" />
            重试
          </button>
        </div>
      )}

      {/* ① 引擎总控与渠道选择卡 */}
      <section className={CARD_CLS}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#2C2520]">
              <Sliders className="w-4 h-4 text-[#C86D4E] shrink-0" />
              ① 引擎总控与渠道选择
            </h2>
            <p className="mt-0.5 text-xs text-[#7D7066]">
              四套渠道密钥与参数独立保存，切换查看配置不会更改默认渠道
            </p>
          </div>
          <label className="inline-flex items-center gap-2 rounded-full border border-[#E8E0D5] bg-[#FAF7F2] px-3 py-1.5 text-xs font-medium text-[#2C2520] cursor-pointer select-none shrink-0">
            <input
              type="checkbox"
              data-testid="imggen-enabled"
              checked={draft.enabled}
              onChange={(e) => setDraft((p) => ({ ...p, enabled: e.target.checked }))}
              className="rounded border-[#D4C8B8] text-[#C86D4E] focus:ring-[#C86D4E]"
            />
            {draft.enabled ? '已启用' : '未启用'}
          </label>
        </div>

        {/* 显式默认生效渠道状态横条 */}
        <div
          data-testid="imggen-active-channel-banner"
          className="rounded-xl border border-[#E8D5C4] bg-[#FAF3EB] px-3.5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
        >
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <span className="text-xs sm:text-sm font-semibold text-[#2C2520] break-words">
              当前默认使用渠道：<span className="text-[#B35B3D]">{activeBackendMeta.label}</span>
            </span>
            <span
              className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                draft.enabled
                  ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                  : 'border-[#E2D9CE] bg-[#F3EFE9] text-[#6E6259]'
              }`}
            >
              {draft.enabled ? '已启用' : '未启用'}
            </span>
            <span
              className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                activeChannelHasKey
                  ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                  : 'border-[#EBC4B5] bg-[#FDF2EE] text-[#9E3F24]'
              }`}
            >
              {activeChannelHasKey ? '已配置密钥' : '未配置密钥'}
            </span>
            {activeBackendDirty && (
              <span className="inline-flex items-center rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2 py-0.5 text-[11px] font-medium text-[#B35B3D]">
                待保存
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <label
              htmlFor="imggen-default-backend-select"
              className="text-xs font-medium text-[#6E6259] whitespace-nowrap"
            >
              默认渠道
            </label>
            <select
              id="imggen-default-backend-select"
              data-testid="imggen-default-backend-select"
              value={draft.active_backend}
              onChange={(e) => {
                const next = e.target.value as ImageGenBackend;
                setDraft((p) => ({ ...p, active_backend: next }));
              }}
              className="rounded-xl border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-xs font-medium text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] cursor-pointer"
            >
              {BACKENDS.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* 渠道配置查看/编辑 Tab（与默认渠道解耦） */}
        <div className="space-y-1.5">
          <div className="text-[11px] text-[#8C7F74]">查看 / 编辑渠道配置</div>
          <div className="flex flex-wrap gap-2">
            {BACKENDS.map((b) => {
              const ready = isBackendConfigured(draft, secrets, b.id);
              const isEditing = editingBackend === b.id;
              const isDefault = draft.active_backend === b.id;
              return (
                <button
                  key={b.id}
                  type="button"
                  data-testid={`imggen-backend-${b.id}`}
                  onClick={() => {
                    setEditingBackend(b.id);
                  }}
                  className={pillCls(isEditing)}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      ready ? 'bg-[#5E836D]' : isEditing ? 'bg-white/60' : 'bg-[#CFC5B8]'
                    }`}
                  />
                  <span>{b.label}</span>
                  <span className="hidden sm:inline text-[11px] opacity-80">· {b.desc}</span>
                  {isDefault && (
                    <span
                      className={`ml-0.5 inline-flex items-center rounded-full px-1.5 py-0.5 text-[10px] font-semibold leading-none ${
                        isEditing
                          ? 'bg-white/20 text-white'
                          : 'bg-[#FCEEE8] text-[#B35B3D] border border-[#E8BFA9]'
                      }`}
                    >
                      默认
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* 渠道参数编辑区 */}
        <div className={INSET_CLS}>
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#E8E0D5]/80">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <span className="text-xs font-semibold text-[#2C2520]">
                {editingBackendMeta.label} · 渠道配置
              </span>
              {editingBackend === draft.active_backend ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-[#C9E0CF] bg-[#ECF4EE] px-2 py-0.5 text-[11px] font-medium text-[#355A44]">
                  <Check className="w-3 h-3" />
                  当前默认渠道
                </span>
              ) : (
                <span className="text-[11px] text-[#8C7F74]">（当前仅查看/编辑，非默认渠道）</span>
              )}
            </div>

            {editingBackend !== draft.active_backend && (
              <button
                type="button"
                data-testid="imggen-set-default-btn"
                onClick={() => {
                  setDraft((p) => ({ ...p, active_backend: editingBackend }));
                }}
                className={`inline-flex items-center gap-1 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3 py-1 text-xs font-medium text-[#B35B3D] transition-colors cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
              >
                <Star className="w-3.5 h-3.5 fill-current" />
                设为默认渠道
              </button>
            )}
          </div>

          {editingBackend === 'sta1n' && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label className={LABEL_CLS}>Base URL</label>
                  <input
                    type="url"
                    value={draft.sta1n.base_url}
                    onChange={(e) => patchSta1n({ base_url: e.target.value })}
                    placeholder="https://nai-relay.example.com"
                    className={INPUT_CLS}
                  />
                </div>
                <SecretInput
                  label="sta1n Token"
                  testId="imggen-sta1n-token"
                  value={secrets.sta1nToken}
                  onChange={(v) => setSecrets((s) => ({ ...s, sta1nToken: v }))}
                  hasSecret={draft.sta1n.has_token}
                  hint={draft.sta1n.token_hint}
                  clear={secrets.clearSta1nToken}
                  onClearChange={(v) => setSecrets((s) => ({ ...s, clearSta1nToken: v }))}
                  placeholder="输入 sta1n 访问 Token"
                />
                <SelectField
                  label="模型选择"
                  value={draft.sta1n.model}
                  options={presets.sta1n_models}
                  onChange={(model) => patchSta1n({ model })}
                />
                <SelectField
                  label="中文尺寸档位"
                  value={draft.sta1n.size_tier}
                  options={presets.sta1n_size_tiers}
                  onChange={(size_tier) => patchSta1n({ size_tier })}
                />
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <label className="inline-flex items-center gap-2 text-xs text-[#5A4F47] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={draft.sta1n.bypass_system_proxy}
                    onChange={(e) => patchSta1n({ bypass_system_proxy: e.target.checked })}
                    className="rounded border-[#D4C8B8] text-[#C86D4E] focus:ring-[#C86D4E]"
                  />
                  绕过系统代理直连（国内中转推荐）
                </label>
                <button
                  type="button"
                  data-testid="imggen-sta1n-quota-btn"
                  disabled={quotaLoading}
                  onClick={() => void handleQueryQuota()}
                  className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] px-3 py-1.5 text-xs font-medium text-[#B35B3D] hover:bg-[#F7DFD3] disabled:opacity-50 cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  {quotaLoading ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Wallet className="w-3.5 h-3.5" />
                  )}
                  查询余额
                </button>
              </div>
              {quotaResult && (
                <div
                  data-testid="imggen-sta1n-quota-result"
                  className={`rounded-xl border px-3 py-2 text-xs ${
                    quotaResult.ok
                      ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                      : 'border-[#F3C4C1] bg-[#FDF0EF] text-[#9E2F2A]'
                  }`}
                >
                  {quotaResult.ok ? (
                    <div className="flex flex-wrap gap-x-4 gap-y-1">
                      {quotaResult.balance !== null && (
                        <span>
                          余额：<strong>{quotaResult.balance}</strong>
                        </span>
                      )}
                      {quotaResult.value !== null && (
                        <span>
                          额度：<strong>{quotaResult.value}</strong>
                        </span>
                      )}
                      {quotaResult.enabled !== null && (
                        <span>
                          状态：<strong>{quotaResult.enabled ? '正常' : '已停用'}</strong>
                        </span>
                      )}
                      {quotaResult.message && <span>{quotaResult.message}</span>}
                    </div>
                  ) : (
                    <span>余额查询失败：{quotaResult.message || '请检查地址与 Token'}</span>
                  )}
                </div>
              )}
            </div>
          )}

          {editingBackend === 'nai_native' && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="min-w-0 sm:col-span-2">
                  <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
                    <label className="text-xs font-medium text-[#5A4F47]">Base URL</label>
                    <div className="flex flex-wrap gap-1">
                      {presets.nai_relay_urls.map((r) => (
                        <button
                          key={r.id}
                          type="button"
                          onClick={() => patchNai({ base_url: r.base_url })}
                          className={pillCls(
                            draft.nai_native.base_url.trim().replace(/\/+$/, '') ===
                              r.base_url.replace(/\/+$/, ''),
                            true,
                          )}
                        >
                          {r.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <input
                    type="url"
                    value={draft.nai_native.base_url}
                    onChange={(e) => patchNai({ base_url: e.target.value })}
                    placeholder="https://image.novelai.net 或自定义中转地址 https://nai-relay.example.com"
                    className={INPUT_CLS}
                  />
                </div>
                <SecretInput
                  label="NAI API Key"
                  testId="imggen-nai-api-key"
                  value={secrets.naiKey}
                  onChange={(v) => setSecrets((s) => ({ ...s, naiKey: v }))}
                  hasSecret={draft.nai_native.has_api_key}
                  hint={draft.nai_native.api_key_hint}
                  clear={secrets.clearNaiKey}
                  onClearChange={(v) => setSecrets((s) => ({ ...s, clearNaiKey: v }))}
                  placeholder="pst-... 或中转站密钥"
                />
                <SelectField
                  label="模型选择"
                  value={draft.nai_native.model}
                  options={presets.nai_models}
                  onChange={(model) => patchNai({ model })}
                />
              </div>
              <div className="border-t border-[#E8E0D5]/80 pt-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                    <Sparkles className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>NAI 角色参考图精准参考（Character Reference）</span>
                  </div>
                  <div className="inline-flex items-center gap-2">
                    <input
                      id={charRefToggleId}
                      type="checkbox"
                      data-testid="imggen-nai-char-ref-toggle"
                      aria-describedby={charRefDescId}
                      checked={draft.nai_native.enable_char_reference}
                      onChange={(e) => patchNai({ enable_char_reference: e.target.checked })}
                      className="rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                    />
                    <label
                      htmlFor={charRefToggleId}
                      className="text-xs font-medium text-[#5A4F47] cursor-pointer select-none"
                    >
                      {draft.nai_native.enable_char_reference ? '已启用' : '已关闭'}
                    </label>
                  </div>
                </div>
                <p id={charRefDescId} className="text-[11px] text-[#7D7066] leading-relaxed">
                  仅 NAI 4.5 / 5 模型生效，生图时自动附带角色参考图保持同脸同发型，其他渠道自动回退外貌标签
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <NumField
                    label="参考强度 (0.1–1.0)"
                    testId="imggen-nai-char-ref-strength"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    disabled={!draft.nai_native.enable_char_reference}
                    value={draft.nai_native.char_reference_strength}
                    onChange={(char_reference_strength) => patchNai({ char_reference_strength })}
                  />
                  <NumField
                    label="细节保真 (0.0–1.0)"
                    testId="imggen-nai-char-ref-fidelity"
                    min={0.0}
                    max={1.0}
                    step={0.05}
                    disabled={!draft.nai_native.enable_char_reference}
                    value={draft.nai_native.char_reference_fidelity}
                    onChange={(char_reference_fidelity) => patchNai({ char_reference_fidelity })}
                  />
                </div>
                <div
                  className={`rounded-xl border px-3 py-2.5 space-y-1.5 transition-colors ${
                    draft.nai_native.enable_char_reference
                      ? 'border-[#E5DACB] bg-[#FFFDFA]'
                      : 'border-[#EAE2D7] bg-[#F5F1EB]/70 opacity-75'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                      <label
                        htmlFor={userCharRefToggleId}
                        className={`text-xs font-semibold text-[#2C2520] ${
                          draft.nai_native.enable_char_reference
                            ? 'cursor-pointer'
                            : 'cursor-not-allowed'
                        }`}
                      >
                        双人场景同时传主角参考图（实验性）
                      </label>
                      <span
                        className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                          draft.nai_native.enable_user_char_reference &&
                          draft.nai_native.enable_char_reference
                            ? 'border-[#E8BFA9] bg-[#FCEEE8] text-[#B35B3D]'
                            : 'border-[#E2D9CE] bg-[#F3EFE9] text-[#7D7066]'
                        }`}
                      >
                        {draft.nai_native.enable_user_char_reference ? '已启用' : '默认关闭'}
                      </span>
                    </div>
                    <div className="inline-flex items-center gap-2 shrink-0">
                      <input
                        id={userCharRefToggleId}
                        type="checkbox"
                        role="switch"
                        aria-checked={draft.nai_native.enable_user_char_reference}
                        aria-describedby={userCharRefDescId}
                        data-testid="nai-enable-user-char-ref"
                        disabled={!draft.nai_native.enable_char_reference}
                        checked={draft.nai_native.enable_user_char_reference}
                        onChange={(e) =>
                          patchNai({ enable_user_char_reference: e.target.checked })
                        }
                        {...({ switch: '' } as Record<string, string>)}
                        className="min-w-4 h-4 rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] cursor-pointer disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                      />
                    </div>
                  </div>
                  <p id={userCharRefDescId} className="text-[11px] text-[#7D7066] leading-relaxed">
                    仅在双人同框且主角入画时生效（自拍/单人/第一人称手部视角不触发）。NAI 多角色参考图可能轻微混合特征并增加约 5 Anlas 消耗；关闭时仍会使用主角外貌特征词
                    {!draft.nai_native.enable_char_reference && '（需先开启上方 NAI 角色参考图）'}
                  </p>
                </div>
              </div>

              <DisclosureSection
                variant="subtle"
                testId="imggen-nai-network-disclosure"
                title="协议模式、代理与备选站故障转移"
                summary={naiNetworkSummary}
              >
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <SelectField
                    label="协议模式"
                    value={draft.nai_native.protocol_mode}
                    options={[
                      { value: 'native_ai', label: 'native_ai（官方 /ai/generate-image）' },
                      { value: 'legacy_openai', label: 'legacy_openai（旧中转兼容协议）' },
                    ]}
                    onChange={(protocol_mode) => patchNai({ protocol_mode })}
                  />
                  <ProxyInput
                    value={draft.nai_native.proxy_url}
                    onChange={(proxy_url) => patchNai({ proxy_url })}
                  />
                </div>
                <div className="border-t border-[#EAE2D7]/80 pt-3 space-y-3">
                  <label className="inline-flex items-center gap-2 text-xs text-[#5A4F47] cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={draft.nai_native.enable_fallback}
                      onChange={(e) => patchNai({ enable_fallback: e.target.checked })}
                      className="rounded border-[#D4C8B8] text-[#C86D4E] focus:ring-[#C86D4E]"
                    />
                    主站 5xx/连接失败自动切备选站（读超时不切站防重复扣费）
                  </label>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="min-w-0">
                      <label className={LABEL_CLS}>备选 Base URL</label>
                      <input
                        type="url"
                        value={draft.nai_native.backup_base_url}
                        onChange={(e) => patchNai({ backup_base_url: e.target.value })}
                        placeholder="https://nai-relay.example.com"
                        className={INPUT_CLS}
                      />
                    </div>
                    <SecretInput
                      label="备选 API Key"
                      testId="imggen-nai-backup-key"
                      value={secrets.naiBackupKey}
                      onChange={(v) => setSecrets((s) => ({ ...s, naiBackupKey: v }))}
                      hasSecret={draft.nai_native.has_backup_api_key}
                      hint={draft.nai_native.backup_api_key_hint}
                      clear={secrets.clearNaiBackupKey}
                      onClearChange={(v) => setSecrets((s) => ({ ...s, clearNaiBackupKey: v }))}
                      placeholder="输入备选站 API Key"
                    />
                  </div>
                </div>
              </DisclosureSection>
            </div>
          )}

          {editingBackend === 'gpt_image' && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label className={LABEL_CLS}>Base URL</label>
                  <input
                    type="url"
                    value={draft.gpt_image.base_url}
                    onChange={(e) => patchGpt({ base_url: e.target.value })}
                    placeholder="https://api.openai.com"
                    className={INPUT_CLS}
                  />
                </div>
                <SecretInput
                  label="GPT Image API Key"
                  testId="imggen-gpt-api-key"
                  value={secrets.gptKey}
                  onChange={(v) => setSecrets((s) => ({ ...s, gptKey: v }))}
                  hasSecret={draft.gpt_image.has_api_key}
                  hint={draft.gpt_image.api_key_hint}
                  clear={secrets.clearGptKey}
                  onClearChange={(v) => setSecrets((s) => ({ ...s, clearGptKey: v }))}
                  placeholder="sk-..."
                />
                <div className="min-w-0 sm:col-span-2">
                  <div className="flex flex-wrap items-center justify-between gap-1 mb-1">
                    <label className="text-xs font-medium text-[#5A4F47]">模型 ID</label>
                    <div className="flex flex-wrap gap-1">
                      {presets.gpt_image_models.map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => patchGpt({ model: m })}
                          className={pillCls(draft.gpt_image.model === m, true)}
                        >
                          {m}
                        </button>
                      ))}
                    </div>
                  </div>
                  <input
                    type="text"
                    value={draft.gpt_image.model}
                    onChange={(e) => patchGpt({ model: e.target.value })}
                    placeholder="gpt-image-1"
                    className={INPUT_CLS}
                  />
                </div>
                <SelectField
                  label="尺寸"
                  value={draft.gpt_image.size}
                  options={presets.gpt_image_sizes}
                  onChange={(size) => patchGpt({ size })}
                />
                <SelectField
                  label="质量"
                  value={draft.gpt_image.quality}
                  options={presets.gpt_image_qualities}
                  onChange={(quality) => patchGpt({ quality })}
                />
              </div>

              <DisclosureSection
                variant="subtle"
                testId="imggen-gpt-advanced-disclosure"
                title="接口模式、输出格式与网络代理"
                summary={gptAdvancedSummary}
              >
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <SelectField
                    label="接口模式"
                    value={draft.gpt_image.api_mode}
                    options={[
                      { value: 'images_api', label: 'images_api（/v1/images/generations）' },
                      { value: 'chat_completions', label: 'chat_completions（/v1/chat/completions）' },
                    ]}
                    onChange={(api_mode) => patchGpt({ api_mode })}
                  />
                  <SelectField
                    label="格式"
                    value={draft.gpt_image.output_format}
                    options={presets.gpt_image_formats}
                    onChange={(output_format) => patchGpt({ output_format })}
                  />
                  <SelectField
                    label="背景"
                    value={draft.gpt_image.background}
                    options={presets.gpt_image_backgrounds}
                    onChange={(background) => patchGpt({ background })}
                  />
                </div>
                <ProxyInput
                  value={draft.gpt_image.proxy_url}
                  onChange={(proxy_url) => patchGpt({ proxy_url })}
                />
              </DisclosureSection>
            </div>
          )}

          {editingBackend === 'moss_image' && (
            <MossImageSettingsSection
              config={draft.moss_image}
              onChange={patchMoss}
              apiKeyDraft={secrets.mossKey}
              onApiKeyDraftChange={(v) => {
                if (v !== secrets.mossKey) invalidateMossCatalog();
                setSecrets((s) => ({ ...s, mossKey: v }));
              }}
              clearApiKey={secrets.clearMossKey}
              onClearApiKeyChange={(v) => {
                if (v !== secrets.clearMossKey) invalidateMossCatalog();
                setSecrets((s) => ({ ...s, clearMossKey: v }));
              }}
              onFetchLoras={handleFetchMossLoras}
              catalog={mossCatalog}
              fetchingLoras={mossLorasLoading}
              loraError={mossLorasError}
              onCustomSizeErrorChange={setMossCustomSizeError}
              onAcceptDriftedLora={handleAcceptDriftedLora}
              crossOriginNeedsKey={mossCrossOriginNeedsKey}
              quickBaseUrls={presets.moss_relay_urls.map((r) => ({
                id: r.id,
                label: r.label,
                url: r.base_url,
              }))}
              models={presets.moss_models}
              sizes={presets.moss_sizes}
            />
          )}
        </div>
      </section>

      {/* ② 渠道专属高级参数、引擎维护与全局保存卡 */}
      <section className={CARD_CLS}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#2C2520]">
              {isEditingNaiBackend ? (
                <Palette className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              ) : (
                <HardDrive className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              )}
              <span>
                {isEditingNaiBackend ? '② NAI 画风参数与全局保存' : '② 引擎维护与全局保存'}
              </span>
            </h2>
            <p className="mt-0.5 text-xs text-[#7D7066]">
              {isEditingNaiBackend
                ? 'NAI 画风槽位、采样细项与缓存维护已按需折叠，全部渠道参数始终参与统一保存'
                : `${editingBackendMeta.label} 可调参数均在上方渠道配置中管理；此处配置全局超时、缓存并统一保存`}
            </p>
          </div>
          {isEditingNaiBackend && draft.enable_artist_slots && activeSlotObj && (
            <span
              data-testid="imggen-active-artist-chip"
              className="inline-flex items-center max-w-full break-words rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2.5 py-0.5 text-[11px] font-medium text-[#B35B3D]"
            >
              当前画风：{activeSlotObj.name.trim() || '未命名画风'}
            </span>
          )}
        </div>

        <div className="space-y-2.5">
          {isEditingNaiBackend && (
            <>
              {/* 折叠区 A：NAI 画风槽位 / 画师串预设 */}
              <DisclosureSection
                testId="imggen-artist-slots-disclosure"
                open={artistSlotsOpen}
                onOpenChange={setArtistSlotsOpen}
                icon={<Palette className="w-4 h-4" />}
                title="NAI 画风槽位与画师串预设"
                summary={artistDisclosureSummary}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label className="inline-flex items-center gap-2 rounded-full border border-[#E8E0D5] bg-white px-3 py-1 text-xs font-medium text-[#2C2520] cursor-pointer select-none">
                    <input
                      type="checkbox"
                      data-testid="imggen-slots-enabled"
                      checked={draft.enable_artist_slots}
                      onChange={(e) =>
                        setDraft((p) => ({ ...p, enable_artist_slots: e.target.checked }))
                      }
                      className="rounded border-[#D4C8B8] text-[#C86D4E] focus:ring-[#C86D4E]"
                    />
                    启用自定义画风槽位
                  </label>

                  {draft.enable_artist_slots && (
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        data-testid="imggen-slot-add-btn"
                        disabled={draft.artist_slots.length >= MAX_ARTIST_SLOTS}
                        onClick={handleAddSlot}
                        title={
                          draft.artist_slots.length >= MAX_ARTIST_SLOTS
                            ? `最多支持 ${MAX_ARTIST_SLOTS} 个画风槽位`
                            : '新增画风槽位'
                        }
                        className={`inline-flex items-center gap-1 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-[#B35B3D] transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                        新增画风槽位
                      </button>
                      <button
                        type="button"
                        data-testid="imggen-slot-reset-btn"
                        onClick={handleResetDefaultSlots}
                        className={`inline-flex items-center gap-1 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#F5EFE6] px-3 py-1.5 text-xs font-medium text-[#5A4F47] transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                        恢复内置画风
                      </button>
                    </div>
                  )}
                </div>

                {draft.enable_artist_slots ? (
                  <div data-testid="imggen-artist-slots-list" className="space-y-2.5">
                    <div className="text-[11px] text-[#6E6259]">
                      共 <strong className="text-[#2C2520]">{draft.artist_slots.length}</strong> /{' '}
                      {MAX_ARTIST_SLOTS} 个画风槽位
                      {draft.artist_slots.length <= 1
                        ? ' · 至少保留 1 个槽位'
                        : ' · 支持自由增删改与一键切换'}
                    </div>

                    <div className="space-y-2.5">
                      {draft.artist_slots.map((slot) => {
                        const isActive = draft.active_artist_slot === slot.id;
                        const onlyOne = draft.artist_slots.length <= 1;
                        const modelOptions =
                          slot.model && !presets.nai_models.includes(slot.model)
                            ? [slot.model, ...presets.nai_models]
                            : presets.nai_models;
                        const sta1nModelWarning =
                          draft.active_backend === 'sta1n' &&
                          Boolean(slot.model) &&
                          !presets.sta1n_models.includes(slot.model);

                        return (
                          <div
                            key={slot.id}
                            className={`rounded-xl border p-3 space-y-2.5 transition-colors ${
                              isActive
                                ? 'border-[#C86D4E] bg-[#FFF8F4] ring-1 ring-[#C86D4E]/15'
                                : 'border-[#E8E0D5] bg-[#FFFDFA] hover:border-[#D6C7B5]'
                            }`}
                          >
                            <div className="flex flex-col sm:flex-row sm:items-center gap-2 min-w-0">
                              <div className="flex items-center gap-2 flex-1 min-w-0">
                                {isActive && (
                                  <span className="inline-flex items-center rounded-full bg-[#C86D4E] px-2 py-0.5 text-[10px] font-semibold text-white shrink-0">
                                    已生效
                                  </span>
                                )}
                                <input
                                  type="text"
                                  maxLength={40}
                                  data-testid={`imggen-slot-name-${slot.id}`}
                                  value={slot.name}
                                  onChange={(e) => handleUpdateSlot(slot.id, { name: e.target.value })}
                                  placeholder="画风名称（必填）"
                                  aria-label="画风名称"
                                  className="w-full min-w-0 flex-1 rounded-lg border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-xs font-medium text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />
                              </div>

                              <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 min-w-0">
                                <select
                                  data-testid={`imggen-slot-model-${slot.id}`}
                                  value={slot.model}
                                  onChange={(e) => handleUpdateSlot(slot.id, { model: e.target.value })}
                                  aria-label="适用模型"
                                  className="min-w-0 flex-1 sm:flex-none sm:w-48 rounded-lg border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                >
                                  <option value="">沿用渠道默认模型</option>
                                  {modelOptions.map((m) => (
                                    <option key={m} value={m}>
                                      {m}
                                    </option>
                                  ))}
                                </select>

                                <button
                                  type="button"
                                  data-testid={`imggen-slot-activate-${slot.id}`}
                                  onClick={() =>
                                    setDraft((p) => ({ ...p, active_artist_slot: slot.id }))
                                  }
                                  className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer shrink-0 ${FOCUS_RING_CLS} ${
                                    isActive
                                      ? 'border-[#C86D4E] bg-[#C86D4E] text-white'
                                      : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#C86D4E] hover:text-[#B35B3D]'
                                  }`}
                                >
                                  {isActive && <Check className="w-3.5 h-3.5" aria-hidden="true" />}
                                  {isActive ? '已生效' : '设为生效'}
                                </button>

                                <button
                                  type="button"
                                  data-testid={`imggen-slot-delete-${slot.id}`}
                                  disabled={onlyOne}
                                  onClick={() => handleDeleteSlot(slot.id)}
                                  title={onlyOne ? '至少保留 1 个画风槽位' : '删除该画风槽位'}
                                  className={`inline-flex items-center gap-1 rounded-lg border border-[#E8E0D5] bg-white px-2.5 py-1.5 text-xs font-medium text-[#7D7066] hover:border-[#F3C4C1] hover:bg-[#FDF0EF] hover:text-[#A63530] disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                                >
                                  <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                  删除
                                </button>
                              </div>
                            </div>

                            <textarea
                              rows={2}
                              maxLength={2000}
                              data-testid={`imggen-slot-artists-${slot.id}`}
                              value={slot.artists}
                              onChange={(e) => handleUpdateSlot(slot.id, { artists: e.target.value })}
                              placeholder="输入该槽位画师串 / 质量标签，可留空"
                              className="w-full min-w-0 rounded-lg border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-xs text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] leading-relaxed"
                            />

                            {sta1nModelWarning && (
                              <p className="text-[11px] text-[#9E3F24]">
                                提示：默认渠道 sta1n 仅支持 {presets.sta1n_models.join(' / ')}
                                ，如需兼容请改选或留空以沿用渠道默认模型
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div>
                    <label className={LABEL_CLS}>画师串 / 风格预设</label>
                    <div className="flex flex-wrap gap-1.5">
                      {presets.artists.map((a) => (
                        <button
                          key={a.id}
                          type="button"
                          onClick={() => setDraft((p) => ({ ...p, artist_preset: a.id }))}
                          className={pillCls(draft.artist_preset === a.id)}
                        >
                          {a.label}
                        </button>
                      ))}
                      <button
                        type="button"
                        onClick={() => setDraft((p) => ({ ...p, artist_preset: 'custom' }))}
                        className={pillCls(draft.artist_preset === 'custom')}
                      >
                        自定义
                      </button>
                      <button
                        type="button"
                        onClick={() => setDraft((p) => ({ ...p, artist_preset: 'none' }))}
                        className={pillCls(draft.artist_preset === 'none')}
                      >
                        无画师串
                      </button>
                    </div>
                    {activeArtistObj?.tags && (
                      <p className="mt-1.5 text-[11px] text-[#7D7066] break-words">
                        内置风格词：{activeArtistObj.tags}
                      </p>
                    )}
                    {draft.artist_preset === 'custom' && (
                      <textarea
                        rows={2}
                        value={draft.custom_artist}
                        onChange={(e) => setDraft((p) => ({ ...p, custom_artist: e.target.value }))}
                        placeholder="输入自定义画师串 / 质量标签（英文逗号分隔）"
                        className={`${INPUT_CLS} mt-2`}
                      />
                    )}
                  </div>
                )}
              </DisclosureSection>

              {/* 折叠区 B：负面提示词与高级采样参数 */}
              <DisclosureSection
                testId="imggen-sampling-advanced-disclosure"
                icon={<Sliders className="w-4 h-4" />}
                title="高级采样参数与负面提示词"
                summary={samplingDisclosureSummary}
              >
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
                    <label className="text-xs font-medium text-[#5A4F47]">
                      负面提示词 (Negative Prompt)
                    </label>
                    <button
                      type="button"
                      onClick={() =>
                        setDraft((p) => ({
                          ...p,
                          negative_prompt: presets.default_negative_prompt || DEFAULT_NEGATIVE_PROMPT,
                        }))
                      }
                      className={`inline-flex items-center gap-1 rounded-md px-1 py-0.5 text-[11px] font-medium text-[#B35B3D] hover:underline cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      <RotateCcw className="w-3 h-3" aria-hidden="true" />
                      还原默认负面词
                    </button>
                  </div>
                  <textarea
                    rows={3}
                    value={draft.negative_prompt}
                    onChange={(e) => setDraft((p) => ({ ...p, negative_prompt: e.target.value }))}
                    className={INPUT_CLS}
                  />
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                  <SelectField
                    label="分辨率预设"
                    value={draft.resolution}
                    options={presets.resolutions}
                    onChange={(resolution) => setDraft((p) => ({ ...p, resolution }))}
                  />
                  <NumField
                    label="采样步数 (steps)"
                    min={1}
                    max={50}
                    round
                    value={draft.steps}
                    onChange={(steps) => setDraft((p) => ({ ...p, steps }))}
                  />
                  <NumField
                    label="引导系数 (scale)"
                    min={1}
                    max={20}
                    step={0.1}
                    value={draft.scale}
                    onChange={(scale) => setDraft((p) => ({ ...p, scale }))}
                  />
                  <NumField
                    label="CFG Rescale"
                    min={0}
                    max={1}
                    step={0.05}
                    value={draft.cfg_rescale}
                    onChange={(cfg_rescale) => setDraft((p) => ({ ...p, cfg_rescale }))}
                  />
                  <SelectField
                    label="采样器 (sampler)"
                    value={draft.sampler}
                    options={presets.samplers}
                    onChange={(sampler) => setDraft((p) => ({ ...p, sampler }))}
                  />
                  <SelectField
                    label="噪声调度 (noise_schedule)"
                    value={draft.noise_schedule}
                    options={presets.noise_schedules}
                    onChange={(noise_schedule) => setDraft((p) => ({ ...p, noise_schedule }))}
                  />
                  <NumField
                    label="随机种子 (-1 随机)"
                    round
                    value={draft.seed}
                    onChange={(seed) => setDraft((p) => ({ ...p, seed }))}
                    className="col-span-2 sm:col-span-1"
                  />
                </div>
              </DisclosureSection>
            </>
          )}

          {/* 折叠区 C：超时与图片缓存维护 */}
          <DisclosureSection
            testId="imggen-maintenance-disclosure"
            icon={<HardDrive className="w-4 h-4" />}
            title="超时配置与图片缓存维护"
            summary={maintenanceDisclosureSummary}
          >
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-w-md">
              <NumField
                label="请求超时 (秒)"
                testId="imggen-request-timeout"
                min={10}
                max={900}
                round
                value={draft.request_timeout}
                onChange={(request_timeout) => setDraft((p) => ({ ...p, request_timeout }))}
              />
              <NumField
                label="缓存上限 (MB)"
                min={32}
                max={10240}
                round
                value={draft.cache_max_mb}
                onChange={(cache_max_mb) => setDraft((p) => ({ ...p, cache_max_mb }))}
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2.5 pt-2 border-t border-[#EAE2D7]/80">
              <span
                data-testid="imggen-cache-stats"
                className="inline-flex items-center rounded-xl bg-white border border-[#E8E0D5] px-3 py-1.5 text-xs text-[#6E6259] whitespace-nowrap"
              >
                缓存：{draft.cache_files} 张 / {fmtMb(draft.cache_bytes)}
              </span>
              <button
                type="button"
                data-testid="imggen-clear-cache-btn"
                disabled={clearingCache}
                onClick={() => void handleClearCache()}
                className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8D0CE] bg-white hover:bg-[#FDF0EF] disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-[#A63530] transition-colors cursor-pointer whitespace-nowrap ${FOCUS_RING_CLS}`}
              >
                {clearingCache ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                清空缓存
              </button>
            </div>
          </DisclosureSection>
        </div>

        {/* 底部常驻快捷入口与主保存按钮 */}
        <div className="border-t border-[#EFE8DC] pt-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <Link
            to="/gallery"
            data-testid="imggen-open-gallery-link"
            className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3.5 py-2 text-xs font-medium text-[#B35B3D] transition-colors whitespace-nowrap ${FOCUS_RING_CLS}`}
          >
            <Images className="w-3.5 h-3.5" aria-hidden="true" />
            <span>查看生图记录 →</span>
          </Link>

          <button
            type="button"
            data-testid="imggen-save-btn"
            disabled={saving}
            onClick={() => void handleSave()}
            className={`inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] px-5 py-2.5 text-sm font-medium text-white shadow-xs transition-colors disabled:opacity-50 cursor-pointer shrink-0 w-full sm:w-auto ${FOCUS_RING_CLS}`}
          >
            {saving ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <Save className="w-4 h-4" aria-hidden="true" />
            )}
            保存生图配置
          </button>
        </div>
      </section>
    </div>
  );
}
