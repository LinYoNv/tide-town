import {
  ApiError,
  LONG_REQUEST_TIMEOUT_MS,
  apiRequest,
  buildApiUrl,
  normalizeCurrentOutfit,
  normalizeWardrobeImageStyle,
} from './api';
import type {
  CurrentOutfit,
  OutfitLog,
  OutfitLogSource,
  WardrobeCategory,
  WardrobeImageStyle,
  WardrobeItem,
  WardrobeItemSource,
  WardrobePendingGift,
  WardrobePendingGiftItem,
  WardrobeSeason,
  WardrobeStarterCandidate,
} from './types';

export interface WardrobeCategoryMeta {
  value: WardrobeCategory;
  label: string;
  badgeCls: string;
  dotCls: string;
}

export const WARDROBE_CATEGORIES: readonly WardrobeCategory[] = [
  'outdoor',
  'homewear',
  'sleepwear',
  'formal',
  'special',
  'accessory',
] as const;

export const WARDROBE_CATEGORY_META: Record<WardrobeCategory, WardrobeCategoryMeta> = {
  outdoor: {
    value: 'outdoor',
    label: '外出',
    badgeCls: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D5C8]',
    dotCls: 'bg-[#C86D4E]',
  },
  homewear: {
    value: 'homewear',
    label: '居家',
    badgeCls: 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]',
    dotCls: 'bg-[#5E836D]',
  },
  sleepwear: {
    value: 'sleepwear',
    label: '睡衣',
    badgeCls: 'bg-[#EEF2F7] text-[#3F5872] border-[#D3DFEC]',
    dotCls: 'bg-[#3F5872]',
  },
  formal: {
    value: 'formal',
    label: '礼服',
    badgeCls: 'bg-[#F5EEF8] text-[#7A4C8F] border-[#E4D4EC]',
    dotCls: 'bg-[#8B5FA0]',
  },
  special: {
    value: 'special',
    label: '特别',
    badgeCls: 'bg-[#FDF4E2] text-[#9A6520] border-[#EFE0B9]',
    dotCls: 'bg-[#C78D30]',
  },
  accessory: {
    value: 'accessory',
    label: '配饰',
    badgeCls: 'bg-[#F4EFE6] text-[#6E6259] border-[#E6DDD0]',
    dotCls: 'bg-[#9C8F84]',
  },
};

export function getWardrobeCategoryMeta(category: string | null | undefined): WardrobeCategoryMeta {
  if (category && category in WARDROBE_CATEGORY_META) {
    return WARDROBE_CATEGORY_META[category as WardrobeCategory];
  }
  return {
    value: 'outdoor',
    label: category || '外出',
    badgeCls: 'bg-[#F4EFE6] text-[#6E6259] border-[#E6DDD0]',
    dotCls: 'bg-[#9C8F84]',
  };
}

export const WARDROBE_SEASON_OPTIONS: ReadonlyArray<{
  value: WardrobeSeason;
  label: string;
  shortLabel: string;
}> = [
  { value: 'spring', label: '春季', shortLabel: '春' },
  { value: 'summer', label: '夏季', shortLabel: '夏' },
  { value: 'autumn', label: '秋季', shortLabel: '秋' },
  { value: 'winter', label: '冬季', shortLabel: '冬' },
];

export const OUTFIT_SOURCE_META: Record<string, { label: string; badgeCls: string }> = {
  daily_gen: {
    label: '每日穿搭',
    badgeCls: 'bg-[#EEF2F7] text-[#3F5872] border-[#D3DFEC]',
  },
  manual: {
    label: '手动换装',
    badgeCls: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D5C8]',
  },
  chat_change: {
    label: '聊天换装',
    badgeCls: 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]',
  },
  chat_gift: {
    label: '聊天赠衣',
    badgeCls: 'bg-[#FDF4E2] text-[#9A6520] border-[#EFE0B9]',
  },
  fallback: {
    label: '默认穿搭',
    badgeCls: 'bg-[#F4EFE6] text-[#6E6259] border-[#E6DDD0]',
  },
};

export const WARDROBE_ITEM_SOURCE_META: Record<string, { label: string; badgeCls: string }> = {
  preset: { label: '预设', badgeCls: 'bg-[#F4EFE6] text-[#6E6259] border-[#E6DDD0]' },
  user: { label: '自建', badgeCls: 'bg-[#FAF7F2] text-[#6E6259] border-[#E8E0D5]' },
  gift: { label: '聊天赠衣', badgeCls: 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]' },
  ai: { label: 'AI 推荐', badgeCls: 'bg-[#F5EEF8] text-[#7A4C8F] border-[#E4D4EC]' },
};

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
 * Build a cookie/token-friendly asset URL via `buildApiUrl` with `?v=${etag}` cache busting.
 */
export function getWardrobeAssetUrl(
  assetId: string | null | undefined,
  etag?: string | null,
): string {
  const trimmed = typeof assetId === 'string' ? assetId.trim() : '';
  if (!trimmed) return '';
  const basePath =
    /^https?:\/\//i.test(trimmed) || trimmed.startsWith('/')
      ? buildApiUrl(trimmed)
      : buildApiUrl(`/api/wardrobe/assets/${encodeURIComponent(trimmed)}`);
  return appendCacheVersion(basePath, etag);
}

export function resolveWardrobeImageUrl(
  source:
    | {
        image_url?: string | null;
        image_asset_id?: string | null;
        image_etag?: string | null;
      }
    | null
    | undefined,
): string | null {
  if (!source) return null;
  const rawUrl = typeof source.image_url === 'string' ? source.image_url.trim() : '';
  if (rawUrl) {
    return appendCacheVersion(buildApiUrl(rawUrl), source.image_etag);
  }
  const fromAsset = getWardrobeAssetUrl(source.image_asset_id, source.image_etag);
  return fromAsset || null;
}

// --- Request & Response Types ---

export interface ListWardrobeItemsParams {
  category?: WardrobeCategory | string;
  search?: string;
  favorite_only?: boolean;
  include_archived?: boolean;
}

export interface WardrobeItemCreatePayload {
  character_id: string;
  name: string;
  category?: WardrobeCategory | string;
  description: string;
  visual_tags?: string;
  seasons?: string[];
  weather_tags?: string[];
  image_asset_id?: string | null;
  image_etag?: string | null;
  image_style?: WardrobeImageStyle;
  source?: WardrobeItemSource | string;
  source_message_id?: number | null;
  is_favorite?: boolean;
}

export interface WardrobeItemUpdatePayload {
  name?: string;
  category?: WardrobeCategory | string;
  description?: string;
  visual_tags?: string;
  seasons?: string[];
  weather_tags?: string[];
  image_asset_id?: string | null;
  image_etag?: string | null;
  image_style?: WardrobeImageStyle;
  is_favorite?: boolean;
  archived?: boolean;
}

export interface WardrobeAssetUploadResponse {
  asset_id: string;
  etag: string | null;
  url: string;
  image_url: string;
  mime?: string;
  bytes?: number;
}

export interface RecognizeOutfitImagePayload {
  file?: File;
  asset_id?: string;
  hint_text?: string;
  character_id?: string;
}

export interface WardrobeRecognizeResponse {
  asset_id: string | null;
  etag: string | null;
  image_url: string | null;
  is_clothing: boolean;
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags: string;
  seasons: string[];
  weather_tags: string[];
}

export interface WardrobeStarterResponse {
  character_id: string;
  items: WardrobeStarterCandidate[];
}

export interface CurrentOutfitResponse {
  current_outfit: CurrentOutfit | null;
  weather: string;
  local_date: string;
  logs: OutfitLog[];
}

export interface WearOutfitPayload {
  character_id: string;
  date?: string;
  local_date?: string;
  wardrobe_item_id?: string | null;
  name?: string;
  category?: WardrobeCategory | string;
  description?: string;
  visual_tags?: string;
  accessories_text?: string;
  state_note?: string;
  image_asset_id?: string | null;
  image_etag?: string | null;
  image_style?: WardrobeImageStyle;
  locked_by_user?: boolean;
  source?: OutfitLogSource | string;
}

export interface WearOutfitResponse {
  current_outfit: CurrentOutfit | null;
  log: OutfitLog | null;
  weather?: string;
}

export interface TownWeatherResponse {
  local_date: string;
  weather: string;
}

export interface WardrobeUndoGiftResult {
  ok: boolean;
  undone: boolean;
  deleted_item_id: string;
  restored_outfit: CurrentOutfit | null;
}

export interface WardrobePendingGiftClaimResult {
  ok: boolean;
  pending_id: string;
  items: WardrobeItem[];
  worn_character_ids: string[];
}

export type WardrobeRefImageStyle = 'item_display' | 'character_tryon';

export type WardrobeBackendOverride = 'nai_native' | 'sta1n' | 'gpt_image' | 'moss_image';

export interface GenerateWardrobeItemRefImagePayload {
  backend_override?: WardrobeBackendOverride | null;
  style?: WardrobeRefImageStyle;
}

export interface GenerateWardrobeItemRefImageResponse {
  item: WardrobeItem;
  image_style: WardrobeImageStyle;
  generated_image_id: string;
  backend_used: string;
  prompt_used: string;
}

export interface GenerateWardrobeTryonPayload {
  source_image_asset_id?: string | null;
  file?: File;
  item_id?: string | null;
  name?: string;
  description?: string;
  visual_tags?: string;
  category?: WardrobeCategory | string | null;
  auto_recognize?: boolean;
  backend_override?: WardrobeBackendOverride | null;
}

export interface WardrobeTryonRecognized {
  is_clothing: boolean;
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags: string;
  seasons: string[];
  weather_tags: string[];
}

export interface WardrobeTryonRefMeta {
  used_costume_reference?: boolean;
  requested_roles?: string[];
  requested_sources?: string[];
  char_reference_used?: boolean | null;
  char_reference_mode?: string | null;
  char_reference_degraded?: boolean;
  char_reference_degrade_reason?: string | null;
  char_ref_roles?: string[];
  char_ref_sources?: string[];
  v5_caption_degraded?: boolean;
}

export interface GenerateWardrobeTryonResponse {
  item: WardrobeItem | null;
  image_asset_id: string;
  image_etag: string | null;
  image_url: string;
  image_style: WardrobeImageStyle;
  generated_image_id: string;
  backend_used: string;
  prompt_used: string;
  recognized: WardrobeTryonRecognized | null;
  ref_meta: WardrobeTryonRefMeta;
}

export interface GenerateDailyOutfitPreviewPayload {
  character_id: string;
  backend_override?: WardrobeBackendOverride | null;
  date?: string;
}

export interface GenerateDailyOutfitPreviewResponse {
  current_outfit: CurrentOutfit;
  generated_image_id: string;
  backend_used: string;
  prompt_used: string;
}

// --- Defensive Normalizers ---

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function asString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback;
}

function asNullableString(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function asNullableNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function asStringArray(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value
      .filter((v): v is string => typeof v === 'string')
      .map((s) => s.trim())
      .filter(Boolean);
  }
  if (typeof value === 'string' && value.trim()) {
    try {
      const parsed: unknown = JSON.parse(value);
      if (Array.isArray(parsed)) {
        return parsed
          .filter((v): v is string => typeof v === 'string')
          .map((s) => s.trim())
          .filter(Boolean);
      }
    } catch {
      return value
        .split(/[,，、\s]+/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
  }
  return [];
}

function normalizeCategory(value: unknown): WardrobeCategory | string {
  const s = asString(value).trim();
  if (!s) return 'outdoor';
  return s;
}

function hydrateOutfitImage(outfit: CurrentOutfit | null): CurrentOutfit | null {
  if (!outfit) return null;
  const resolvedUrl = resolveWardrobeImageUrl(outfit);
  return {
    ...outfit,
    image_url: resolvedUrl,
  };
}

export function normalizeWardrobeItem(rawInput: unknown): WardrobeItem {
  const raw = asRecord(rawInput);
  const imageAssetId = asNullableString(raw.image_asset_id);
  const imageEtag = asNullableString(raw.image_etag ?? raw.etag);
  const rawImageUrl = asNullableString(raw.image_url ?? raw.url);
  const imageUrl =
    rawImageUrl
      ? appendCacheVersion(buildApiUrl(rawImageUrl), imageEtag)
      : imageAssetId
        ? getWardrobeAssetUrl(imageAssetId, imageEtag)
        : null;

  return {
    id: asString(raw.id),
    character_id: asString(raw.character_id),
    name: asString(raw.name),
    category: normalizeCategory(raw.category),
    description: asString(raw.description),
    visual_tags: asString(raw.visual_tags),
    seasons: asStringArray(raw.seasons ?? raw.seasons_json),
    weather_tags: asStringArray(raw.weather_tags ?? raw.weather_tags_json),
    image_asset_id: imageAssetId,
    image_etag: imageEtag,
    image_url: imageUrl,
    image_style: normalizeWardrobeImageStyle(raw.image_style),
    source: asString(raw.source, 'user'),
    source_message_id: asNullableNumber(raw.source_message_id),
    is_favorite: Boolean(raw.is_favorite),
    wear_count: Math.max(0, Math.round(Number(raw.wear_count ?? 0) || 0)),
    last_worn_date: asNullableString(raw.last_worn_date),
    archived: Boolean(raw.archived),
    created_at: asString(raw.created_at),
    updated_at: asString(raw.updated_at),
  };
}

export function normalizeOutfitLog(rawInput: unknown): OutfitLog {
  const raw = asRecord(rawInput);
  const imageAssetId = asNullableString(raw.image_asset_id);
  const imageEtag = asNullableString(raw.image_etag ?? raw.etag);
  const rawImageUrl = asNullableString(raw.image_url ?? raw.url);
  const imageUrl =
    rawImageUrl
      ? appendCacheVersion(buildApiUrl(rawImageUrl), imageEtag)
      : imageAssetId
        ? getWardrobeAssetUrl(imageAssetId, imageEtag)
        : null;

  return {
    id: asString(raw.id),
    character_id: asString(raw.character_id),
    local_date: asString(raw.local_date),
    hour: asNullableNumber(raw.hour),
    wardrobe_item_id: asNullableString(raw.wardrobe_item_id),
    outfit_name: asString(raw.outfit_name ?? raw.name),
    outfit_description: asString(raw.outfit_description ?? raw.description),
    visual_tags: asString(raw.visual_tags),
    accessories_text: asString(raw.accessories_text),
    state_note: asString(raw.state_note),
    image_asset_id: imageAssetId,
    image_etag: imageEtag,
    image_url: imageUrl,
    source: asString(raw.source, 'daily_gen'),
    locked_by_user: Boolean(raw.locked_by_user),
    trigger_message_id: asNullableNumber(raw.trigger_message_id),
    created_at: asString(raw.created_at),
  };
}

function normalizeStarterCandidate(rawInput: unknown): WardrobeStarterCandidate {
  const raw = asRecord(rawInput);
  return {
    name: asString(raw.name),
    category: normalizeCategory(raw.category),
    description: asString(raw.description),
    visual_tags: asString(raw.visual_tags),
    seasons: asStringArray(raw.seasons ?? raw.seasons_json),
    weather_tags: asStringArray(raw.weather_tags ?? raw.weather_tags_json),
    source: asString(raw.source, 'ai'),
    is_favorite: Boolean(raw.is_favorite),
  };
}

function normalizePendingGift(rawInput: unknown): WardrobePendingGift {
  const raw = asRecord(rawInput);
  let itemObj: Record<string, unknown> = {};
  if (raw.item && typeof raw.item === 'object' && !Array.isArray(raw.item)) {
    itemObj = raw.item as Record<string, unknown>;
  } else if (typeof raw.item_json === 'string' && raw.item_json.trim()) {
    try {
      const parsed: unknown = JSON.parse(raw.item_json);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        itemObj = parsed as Record<string, unknown>;
      }
    } catch {
      // keep empty object fallback
    }
  }

  const item: WardrobePendingGiftItem = {
    ...itemObj,
    name: asString(itemObj.name, '新服饰'),
    category: normalizeCategory(itemObj.category),
    description: asString(itemObj.description),
    visual_tags: asString(itemObj.visual_tags),
    seasons: asStringArray(itemObj.seasons ?? itemObj.seasons_json),
    weather_tags: asStringArray(itemObj.weather_tags ?? itemObj.weather_tags_json),
  };

  const candidatesRaw = Array.isArray(raw.candidate_characters)
    ? raw.candidate_characters
    : [];
  const candidate_characters = candidatesRaw
    .map((entry) => {
      const rec = asRecord(entry);
      const id = asString(rec.id);
      if (!id) return null;
      return { id, name: asString(rec.name, id) };
    })
    .filter((c): c is { id: string; name: string } => c !== null);

  const imageAssetId = asNullableString(raw.image_asset_id);
  const imageEtag = asNullableString(raw.image_etag ?? raw.etag);
  const rawImageUrl = asNullableString(raw.image_url ?? raw.url);
  const imageUrl =
    rawImageUrl
      ? appendCacheVersion(buildApiUrl(rawImageUrl), imageEtag)
      : imageAssetId
        ? getWardrobeAssetUrl(imageAssetId, imageEtag)
        : null;

  return {
    id: asString(raw.id ?? raw.pending_id),
    room_key: asString(raw.room_key),
    trigger_message_id: Number(raw.trigger_message_id ?? 0) || 0,
    image_asset_id: imageAssetId,
    image_etag: imageEtag,
    image_url: imageUrl,
    item,
    candidate_characters,
    wear_immediately: Boolean(raw.wear_immediately),
    status: asString(raw.status, 'pending'),
    created_at: asString(raw.created_at),
    updated_at: asString(raw.updated_at) || undefined,
  };
}

// --- REST Client Functions ---

export async function listWardrobeItems(
  characterId: string,
  params?: ListWardrobeItemsParams,
): Promise<WardrobeItem[]> {
  const qs = new URLSearchParams();
  qs.set('character_id', characterId);
  if (params?.category && params.category !== 'all') {
    qs.set('category', params.category);
  }
  if (params?.search && params.search.trim()) {
    qs.set('search', params.search.trim());
  }
  if (params?.favorite_only) {
    qs.set('favorite_only', 'true');
  }
  if (params?.include_archived) {
    qs.set('include_archived', 'true');
  }

  const raw = await apiRequest<unknown>(`/api/wardrobe/items?${qs.toString()}`);
  const outer = asRecord(raw);
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray(outer.items)
      ? outer.items
      : [];
  return list.map(normalizeWardrobeItem).filter((item) => Boolean(item.id));
}

export async function createWardrobeItem(
  payload: WardrobeItemCreatePayload,
): Promise<WardrobeItem> {
  const raw = await apiRequest<unknown>('/api/wardrobe/items', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  const outer = asRecord(raw);
  return normalizeWardrobeItem(outer.item ?? outer);
}

export async function batchCreateWardrobeItems(
  characterId: string,
  items: WardrobeStarterCandidate[],
): Promise<WardrobeItem[]> {
  const raw = await apiRequest<unknown>('/api/wardrobe/items/batch', {
    method: 'POST',
    body: JSON.stringify({
      character_id: characterId,
      items,
    }),
  });
  const outer = asRecord(raw);
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray(outer.items)
      ? outer.items
      : [];
  return list.map(normalizeWardrobeItem).filter((item) => Boolean(item.id));
}

export async function updateWardrobeItem(
  itemId: string,
  payload: WardrobeItemUpdatePayload,
): Promise<WardrobeItem> {
  const raw = await apiRequest<unknown>(`/api/wardrobe/items/${encodeURIComponent(itemId)}`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
  const outer = asRecord(raw);
  return normalizeWardrobeItem(outer.item ?? outer);
}

export async function deleteWardrobeItem(
  itemId: string,
): Promise<{ ok: boolean; deleted: boolean; id: string }> {
  const raw = asRecord(
    await apiRequest<unknown>(`/api/wardrobe/items/${encodeURIComponent(itemId)}`, {
      method: 'DELETE',
    }),
  );
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    deleted: raw.deleted === undefined ? true : Boolean(raw.deleted),
    id: asString(raw.id, itemId),
  };
}

export async function undoGiftItem(itemId: string): Promise<WardrobeUndoGiftResult> {
  const raw = asRecord(
    await apiRequest<unknown>(
      `/api/wardrobe/items/${encodeURIComponent(itemId)}/undo-gift`,
      { method: 'POST' },
    ),
  );
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    undone: raw.undone === undefined ? true : Boolean(raw.undone),
    deleted_item_id: asString(raw.deleted_item_id ?? raw.item_id ?? raw.id, itemId),
    restored_outfit: hydrateOutfitImage(
      normalizeCurrentOutfit(raw.restored_outfit ?? raw.current_outfit),
    ),
  };
}

export async function uploadWardrobeAsset(file: File): Promise<WardrobeAssetUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  const raw = asRecord(
    await apiRequest<unknown>('/api/wardrobe/assets', {
      method: 'POST',
      body: form,
      isFormData: true,
    }),
  );
  const assetId = asString(raw.asset_id ?? raw.id);
  const etag = asNullableString(raw.etag ?? raw.image_etag);
  const rawUrl = asNullableString(raw.url ?? raw.image_url);
  const resolved = rawUrl
    ? appendCacheVersion(buildApiUrl(rawUrl), etag)
    : getWardrobeAssetUrl(assetId, etag);
  return {
    asset_id: assetId,
    etag,
    url: resolved,
    image_url: resolved,
    mime: asString(raw.mime) || undefined,
    bytes: asNullableNumber(raw.bytes) ?? undefined,
  };
}

export async function recognizeOutfitImage(
  payload: RecognizeOutfitImagePayload,
): Promise<WardrobeRecognizeResponse> {
  let raw: unknown;
  if (payload.file) {
    const form = new FormData();
    form.append('file', payload.file);
    if (payload.asset_id) form.append('asset_id', payload.asset_id);
    if (payload.hint_text) form.append('hint_text', payload.hint_text);
    if (payload.character_id) form.append('character_id', payload.character_id);
    raw = await apiRequest<unknown>('/api/wardrobe/recognize-image', {
      method: 'POST',
      body: form,
      isFormData: true,
    });
  } else {
    const body: Record<string, unknown> = {};
    if (payload.asset_id) body.asset_id = payload.asset_id;
    if (payload.hint_text) body.hint_text = payload.hint_text;
    if (payload.character_id) body.character_id = payload.character_id;
    raw = await apiRequest<unknown>('/api/wardrobe/recognize-image', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  const outer = asRecord(raw);
  const itemPart = outer.item && typeof outer.item === 'object' ? asRecord(outer.item) : outer;
  const assetId = asNullableString(outer.asset_id ?? itemPart.image_asset_id ?? payload.asset_id);
  const etag = asNullableString(outer.etag ?? outer.image_etag ?? itemPart.image_etag);
  const rawImageUrl = asNullableString(outer.image_url ?? outer.url ?? itemPart.image_url);
  const imageUrl = rawImageUrl
    ? appendCacheVersion(buildApiUrl(rawImageUrl), etag)
    : assetId
      ? getWardrobeAssetUrl(assetId, etag)
      : null;

  return {
    asset_id: assetId,
    etag,
    image_url: imageUrl,
    is_clothing: outer.is_clothing === undefined ? true : Boolean(outer.is_clothing),
    name: asString(itemPart.name ?? outer.name),
    category: normalizeCategory(itemPart.category ?? outer.category),
    description: asString(itemPart.description ?? outer.description),
    visual_tags: asString(itemPart.visual_tags ?? outer.visual_tags),
    seasons: asStringArray(
      itemPart.seasons ?? itemPart.seasons_json ?? outer.seasons ?? outer.seasons_json,
    ),
    weather_tags: asStringArray(
      itemPart.weather_tags ??
        itemPart.weather_tags_json ??
        outer.weather_tags ??
        outer.weather_tags_json,
    ),
  };
}

export async function generateStarterWardrobe(
  characterId: string,
): Promise<WardrobeStarterResponse> {
  const raw = asRecord(
    await apiRequest<unknown>('/api/wardrobe/generate-starter', {
      method: 'POST',
      body: JSON.stringify({ character_id: characterId }),
    }),
  );
  const list = Array.isArray(raw.items) ? raw.items : [];
  return {
    character_id: asString(raw.character_id, characterId),
    items: list
      .map(normalizeStarterCandidate)
      .filter((c) => Boolean(c.name || c.description)),
  };
}

export async function getCurrentOutfit(
  characterId: string,
  date?: string,
): Promise<CurrentOutfitResponse> {
  const qs = new URLSearchParams();
  qs.set('character_id', characterId);
  if (date) qs.set('date', date);

  const raw = asRecord(
    await apiRequest<unknown>(`/api/wardrobe/outfit/current?${qs.toString()}`),
  );
  const currentOutfit = hydrateOutfitImage(
    normalizeCurrentOutfit(raw.current_outfit ?? raw.outfit),
  );
  const logsRaw = Array.isArray(raw.logs) ? raw.logs : [];
  return {
    current_outfit: currentOutfit,
    weather: asString(raw.weather ?? raw.town_weather),
    local_date: asString(raw.local_date ?? raw.date, currentOutfit?.local_date || date || ''),
    logs: logsRaw.map(normalizeOutfitLog),
  };
}

export async function wearOutfit(payload: WearOutfitPayload): Promise<WearOutfitResponse> {
  const raw = asRecord(
    await apiRequest<unknown>('/api/wardrobe/outfit/wear', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  );
  const currentOutfit = hydrateOutfitImage(
    normalizeCurrentOutfit(raw.current_outfit ?? raw.outfit ?? raw),
  );
  const log =
    raw.log && typeof raw.log === 'object' ? normalizeOutfitLog(raw.log) : null;
  return {
    current_outfit: currentOutfit,
    log,
    weather: asString(raw.weather) || undefined,
  };
}

export async function setOutfitLock(
  characterId: string,
  locked: boolean,
  date?: string,
): Promise<CurrentOutfit | null> {
  const body: Record<string, unknown> = {
    character_id: characterId,
    locked,
  };
  if (date) body.date = date;

  const raw = asRecord(
    await apiRequest<unknown>('/api/wardrobe/outfit/lock', {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  );
  const normalized = hydrateOutfitImage(
    normalizeCurrentOutfit(raw.current_outfit ?? raw.outfit ?? raw),
  );
  if (!normalized) return null;
  return {
    ...normalized,
    locked_by_user:
      raw.locked_by_user !== undefined
        ? Boolean(raw.locked_by_user)
        : normalized.locked_by_user,
  };
}

export async function updateTownWeather(
  weather: string,
  date?: string,
): Promise<TownWeatherResponse> {
  const body: Record<string, unknown> = { weather };
  if (date) body.date = date;
  const raw = asRecord(
    await apiRequest<unknown>('/api/wardrobe/weather', {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  );
  return {
    local_date: asString(raw.local_date ?? raw.date, date || ''),
    weather: asString(raw.weather, weather),
  };
}

export async function listPendingGifts(roomKey?: string): Promise<WardrobePendingGift[]> {
  const qs = new URLSearchParams();
  if (roomKey) qs.set('room_key', roomKey);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const raw = await apiRequest<unknown>(`/api/wardrobe/pending-gifts${suffix}`);
  const outer = asRecord(raw);
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray(outer.pending_gifts)
      ? outer.pending_gifts
      : Array.isArray(outer.items)
        ? outer.items
        : [];
  return list.map(normalizePendingGift).filter((g) => Boolean(g.id));
}

export async function claimPendingGift(
  pendingId: string,
  characterIds: string[],
  wearNow = false,
): Promise<WardrobePendingGiftClaimResult> {
  const raw = asRecord(
    await apiRequest<unknown>(
      `/api/wardrobe/pending-gifts/${encodeURIComponent(pendingId)}/claim`,
      {
        method: 'POST',
        body: JSON.stringify({
          character_ids: characterIds,
          wear_now: wearNow,
        }),
      },
    ),
  );
  const itemsRaw = Array.isArray(raw.items) ? raw.items : [];
  const wornIdsRaw = Array.isArray(raw.worn_character_ids)
    ? raw.worn_character_ids
    : wearNow
      ? characterIds
      : [];
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    pending_id: asString(raw.pending_id ?? raw.id, pendingId),
    items: itemsRaw.map(normalizeWardrobeItem).filter((item) => Boolean(item.id)),
    worn_character_ids: wornIdsRaw.filter((id): id is string => typeof id === 'string'),
  };
}

export async function dismissPendingGift(
  pendingId: string,
): Promise<{ ok: boolean; pending_id: string; status: string }> {
  const raw = asRecord(
    await apiRequest<unknown>(
      `/api/wardrobe/pending-gifts/${encodeURIComponent(pendingId)}/dismiss`,
      { method: 'POST' },
    ),
  );
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    pending_id: asString(raw.pending_id ?? raw.id, pendingId),
    status: asString(raw.status, 'dismissed'),
  };
}

export async function generateWardrobeItemReferenceImage(
  itemId: string,
  body?: GenerateWardrobeItemRefImagePayload,
): Promise<GenerateWardrobeItemRefImageResponse> {
  const raw = asRecord(
    await apiRequest<unknown>(
      `/api/wardrobe/items/${encodeURIComponent(itemId)}/generate-reference-image`,
      {
        method: 'POST',
        body: JSON.stringify(body ?? {}),
        timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      },
    ),
  );
  const item = normalizeWardrobeItem(raw.item ?? raw);
  return {
    item,
    image_style: normalizeWardrobeImageStyle(raw.image_style ?? item.image_style),
    generated_image_id: asString(raw.generated_image_id),
    backend_used: asString(raw.backend_used),
    prompt_used: asString(raw.prompt_used),
  };
}

export async function generateWardrobeTryon(
  characterId: string,
  payload: GenerateWardrobeTryonPayload = {},
): Promise<GenerateWardrobeTryonResponse> {
  let rawResp: unknown;
  if (payload.file) {
    const form = new FormData();
    form.append('character_id', characterId);
    form.append('file', payload.file);
    if (payload.source_image_asset_id) {
      form.append('source_image_asset_id', payload.source_image_asset_id);
    }
    if (payload.item_id) form.append('item_id', payload.item_id);
    if (payload.name) form.append('name', payload.name);
    if (payload.description) form.append('description', payload.description);
    if (payload.visual_tags) form.append('visual_tags', payload.visual_tags);
    if (payload.category) form.append('category', payload.category);
    if (payload.auto_recognize !== undefined) {
      form.append('auto_recognize', payload.auto_recognize ? 'true' : 'false');
    }
    if (payload.backend_override) {
      form.append('backend_override', payload.backend_override);
    }
    rawResp = await apiRequest<unknown>('/api/wardrobe/generate-tryon', {
      method: 'POST',
      body: form,
      isFormData: true,
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    });
  } else {
    const body: Record<string, unknown> = {
      character_id: characterId,
      auto_recognize: payload.auto_recognize ?? true,
    };
    if (payload.source_image_asset_id) {
      body.source_image_asset_id = payload.source_image_asset_id;
    }
    if (payload.item_id) body.item_id = payload.item_id;
    if (payload.name !== undefined) body.name = payload.name;
    if (payload.description !== undefined) body.description = payload.description;
    if (payload.visual_tags !== undefined) body.visual_tags = payload.visual_tags;
    if (payload.category) body.category = payload.category;
    if (payload.backend_override) body.backend_override = payload.backend_override;

    rawResp = await apiRequest<unknown>('/api/wardrobe/generate-tryon', {
      method: 'POST',
      body: JSON.stringify(body),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    });
  }

  const raw = asRecord(rawResp);
  const item =
    raw.item && typeof raw.item === 'object' && !Array.isArray(raw.item)
      ? normalizeWardrobeItem(raw.item)
      : null;
  const imageAssetId = asString(raw.image_asset_id ?? item?.image_asset_id);
  const imageEtag = asNullableString(raw.image_etag ?? raw.etag ?? item?.image_etag);
  const rawUrl = asNullableString(raw.image_url ?? raw.url ?? item?.image_url);
  const imageUrl = rawUrl
    ? appendCacheVersion(buildApiUrl(rawUrl), imageEtag)
    : getWardrobeAssetUrl(imageAssetId, imageEtag);
  const imageStyle =
    normalizeWardrobeImageStyle(raw.image_style ?? item?.image_style) || 'character_tryon';

  let recognized: WardrobeTryonRecognized | null = null;
  if (raw.recognized && typeof raw.recognized === 'object' && !Array.isArray(raw.recognized)) {
    const rec = asRecord(raw.recognized);
    recognized = {
      is_clothing: rec.is_clothing === undefined ? true : Boolean(rec.is_clothing),
      name: asString(rec.name),
      category: normalizeCategory(rec.category),
      description: asString(rec.description),
      visual_tags: asString(rec.visual_tags),
      seasons: asStringArray(rec.seasons ?? rec.seasons_json),
      weather_tags: asStringArray(rec.weather_tags ?? rec.weather_tags_json),
    };
  }

  const refMetaRaw = asRecord(raw.ref_meta);
  const ref_meta: WardrobeTryonRefMeta = {
    used_costume_reference:
      refMetaRaw.used_costume_reference !== undefined
        ? Boolean(refMetaRaw.used_costume_reference)
        : undefined,
    requested_roles: Array.isArray(refMetaRaw.requested_roles)
      ? asStringArray(refMetaRaw.requested_roles)
      : undefined,
    requested_sources: Array.isArray(refMetaRaw.requested_sources)
      ? asStringArray(refMetaRaw.requested_sources)
      : undefined,
    char_reference_used:
      refMetaRaw.char_reference_used === null
        ? null
        : refMetaRaw.char_reference_used !== undefined
          ? Boolean(refMetaRaw.char_reference_used)
          : undefined,
    char_reference_mode: asNullableString(refMetaRaw.char_reference_mode),
    char_reference_degraded:
      refMetaRaw.char_reference_degraded !== undefined
        ? Boolean(refMetaRaw.char_reference_degraded)
        : undefined,
    char_reference_degrade_reason: asNullableString(refMetaRaw.char_reference_degrade_reason),
    char_ref_roles: Array.isArray(refMetaRaw.char_ref_roles)
      ? asStringArray(refMetaRaw.char_ref_roles)
      : undefined,
    char_ref_sources: Array.isArray(refMetaRaw.char_ref_sources)
      ? asStringArray(refMetaRaw.char_ref_sources)
      : undefined,
    v5_caption_degraded:
      refMetaRaw.v5_caption_degraded !== undefined
        ? Boolean(refMetaRaw.v5_caption_degraded)
        : undefined,
  };

  return {
    item,
    image_asset_id: imageAssetId,
    image_etag: imageEtag,
    image_url: imageUrl,
    image_style: imageStyle,
    generated_image_id: asString(raw.generated_image_id),
    backend_used: asString(raw.backend_used),
    prompt_used: asString(raw.prompt_used),
    recognized,
    ref_meta,
  };
}

export async function generateDailyOutfitPreview(
  body: GenerateDailyOutfitPreviewPayload,
): Promise<GenerateDailyOutfitPreviewResponse> {
  const raw = asRecord(
    await apiRequest<unknown>('/api/wardrobe/outfit/generate-preview', {
      method: 'POST',
      body: JSON.stringify(body),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    }),
  );
  const currentOutfit = hydrateOutfitImage(
    normalizeCurrentOutfit(raw.current_outfit ?? raw.outfit),
  );
  if (!currentOutfit) {
    throw new ApiError(500, 'INVALID_OUTFIT_PREVIEW_RESPONSE', '服务端未返回有效的今日穿搭预览数据');
  }
  return {
    current_outfit: currentOutfit,
    generated_image_id: asString(raw.generated_image_id),
    backend_used: asString(raw.backend_used),
    prompt_used: asString(raw.prompt_used),
  };
}

export const wardrobeApi = {
  listWardrobeItems,
  createWardrobeItem,
  batchCreateWardrobeItems,
  updateWardrobeItem,
  deleteWardrobeItem,
  undoGiftItem,
  generateWardrobeItemReferenceImage,
  generateWardrobeTryon,
  uploadWardrobeAsset,
  recognizeOutfitImage,
  generateStarterWardrobe,
  getCurrentOutfit,
  wearOutfit,
  setOutfitLock,
  generateDailyOutfitPreview,
  updateTownWeather,
  listPendingGifts,
  claimPendingGift,
  dismissPendingGift,
};
