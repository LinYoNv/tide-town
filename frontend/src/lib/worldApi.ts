import {
  ApiError,
  LONG_REQUEST_TIMEOUT_MS,
  apiRequest,
  getApiBase,
  getStoredToken,
  normalizeMapConfig,
  normalizeTownPlace,
  normalizeWorldSummary,
} from './api';
import type {
  WorldActivateResponse,
  WorldAiPlanPayload,
  WorldAssetItemStatus,
  WorldAssetJob,
  WorldAssetJobItem,
  WorldAssetJobStatus,
  WorldBatchGenerateAssetsPayload,
  WorldCreatePayload,
  WorldDetail,
  WorldImportOptions,
  WorldImportResult,
  WorldListResponse,
  WorldPackDraft,
  WorldPackIssue,
  WorldSingleAssetResult,
  WorldSingleGenerateAssetPayload,
  WorldSummary,
  WorldUpdatePayload,
} from './types';

declare module './types' {
  interface WorldImportResult {
    overwrites_active_world?: boolean;
    removed_room_ids?: string[];
    affected_schedule_slot_count?: number;
    affected_character_count?: number;
    user_will_relocate?: boolean;
  }
}

const WORLD_UPLOAD_TIMEOUT_MS = 120_000;

function asInt(val: unknown, fallback = 0): number {
  if (typeof val === 'number' && Number.isFinite(val)) return Math.floor(val);
  if (typeof val === 'string' && val.trim() !== '') {
    const parsed = Number(val);
    if (Number.isFinite(parsed)) return Math.floor(parsed);
  }
  return fallback;
}

function normalizeWorldDetail(raw: Record<string, unknown>): WorldDetail {
  const summary = normalizeWorldSummary(raw);
  const placesRaw = Array.isArray(raw.places) ? raw.places : [];
  const places = placesRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizeTownPlace(item));
  const roomCountFromPlaces = places.reduce((acc, p) => acc + p.rooms.length, 0);
  const rulesRaw =
    raw.rules && typeof raw.rules === 'object' && !Array.isArray(raw.rules)
      ? (raw.rules as Record<string, unknown>)
      : {};

  return {
    ...summary,
    world_prompt: typeof raw.world_prompt === 'string' ? raw.world_prompt : '',
    map_negative_prompt: typeof raw.map_negative_prompt === 'string' ? raw.map_negative_prompt : '',
    map_config: normalizeMapConfig(raw.map_config),
    rules: rulesRaw,
    is_active: Boolean(raw.is_active),
    sort_order: asInt(raw.sort_order, 0),
    place_count: asInt(raw.place_count, places.length),
    room_count: asInt(raw.room_count, roomCountFromPlaces),
    created_at: typeof raw.created_at === 'string' ? raw.created_at : '',
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
    places,
  };
}

function normalizePackIssues(raw: unknown): WorldPackIssue[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => ({
      path: String(item.path ?? '$'),
      message: String(item.message ?? ''),
    }));
}

function normalizeStringRecord(raw: unknown): Record<string, string> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v === 'string') out[k] = v;
  }
  return out;
}

function normalizeImportResult(raw: Record<string, unknown>): WorldImportResult {
  const summaryRaw =
    raw.summary && typeof raw.summary === 'object' && !Array.isArray(raw.summary)
      ? (raw.summary as Record<string, unknown>)
      : {};
  const remapsRaw =
    raw.id_remaps && typeof raw.id_remaps === 'object' && !Array.isArray(raw.id_remaps)
      ? (raw.id_remaps as Record<string, unknown>)
      : {};
  const worldRaw =
    raw.world && typeof raw.world === 'object' && !Array.isArray(raw.world)
      ? normalizeWorldDetail(raw.world as Record<string, unknown>)
      : undefined;

  return {
    valid: Boolean(raw.valid),
    dry_run: Boolean(raw.dry_run),
    imported: raw.imported === undefined ? undefined : Boolean(raw.imported),
    overwrites_active_world: raw.overwrites_active_world === undefined ? undefined : Boolean(raw.overwrites_active_world),
    removed_room_ids: Array.isArray(raw.removed_room_ids) ? raw.removed_room_ids.filter((id): id is string => typeof id === 'string') : undefined,
    affected_schedule_slot_count: raw.affected_schedule_slot_count === undefined ? undefined : asInt(raw.affected_schedule_slot_count),
    affected_character_count: raw.affected_character_count === undefined ? undefined : asInt(raw.affected_character_count),
    user_will_relocate: raw.user_will_relocate === undefined ? undefined : Boolean(raw.user_will_relocate),
    activated: raw.activated === undefined ? undefined : Boolean(raw.activated),
    world_id: typeof raw.world_id === 'string' ? raw.world_id : undefined,
    world: worldRaw,
    errors: raw.errors === undefined ? undefined : normalizePackIssues(raw.errors),
    warnings: normalizePackIssues(raw.warnings),
    summary: {
      world_id: String(summaryRaw.world_id ?? ''),
      world_name: String(summaryRaw.world_name ?? ''),
      theme_key: String(summaryRaw.theme_key ?? 'warm_paper'),
      place_count: asInt(summaryRaw.place_count, 0),
      floor_count: asInt(summaryRaw.floor_count, 0),
      room_count: asInt(summaryRaw.room_count, 0),
      worldbook_count: asInt(summaryRaw.worldbook_count, 0),
      asset_count: asInt(summaryRaw.asset_count, 0),
    },
    id_remaps: {
      places: normalizeStringRecord(remapsRaw.places),
      rooms: normalizeStringRecord(remapsRaw.rooms),
      worldbook_entries: normalizeStringRecord(remapsRaw.worldbook_entries),
    },
  };
}

function normalizeAssetJobItem(raw: Record<string, unknown>, idx: number): WorldAssetJobItem {
  const statusRaw = String(raw.status ?? 'pending');
  const status: WorldAssetItemStatus =
    statusRaw === 'running' ||
    statusRaw === 'succeeded' ||
    statusRaw === 'failed' ||
    statusRaw === 'cancelled'
      ? statusRaw
      : 'pending';
  return {
    index: asInt(raw.index, idx),
    role: String(raw.role ?? 'room_bg'),
    target_id: typeof raw.target_id === 'string' && raw.target_id ? raw.target_id : null,
    floor_id: typeof raw.floor_id === 'string' && raw.floor_id ? raw.floor_id : null,
    label: String(raw.label ?? ''),
    status,
    asset_id: typeof raw.asset_id === 'string' && raw.asset_id ? raw.asset_id : null,
    asset_url: typeof raw.asset_url === 'string' && raw.asset_url ? raw.asset_url : null,
    prompt_used: typeof raw.prompt_used === 'string' && raw.prompt_used ? raw.prompt_used : null,
    backend_used: typeof raw.backend_used === 'string' && raw.backend_used ? raw.backend_used : null,
    error: typeof raw.error === 'string' && raw.error ? raw.error : null,
  };
}

export function normalizeWorldAssetJob(raw: Record<string, unknown>): WorldAssetJob {
  const statusRaw = String(raw.status ?? 'pending');
  const status: WorldAssetJobStatus =
    statusRaw === 'running' ||
    statusRaw === 'completed' ||
    statusRaw === 'failed' ||
    statusRaw === 'cancelled'
      ? statusRaw
      : 'pending';
  const itemsRaw = Array.isArray(raw.items) ? raw.items : [];
  const items = itemsRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item, idx) => normalizeAssetJobItem(item, idx));
  const curRaw =
    raw.current_item && typeof raw.current_item === 'object' && !Array.isArray(raw.current_item)
      ? (raw.current_item as Record<string, unknown>)
      : null;

  return {
    job_id: String(raw.job_id ?? ''),
    world_id: String(raw.world_id ?? ''),
    status,
    backend: String(raw.backend ?? ''),
    total: asInt(raw.total, items.length),
    completed: asInt(raw.completed, 0),
    succeeded: asInt(raw.succeeded, 0),
    failed: asInt(raw.failed, 0),
    processed: asInt(raw.processed, 0),
    skipped: asInt(raw.skipped, 0),
    current_index: asInt(raw.current_index, 0),
    current_item: curRaw
      ? {
          index: asInt(curRaw.index, 0),
          role: String(curRaw.role ?? ''),
          target_id: typeof curRaw.target_id === 'string' && curRaw.target_id ? curRaw.target_id : null,
          floor_id: typeof curRaw.floor_id === 'string' && curRaw.floor_id ? curRaw.floor_id : null,
          label: String(curRaw.label ?? ''),
        }
      : null,
    cancelled: Boolean(raw.cancelled),
    created_at: typeof raw.created_at === 'string' ? raw.created_at : '',
    started_at: typeof raw.started_at === 'string' ? raw.started_at : null,
    finished_at: typeof raw.finished_at === 'string' ? raw.finished_at : null,
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
    items,
  };
}

function buildImportQuery(opts?: WorldImportOptions): string {
  const qs = new URLSearchParams();
  if (opts?.dry_run !== undefined) qs.set('dry_run', opts.dry_run ? 'true' : 'false');
  if (opts?.activate !== undefined) qs.set('activate', opts.activate ? 'true' : 'false');
  if (opts?.overwrite_world_id && opts.overwrite_world_id.trim()) {
    qs.set('overwrite_world_id', opts.overwrite_world_id.trim());
  }
  const str = qs.toString();
  return str ? `?${str}` : '';
}

function extractFilenameFromDisposition(
  headerValue: string | null,
  fallback: string,
): string {
  if (!headerValue) return fallback;
  const utf8Match = headerValue.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Match?.[1]) {
    try {
      return decodeURIComponent(utf8Match[1].trim().replace(/^"|"$/g, ''));
    } catch {
      // fall through
    }
  }
  const plainMatch = headerValue.match(/filename="?([^";]+)"?/i);
  if (plainMatch?.[1]?.trim()) {
    return plainMatch[1].trim();
  }
  return fallback;
}

function triggerBrowserDownload(blob: Blob, filename: string): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined') return;
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => {
    URL.revokeObjectURL(objectUrl);
  }, 4_000);
}

// --- Public World API Functions ---

export async function listWorlds(): Promise<WorldListResponse> {
  const raw = await apiRequest<Record<string, unknown>>('/api/worlds');
  const listRaw = Array.isArray(raw.worlds) ? raw.worlds : [];
  const worlds: WorldSummary[] = listRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizeWorldSummary(item));
  const activeWorldId =
    typeof raw.active_world_id === 'string' && raw.active_world_id
      ? raw.active_world_id
      : (worlds.find((w) => w.is_active)?.id ?? worlds[0]?.id ?? 'tide_town');
  return {
    active_world_id: activeWorldId,
    worlds,
  };
}

export async function getWorld(id: string): Promise<WorldDetail> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(id)}`,
  );
  return normalizeWorldDetail((raw.world ?? raw) as Record<string, unknown>);
}

export async function getWorldSchema(): Promise<Record<string, unknown>> {
  return apiRequest<Record<string, unknown>>('/api/worlds/schema');
}

export async function createWorld(body: WorldCreatePayload): Promise<WorldDetail> {
  const raw = await apiRequest<Record<string, unknown>>('/api/worlds', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  return normalizeWorldDetail((raw.world ?? raw) as Record<string, unknown>);
}

export async function updateWorld(
  id: string,
  body: WorldUpdatePayload,
): Promise<WorldDetail> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(id)}`,
    {
      method: 'PUT',
      body: JSON.stringify(body),
    },
  );
  return normalizeWorldDetail((raw.world ?? raw) as Record<string, unknown>);
}

export async function deleteWorld(id: string): Promise<{ deleted: boolean; id: string }> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
  );
  return {
    deleted: raw?.deleted === undefined ? true : Boolean(raw.deleted),
    id: typeof raw?.id === 'string' ? raw.id : id,
  };
}

export async function activateWorld(id: string): Promise<WorldActivateResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(id)}/activate`,
    { method: 'POST' },
  );
  return {
    activated: raw.activated === undefined ? true : Boolean(raw.activated),
    previous_world_id: String(raw.previous_world_id ?? ''),
    world_id: typeof raw.world_id === 'string' && raw.world_id ? raw.world_id : id,
    user_room_id: typeof raw.user_room_id === 'string' ? raw.user_room_id : null,
    world: normalizeWorldDetail((raw.world ?? {}) as Record<string, unknown>),
  };
}

export async function importWorldJson(
  payload: WorldPackDraft | Record<string, unknown>,
  opts?: WorldImportOptions,
): Promise<WorldImportResult> {
  const suffix = buildImportQuery(opts);
  const raw = await apiRequest<Record<string, unknown>>(`/api/worlds/import${suffix}`, {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: WORLD_UPLOAD_TIMEOUT_MS,
  });
  return normalizeImportResult(raw);
}

export async function importWorldFile(
  file: File,
  opts?: WorldImportOptions,
): Promise<WorldImportResult> {
  const form = new FormData();
  form.append('file', file);
  if (opts?.dry_run !== undefined) form.append('dry_run', opts.dry_run ? 'true' : 'false');
  if (opts?.activate !== undefined) form.append('activate', opts.activate ? 'true' : 'false');
  if (opts?.overwrite_world_id && opts.overwrite_world_id.trim()) {
    form.append('overwrite_world_id', opts.overwrite_world_id.trim());
  }
  const suffix = buildImportQuery(opts);
  const raw = await apiRequest<Record<string, unknown>>(`/api/worlds/import${suffix}`, {
    method: 'POST',
    body: form,
    isFormData: true,
    timeoutMs: WORLD_UPLOAD_TIMEOUT_MS,
  });
  return normalizeImportResult(raw);
}

export async function exportWorldJson(
  id: string,
  includeAssets = true,
): Promise<WorldPackDraft> {
  const qs = new URLSearchParams({
    format: 'json',
    include_assets: includeAssets ? 'true' : 'false',
  });
  return apiRequest<WorldPackDraft>(
    `/api/worlds/${encodeURIComponent(id)}/export?${qs.toString()}`,
    { timeoutMs: WORLD_UPLOAD_TIMEOUT_MS },
  );
}

export async function downloadWorldExport(
  id: string,
  format: 'json' | 'zip' = 'zip',
  includeAssets = true,
  opts?: { autoDownload?: boolean },
): Promise<{ blob: Blob; filename: string }> {
  const qs = new URLSearchParams({
    format,
    include_assets: includeAssets ? 'true' : 'false',
  });
  const base = getApiBase();
  const url = `${base}/api/worlds/${encodeURIComponent(id)}/export?${qs.toString()}`;
  const headers = new Headers();
  const token = getStoredToken();
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  let res: Response;
  try {
    res = await fetch(url, {
      method: 'GET',
      credentials: 'include',
      headers,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : '网络连接失败';
    throw new ApiError(0, 'NETWORK_ERROR', `导出世界包失败：${msg}`);
  }

  if (!res.ok) {
    let code = `HTTP_${res.status}`;
    let message = res.statusText || `导出世界包失败 (${res.status})`;
    try {
      const text = await res.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      const errObj = parsed.error as { code?: string; message?: string } | undefined;
      if (errObj?.code) code = errObj.code;
      if (errObj?.message) message = errObj.message;
      else if (typeof parsed.detail === 'string') message = parsed.detail;
    } catch {
      // keep fallback message
    }
    throw new ApiError(res.status, code, message);
  }

  const fallbackName = `${id}-world-pack.${format}`;
  const filename = extractFilenameFromDisposition(
    res.headers.get('content-disposition'),
    fallbackName,
  );
  const blob =
    format === 'json'
      ? new Blob([JSON.stringify(await res.json(), null, 2)], {
          type: 'application/json;charset=utf-8',
        })
      : await res.blob();

  if (opts?.autoDownload !== false) {
    triggerBrowserDownload(blob, filename);
  }
  return { blob, filename };
}

export async function aiPlanWorld(body: WorldAiPlanPayload): Promise<WorldPackDraft> {
  return apiRequest<WorldPackDraft>('/api/worlds/ai-plan', {
    method: 'POST',
    body: JSON.stringify(body),
    timeoutMs: LONG_REQUEST_TIMEOUT_MS,
  });
}

export async function startGenerateAssets(
  worldId: string,
  body?: WorldBatchGenerateAssetsPayload,
): Promise<WorldAssetJob> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(worldId)}/generate-assets`,
    {
      method: 'POST',
      body: JSON.stringify(body ?? {}),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    },
  );
  return normalizeWorldAssetJob(raw);
}

export async function getLatestAssetJob(worldId: string): Promise<WorldAssetJob | null> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(worldId)}/generate-assets/latest`,
  );
  const jobRaw = raw?.job;
  if (!jobRaw || typeof jobRaw !== 'object' || Array.isArray(jobRaw)) {
    return null;
  }
  return normalizeWorldAssetJob(jobRaw as Record<string, unknown>);
}

export async function getAssetJob(worldId: string, jobId: string): Promise<WorldAssetJob> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(worldId)}/generate-assets/${encodeURIComponent(jobId)}`,
  );
  return normalizeWorldAssetJob(raw);
}

export async function cancelAssetJob(worldId: string, jobId: string): Promise<WorldAssetJob> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(worldId)}/generate-assets/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
  );
  return normalizeWorldAssetJob(raw);
}

export async function generateSingleAsset(
  worldId: string,
  body: WorldSingleGenerateAssetPayload,
): Promise<WorldSingleAssetResult> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/worlds/${encodeURIComponent(worldId)}/generate-assets/single`,
    {
      method: 'POST',
      body: JSON.stringify(body),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    },
  );
  return {
    role: String(raw.role ?? body.role),
    target_id: typeof raw.target_id === 'string' && raw.target_id ? raw.target_id : null,
    floor_id: typeof raw.floor_id === 'string' && raw.floor_id ? raw.floor_id : null,
    asset_id: String(raw.asset_id ?? ''),
    asset_url: String(raw.asset_url ?? ''),
    prompt_used: String(raw.prompt_used ?? ''),
    backend_used: String(raw.backend_used ?? ''),
  };
}

export const worldApi = {
  listWorlds,
  getWorld,
  getWorldSchema,
  createWorld,
  updateWorld,
  deleteWorld,
  activateWorld,
  importWorldJson,
  importWorldFile,
  exportWorldJson,
  downloadWorldExport,
  aiPlanWorld,
  startGenerateAssets,
  getLatestAssetJob,
  getAssetJob,
  cancelAssetJob,
  generateSingleAsset,
};
