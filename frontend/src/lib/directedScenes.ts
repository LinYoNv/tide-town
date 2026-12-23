import { apiRequest, normalizeMessage } from './api';
import type { TimelineMessage } from './types';

export type DirectedSceneTransport = 'phone' | 'in_person' | 'move';
export type DirectedSceneStatus =
  | 'waiting'
  | 'running'
  | 'completed'
  | 'cancelled'
  | 'failed';
export type DirectedSceneReportStatus = 'pending' | 'sent' | 'withheld' | 'failed';
export type DirectedSceneReportPolicy = 'auto' | 'always' | 'never';

export interface DirectedScene {
  scene_id: string;
  world_id: string;
  initiator_id: string;
  target_id: string;
  transport: DirectedSceneTransport;
  room_id: string | null;
  directive: string;
  status: DirectedSceneStatus;
  report_status: DirectedSceneReportStatus;
  report_policy: DirectedSceneReportPolicy;
  report_reason: string;
  wake_target: boolean;
  source_message_id: number | null;
  source_room_key: string | null;
  report_message_id: number | null;
  error: string;
  created_at: string;
  updated_at: string;
  expires_at: string | null;
}

export interface DirectedSceneDetail extends DirectedScene {
  messages: TimelineMessage[];
  report_message: TimelineMessage | null;
}

export interface ListDirectedScenesParams {
  limit?: number;
  status?: DirectedSceneStatus;
}

export interface CreateDirectedScenePayload {
  initiator_id: string;
  target_id: string;
  directive: string;
  transport?: DirectedSceneTransport;
  room_id?: string | null;
  report_policy?: DirectedSceneReportPolicy;
  wake_target?: boolean;
  source_message_id?: number | null;
  source_room_key?: string | null;
}

export interface DirectedSceneSsePayload {
  scene: DirectedScene;
  roomKey: string | null;
  initiatorName: string | null;
  targetName: string | null;
  roomName: string | null;
}

const VALID_TRANSPORTS = new Set<DirectedSceneTransport>(['phone', 'in_person', 'move']);
const VALID_STATUSES = new Set<DirectedSceneStatus>([
  'waiting',
  'running',
  'completed',
  'cancelled',
  'failed',
]);
const VALID_REPORT_STATUSES = new Set<DirectedSceneReportStatus>([
  'pending',
  'sent',
  'withheld',
  'failed',
]);
const VALID_REPORT_POLICIES = new Set<DirectedSceneReportPolicy>([
  'auto',
  'always',
  'never',
]);

const SCENE_STATUS_LABELS: Record<string, string> = {
  waiting: '等待醒来或回复',
  running: '交流中',
  completed: '交流结束',
  cancelled: '已结束委托',
  failed: '交流中断',
};

const SCENE_TRANSPORT_LABELS: Record<string, string> = {
  phone: '手机私聊',
  in_person: '同房当面',
  move: '前往后当面聊',
};

const SCENE_REPORT_LABELS: Record<string, string> = {
  sent: '已告诉你',
  withheld: '未主动转告',
  failed: '汇报未送达',
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value));
}

function asTrimmedNullableString(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function asNullableInt(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return Math.trunc(value);
  }
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) {
      return Math.trunc(parsed);
    }
  }
  return null;
}

function asBoolean(value: unknown): boolean {
  if (typeof value === 'boolean') return value;
  if (value === 1 || value === 'true') return true;
  return false;
}

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

export function isActiveDirectedSceneStatus(status: string): boolean {
  return status === 'running' || status === 'waiting';
}

export function resolveSceneStatusLabel(status: string): string {
  if (Object.hasOwn(SCENE_STATUS_LABELS, status)) {
    return SCENE_STATUS_LABELS[status];
  }
  return status || '未知状态';
}

export function resolveTransportLabel(transport: string): string {
  if (Object.hasOwn(SCENE_TRANSPORT_LABELS, transport)) {
    return SCENE_TRANSPORT_LABELS[transport];
  }
  return transport || '互动';
}

export function resolveReportBadgeLabel(
  reportStatus: string,
  sceneStatus?: string,
): string {
  if (reportStatus === 'pending') {
    return sceneStatus && isActiveDirectedSceneStatus(sceneStatus)
      ? '等待交流结束'
      : '待转告';
  }
  if (Object.hasOwn(SCENE_REPORT_LABELS, reportStatus)) {
    return SCENE_REPORT_LABELS[reportStatus];
  }
  return reportStatus || '未知';
}

/**
 * Safely format an ISO timestamp as `MM/DD HH:mm`.
 * Returns an empty string for empty, nullish, or invalid timestamps.
 */
export function formatSceneTimeStamp(iso: string | null | undefined): string {
  if (typeof iso !== 'string' || !iso.trim()) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '';
  return `${pad2(dt.getMonth() + 1)}/${pad2(dt.getDate())} ${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
}

/**
 * Safely format an ISO timestamp as `HH:mm`.
 * Returns an empty string for empty, nullish, or invalid timestamps.
 */
export function formatSceneClockTime(iso: string | null | undefined): string {
  if (typeof iso !== 'string' || !iso.trim()) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '';
  return `${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
}

export function normalizeDirectedScene(raw: unknown): DirectedScene | null {
  if (!isRecord(raw)) return null;
  const sceneId = asTrimmedNullableString(raw.scene_id);
  if (!sceneId) return null;

  const transportRaw = typeof raw.transport === 'string' ? raw.transport.trim() : '';
  const transport: DirectedSceneTransport = VALID_TRANSPORTS.has(
    transportRaw as DirectedSceneTransport,
  )
    ? (transportRaw as DirectedSceneTransport)
    : 'phone';

  const statusRaw = typeof raw.status === 'string' ? raw.status.trim() : '';
  const status: DirectedSceneStatus = VALID_STATUSES.has(statusRaw as DirectedSceneStatus)
    ? (statusRaw as DirectedSceneStatus)
    : 'waiting';

  const reportStatusRaw =
    typeof raw.report_status === 'string' ? raw.report_status.trim() : '';
  const report_status: DirectedSceneReportStatus = VALID_REPORT_STATUSES.has(
    reportStatusRaw as DirectedSceneReportStatus,
  )
    ? (reportStatusRaw as DirectedSceneReportStatus)
    : 'pending';

  const reportPolicyRaw =
    typeof raw.report_policy === 'string' ? raw.report_policy.trim() : '';
  const report_policy: DirectedSceneReportPolicy = VALID_REPORT_POLICIES.has(
    reportPolicyRaw as DirectedSceneReportPolicy,
  )
    ? (reportPolicyRaw as DirectedSceneReportPolicy)
    : 'auto';

  return {
    scene_id: sceneId,
    world_id: typeof raw.world_id === 'string' ? raw.world_id : '',
    initiator_id: typeof raw.initiator_id === 'string' ? raw.initiator_id : '',
    target_id: typeof raw.target_id === 'string' ? raw.target_id : '',
    transport,
    room_id: asTrimmedNullableString(raw.room_id),
    directive: typeof raw.directive === 'string' ? raw.directive : '',
    status,
    report_status,
    report_policy,
    report_reason: typeof raw.report_reason === 'string' ? raw.report_reason : '',
    wake_target: asBoolean(raw.wake_target),
    source_message_id: asNullableInt(raw.source_message_id),
    source_room_key: asTrimmedNullableString(raw.source_room_key),
    report_message_id: asNullableInt(raw.report_message_id),
    error: typeof raw.error === 'string' ? raw.error : '',
    created_at: typeof raw.created_at === 'string' ? raw.created_at : '',
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
    expires_at: asTrimmedNullableString(raw.expires_at),
  };
}

export function normalizeDirectedSceneDetail(raw: unknown): DirectedSceneDetail | null {
  if (!isRecord(raw)) return null;
  const wrappedScene = isRecord(raw.scene) ? raw.scene : null;
  const baseSource = wrappedScene ? { ...wrappedScene, ...raw } : raw;
  const scene = normalizeDirectedScene(baseSource);
  if (!scene) return null;

  const rawMessages = Array.isArray(raw.messages)
    ? raw.messages
    : wrappedScene && Array.isArray(wrappedScene.messages)
      ? wrappedScene.messages
      : [];
  const messages: TimelineMessage[] = rawMessages
    .filter(isRecord)
    .map((item) => normalizeMessage(item));

  const rawReportMessage =
    raw.report_message !== undefined
      ? raw.report_message
      : wrappedScene
        ? wrappedScene.report_message
        : null;
  const report_message = isRecord(rawReportMessage)
    ? normalizeMessage(rawReportMessage)
    : null;

  return {
    ...scene,
    messages,
    report_message,
  };
}

export function parseDirectedSceneSsePayload(raw: unknown): DirectedSceneSsePayload | null {
  if (!isRecord(raw)) return null;
  const sceneSource = isRecord(raw.scene) ? raw.scene : raw;
  const scene = normalizeDirectedScene(sceneSource);
  if (!scene) return null;

  return {
    scene,
    roomKey: asTrimmedNullableString(raw.room_key) ?? scene.source_room_key,
    initiatorName: asTrimmedNullableString(raw.initiator_name),
    targetName: asTrimmedNullableString(raw.target_name),
    roomName: asTrimmedNullableString(raw.room_name),
  };
}

export async function listDirectedScenes(
  params?: ListDirectedScenesParams,
): Promise<DirectedScene[]> {
  const qs = new URLSearchParams();
  const limit =
    typeof params?.limit === 'number' && Number.isFinite(params.limit) && params.limit > 0
      ? Math.trunc(params.limit)
      : 30;
  qs.set('limit', String(limit));
  if (params?.status) {
    qs.set('status', params.status);
  }
  const result = await apiRequest<{ scenes?: unknown }>(
    `/api/backstage/scenes?${qs.toString()}`,
  );
  if (!isRecord(result) || !Array.isArray(result.scenes)) {
    return [];
  }
  return result.scenes
    .map((item) => normalizeDirectedScene(item))
    .filter((item): item is DirectedScene => item !== null);
}

export async function getDirectedScene(sceneId: string): Promise<DirectedSceneDetail> {
  const result = await apiRequest<unknown>(
    `/api/backstage/scenes/${encodeURIComponent(sceneId)}`,
  );
  const normalized = normalizeDirectedSceneDetail(result);
  if (!normalized) {
    throw new Error('无效的委托交流详情响应');
  }
  return normalized;
}

export async function createDirectedScene(
  payload: CreateDirectedScenePayload,
): Promise<DirectedSceneDetail> {
  const result = await apiRequest<unknown>('/api/backstage/scenes', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  const normalized = normalizeDirectedSceneDetail(result);
  if (!normalized) {
    throw new Error('无效的委托交流创建响应');
  }
  return normalized;
}

export async function cancelDirectedScene(sceneId: string): Promise<DirectedSceneDetail> {
  const result = await apiRequest<unknown>(
    `/api/backstage/scenes/${encodeURIComponent(sceneId)}/cancel`,
    { method: 'POST' },
  );
  const normalized = normalizeDirectedSceneDetail(result);
  if (!normalized) {
    throw new Error('无效的结束委托响应');
  }
  return normalized;
}
