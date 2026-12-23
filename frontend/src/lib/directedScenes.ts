import { apiRequest, normalizeMessage } from './api';
import type { TimelineMessage } from './types';

export interface DirectedScene {
  scene_id: string;
  initiator_id: string;
  target_id: string;
  transport: 'phone' | 'in_person' | 'move';
  status: 'running' | 'waiting' | 'completed' | 'failed' | 'cancelled';
  directive: string;
  created_at: string;
  updated_at: string;
  report_status: 'pending' | 'sent' | 'withheld' | 'failed';
  report_reason: string;
  report_message_id: number | null;
  room_id: string | null;
  error: string;
}
export interface DirectedSceneDetail extends DirectedScene {
  messages: TimelineMessage[];
  report_message: TimelineMessage | null;
}
export async function listDirectedScenes(): Promise<DirectedScene[]> {
  const result = await apiRequest<{ scenes: DirectedScene[] }>('/api/backstage/scenes');
  return result.scenes;
}
export async function getDirectedScene(id: string): Promise<DirectedSceneDetail> {
  const result = await apiRequest<DirectedScene & { messages: Record<string, unknown>[]; report_message: Record<string, unknown> | null }>(`/api/backstage/scenes/${encodeURIComponent(id)}`);
  return { ...result, messages: result.messages.map(normalizeMessage), report_message: result.report_message ? normalizeMessage(result.report_message) : null };
}
export async function cancelDirectedScene(id: string): Promise<void> {
  await apiRequest(`/api/backstage/scenes/${encodeURIComponent(id)}/cancel`, { method: 'POST' });
}
