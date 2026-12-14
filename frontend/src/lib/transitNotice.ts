import type { CharacterMovedNotice } from './types';

const MOVE_NOTICE_REASON_LABELS: ReadonlyMap<string, string> = new Map([
  ['minute_sync', '按日程安排'],
  ['schedule', '按日程安排'],
  ['daily_regen', '按日程安排'],
  ['user_interaction', '按对话约定'],
  ['manual', '按你的安排'],
  ['manual_invite', '按你的安排'],
  ['in_person_chat_hold', '继续陪你聊天'],
]);

/**
 * Format `CharacterMovedNotice.reason` for display in the chat-room follow banner.
 *
 * - Maps internal backend source enums (case-insensitive, trimmed) to natural Chinese labels.
 * - Preserves non-enum natural language reasons trimmed as-is.
 * - Returns `''` for empty, whitespace-only, or non-string inputs.
 */
export function formatMoveNoticeReason(reason?: string | null): string {
  if (typeof reason !== 'string') return '';
  const trimmed = reason.trim();
  if (!trimmed) return '';
  return MOVE_NOTICE_REASON_LABELS.get(trimmed.toLowerCase()) ?? trimmed;
}

export interface WalkCancelledPayload {
  characterId: string;
  walkId?: string;
}

/**
 * Safely extract and trim `character_id` and optional `walk_id` from a
 * `character.walk_cancelled` WebSocket message.
 */
export function parseWalkCancelledPayload(
  msg: Record<string, unknown>,
): WalkCancelledPayload | null {
  if (!msg || typeof msg !== 'object') return null;
  const characterId = typeof msg.character_id === 'string' ? msg.character_id.trim() : '';
  if (!characterId) return null;
  const walkId = typeof msg.walk_id === 'string' ? msg.walk_id.trim() : '';
  return walkId ? { characterId, walkId } : { characterId };
}

/**
 * Decide whether the active `movedNotice` banner should be cleared when a
 * `character.walk_cancelled` event arrives.
 *
 * Rules:
 * - Ignore if there is no notice, no characterId, or the notice belongs to another character.
 * - When both sides carry a non-empty `walk_id`, clear only on an exact match so a late
 *   cancellation for an older walk never dismisses a newer walk's banner.
 * - Otherwise clear only while `notice.is_walking` is truthy so an already-arrived
 *   (`is_walking: false`) notice is never dismissed erroneously.
 */
export function shouldClearMovedNoticeOnWalkCancelled(
  notice: CharacterMovedNotice | null,
  payload: WalkCancelledPayload,
): boolean {
  const targetCharId = typeof payload.characterId === 'string' ? payload.characterId.trim() : '';
  if (!notice || !targetCharId || notice.character_id !== targetCharId) {
    return false;
  }
  const payloadWalkId = typeof payload.walkId === 'string' ? payload.walkId.trim() : '';
  const noticeWalkId = typeof notice.walk_id === 'string' ? notice.walk_id.trim() : '';
  if (payloadWalkId && noticeWalkId) {
    return noticeWalkId === payloadWalkId;
  }
  return Boolean(notice.is_walking);
}
