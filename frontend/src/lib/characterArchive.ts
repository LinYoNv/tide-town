/**
 * Pure domain helpers and unified UI copy for character pause/archive ("停用封存")
 * lifecycle states across Characters, Schedule, Phone List, and Chat Room views.
 */

export interface ArchivableCharacterLike {
  id?: string;
  name?: string;
  enabled: boolean;
}

export interface PartitionedCharacters<T extends ArchivableCharacterLike> {
  active: T[];
  archived: T[];
}

export interface CharacterEnabledChangedEvent {
  characterId: string;
  enabled: boolean;
}

export const CHARACTER_ARCHIVE_COPY = {
  archivedBadge: '已停用封存',
  archivedCompactBadge: '封存',
  disableActionLabel: '停用',
  enableActionLabel: '重新启用',
  disablingLabel: '停用中…',
  enablingLabel: '启用中…',
  disableConfirmCancelLabel: '取消',
  disableConfirmOkLabel: '确认停用封存',
  disableConfirmDescription:
    '停用后将立即停止所有小镇活动与在途步行/约定；全部聊天记录、长期记忆、日记、衣橱与人设都会原样封存、绝不删除，随时可一键恢复。',
  heroArchivedNotice:
    '已停用封存 · 所有活动已暂停，历史记忆、日记与聊天记录已完整保留',
  heroActiveMessageLabel: '发消息',
  heroArchivedMessageLabel: '查看历史记录',
  scheduleArchivedNotice:
    '该角色当前已停用封存，所有后台活动与日程生成已暂停；历史日程与记忆已完整保留，重新启用后即可恢复日程安排。',
  scheduleEmptyGenerateDisabledLabel: '已停用封存，暂不可生成日程',
  phoneArchivedSubtext: '已停用封存 · 只读翻看历史记录',
  archivedDmFooterTitle: '已停用封存 · 当前会话为只读模式',
  archivedDmFooterSubtitle:
    '历史聊天记录与记忆已完整保留，暂不可发消息或上传图片；重新启用后即可立刻恢复聊天。',
  archivedDmEmptyHint: '暂无与她的历史手机消息；如需重新开始对话，可点击上方或下方「重新启用」。',
  archivedDmPresenceLabel: '已停用封存 · 只读历史记录',
} as const;

/**
 * Stably partition characters into `{ active, archived }` preserving the exact
 * relative ordering within each bucket without mutating the input array.
 */
export function partitionCharactersByEnabled<T extends ArchivableCharacterLike>(
  characters: readonly T[],
): PartitionedCharacters<T> {
  const active: T[] = [];
  const archived: T[] = [];
  for (const ch of characters) {
    if (ch.enabled) {
      active.push(ch);
    } else {
      archived.push(ch);
    }
  }
  return { active, archived };
}

/** Whether a character exists and is currently paused/archived (`enabled === false`). */
export function isArchivedCharacter(
  character: Pick<ArchivableCharacterLike, 'enabled'> | null | undefined,
): boolean {
  return Boolean(character && !character.enabled);
}

/**
 * Whether a chat view is a 1-on-1 phone DM targeting a paused/archived character
 * (must be rendered in read-only mode with a one-click re-enable CTA).
 */
export function isArchivedPhoneDm(
  mode: 'in_person' | 'phone',
  dmChar: Pick<ArchivableCharacterLike, 'enabled'> | null | undefined,
  isGroup = false,
): boolean {
  return mode === 'phone' && !isGroup && Boolean(dmChar && !dmChar.enabled);
}

/**
 * Parse a `character.enabled_changed` WebSocket payload (top-level or nested under `payload`).
 * Returns `null` when required fields are absent or malformed.
 */
export function parseCharacterEnabledChangedEvent(
  raw: Record<string, unknown> | null | undefined,
): CharacterEnabledChangedEvent | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const inner =
    raw.payload && typeof raw.payload === 'object' && !Array.isArray(raw.payload)
      ? (raw.payload as Record<string, unknown>)
      : raw;

  const rawId = raw.character_id ?? inner.character_id;
  const characterId = typeof rawId === 'string' ? rawId.trim() : '';
  if (!characterId) return null;

  const rawEnabled = raw.enabled !== undefined ? raw.enabled : inner.enabled;
  let enabled: boolean | null = null;
  if (typeof rawEnabled === 'boolean') {
    enabled = rawEnabled;
  } else if (rawEnabled === 1) {
    enabled = true;
  } else if (rawEnabled === 0) {
    enabled = false;
  }
  if (enabled === null) return null;

  return { characterId, enabled };
}

export function formatDisableConfirmTitle(characterName: string): string {
  return `停用封存「${characterName}」？`;
}

export function formatArchivedSectionTitle(archivedCount: number): string {
  const safeCount = Math.max(0, Math.floor(archivedCount));
  return `已停用封存（${safeCount}）`;
}

export function formatPhoneArchivedSummary(archivedCount: number): string {
  const safeCount = Math.max(0, Math.floor(archivedCount));
  return `已停用封存（${safeCount}）· 只读翻看历史聊天`;
}

export function formatArchivedDmBannerText(characterName: string): string {
  return `「${characterName}」当前已停用封存 · 历史消息与记忆已完整保留，此处仅供翻看`;
}

export function formatToggleEnabledToast(characterName: string, enabled: boolean): string {
  return enabled
    ? `已重新启用「${characterName}」，她已回到小镇恢复活动`
    : `已停用封存「${characterName}」，活动已暂停且全部记忆与记录已完整保留`;
}
