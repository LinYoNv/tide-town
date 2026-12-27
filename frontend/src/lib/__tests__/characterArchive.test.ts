import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CHARACTER_ARCHIVE_COPY,
  formatArchivedDmBannerText,
  formatArchivedSectionTitle,
  formatDisableConfirmTitle,
  formatPhoneArchivedSummary,
  formatToggleEnabledToast,
  isArchivedCharacter,
  isArchivedPhoneDm,
  parseCharacterEnabledChangedEvent,
  partitionCharactersByEnabled,
} from '../characterArchive.ts';
import {
  buildMessageMenuGroups,
  flattenMessageMenuItems,
} from '../chatMessageMenu.ts';

interface MockChar {
  id: string;
  name: string;
  enabled: boolean;
  order: number;
}

test('partitionCharactersByEnabled stably preserves ordering and does not mutate input', () => {
  const input: MockChar[] = [
    { id: 'c1', name: '旅人甲', enabled: true, order: 1 },
    { id: 'c2', name: '旅人乙', enabled: false, order: 2 },
    { id: 'c3', name: '旅人丙', enabled: true, order: 3 },
    { id: 'c4', name: '旅人丁', enabled: false, order: 4 },
    { id: 'c5', name: '旅人戊', enabled: true, order: 5 },
  ];
  const snapshot = [...input];

  const { active, archived } = partitionCharactersByEnabled(input);

  assert.deepEqual(
    active.map((c) => c.id),
    ['c1', 'c3', 'c5'],
  );
  assert.deepEqual(
    archived.map((c) => c.id),
    ['c2', 'c4'],
  );
  assert.deepEqual(input, snapshot);
  // Referential identity of elements is preserved
  assert.equal(active[0], input[0]);
  assert.equal(archived[0], input[1]);
});

test('partitionCharactersByEnabled handles empty, all-active, and all-archived inputs', () => {
  assert.deepEqual(partitionCharactersByEnabled([]), { active: [], archived: [] });

  const allActive = [
    { id: 'a1', enabled: true },
    { id: 'a2', enabled: true },
  ];
  const resActive = partitionCharactersByEnabled(allActive);
  assert.equal(resActive.active.length, 2);
  assert.equal(resActive.archived.length, 0);

  const allArchived = [
    { id: 'z1', enabled: false },
    { id: 'z2', enabled: false },
  ];
  const resArchived = partitionCharactersByEnabled(allArchived);
  assert.equal(resArchived.active.length, 0);
  assert.equal(resArchived.archived.length, 2);
});

test('isArchivedCharacter handles null, undefined, active, and archived characters', () => {
  assert.equal(isArchivedCharacter(null), false);
  assert.equal(isArchivedCharacter(undefined), false);
  assert.equal(isArchivedCharacter({ enabled: true }), false);
  assert.equal(isArchivedCharacter({ enabled: false }), true);
});

test('isArchivedPhoneDm returns true only for non-group phone DMs with disabled target', () => {
  const archivedChar = { enabled: false };
  const activeChar = { enabled: true };

  assert.equal(isArchivedPhoneDm('phone', archivedChar), true);
  assert.equal(isArchivedPhoneDm('phone', archivedChar, false), true);
  assert.equal(isArchivedPhoneDm('phone', archivedChar, true), false);
  assert.equal(isArchivedPhoneDm('phone', activeChar), false);
  assert.equal(isArchivedPhoneDm('phone', undefined), false);
  assert.equal(isArchivedPhoneDm('phone', null), false);
  assert.equal(isArchivedPhoneDm('in_person', archivedChar), false);
  assert.equal(isArchivedPhoneDm('in_person', activeChar), false);
});

test('parseCharacterEnabledChangedEvent parses top-level and nested payloads and rejects malformed packets', () => {
  assert.deepEqual(
    parseCharacterEnabledChangedEvent({
      type: 'character.enabled_changed',
      character_id: ' char_alpha ',
      enabled: false,
    }),
    { characterId: 'char_alpha', enabled: false },
  );

  assert.deepEqual(
    parseCharacterEnabledChangedEvent({
      type: 'character.enabled_changed',
      payload: { character_id: 'char_beta', enabled: true },
    }),
    { characterId: 'char_beta', enabled: true },
  );

  assert.deepEqual(
    parseCharacterEnabledChangedEvent({
      character_id: 'char_gamma',
      enabled: 0,
    }),
    { characterId: 'char_gamma', enabled: false },
  );

  assert.deepEqual(
    parseCharacterEnabledChangedEvent({
      character_id: 'char_delta',
      enabled: 1,
    }),
    { characterId: 'char_delta', enabled: true },
  );

  assert.equal(parseCharacterEnabledChangedEvent(null), null);
  assert.equal(parseCharacterEnabledChangedEvent(undefined), null);
  assert.equal(parseCharacterEnabledChangedEvent({ character_id: '   ', enabled: false }), null);
  assert.equal(parseCharacterEnabledChangedEvent({ character_id: 'char_alpha' }), null);
  assert.equal(
    parseCharacterEnabledChangedEvent({ character_id: 'char_alpha', enabled: 'false' }),
    null,
  );
});

test('copy constants and formatters produce expected consistent zh-CN strings', () => {
  assert.equal(formatDisableConfirmTitle('住民甲'), '停用封存「住民甲」？');
  assert.equal(formatArchivedSectionTitle(2), '已停用封存（2）');
  assert.equal(formatArchivedSectionTitle(-3), '已停用封存（0）');
  assert.equal(formatPhoneArchivedSummary(3), '已停用封存（3）· 只读翻看历史聊天');
  assert.equal(
    formatArchivedDmBannerText('住民甲'),
    '「住民甲」当前已停用封存 · 历史消息与记忆已完整保留，此处仅供翻看',
  );
  assert.match(formatToggleEnabledToast('住民甲', false), /已停用封存「住民甲」/);
  assert.match(formatToggleEnabledToast('住民甲', true), /已重新启用「住民甲」/);
  assert.match(CHARACTER_ARCHIVE_COPY.disableConfirmDescription, /绝不删除/);
  assert.match(CHARACTER_ARCHIVE_COPY.heroArchivedNotice, /已停用封存/);
  assert.match(CHARACTER_ARCHIVE_COPY.scheduleArchivedNotice, /已停用封存/);
});

test('buildMessageMenuGroups strips mutating actions (reply, regenerate, recall) when readOnlyArchived is true', () => {
  const charReadOnly = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 42,
      senderType: 'character',
      canBookmark: true,
      readOnlyArchived: true,
    }),
  ).map((item) => item.id);
  assert.deepEqual(charReadOnly, ['copy', 'bookmark', 'inspect_prompt']);

  const userReadOnly = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 43,
      senderType: 'user',
      canBookmark: true,
      readOnlyArchived: true,
    }),
  ).map((item) => item.id);
  assert.deepEqual(userReadOnly, ['copy', 'bookmark']);

  // Active chats still expose full action set unchanged
  const charActive = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 42,
      senderType: 'character',
      canBookmark: true,
      readOnlyArchived: false,
    }),
  ).map((item) => item.id);
  assert.deepEqual(charActive, ['reply', 'copy', 'bookmark', 'regenerate', 'inspect_prompt', 'recall']);
});
