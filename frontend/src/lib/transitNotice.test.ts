import assert from 'node:assert/strict';
import test from 'node:test';
import {
  formatMoveNoticeReason,
  parseWalkCancelledPayload,
  shouldClearMovedNoticeOnWalkCancelled,
} from './transitNotice.ts';
import type { CharacterMovedNotice } from './types';

function makeNotice(overrides: Partial<CharacterMovedNotice> = {}): CharacterMovedNotice {
  return {
    character_id: 'char_a',
    character_name: '林汐',
    from_room_id: 'home_living',
    to_room_id: 'cafe_window',
    is_walking: true,
    ...overrides,
  };
}

test('parseWalkCancelledPayload extracts and trims character_id and optional walk_id', () => {
  assert.deepEqual(
    parseWalkCancelledPayload({
      type: 'character.walk_cancelled',
      character_id: '  char_a  ',
      walk_id: '  walk_123  ',
    }),
    { characterId: 'char_a', walkId: 'walk_123' },
  );

  assert.deepEqual(
    parseWalkCancelledPayload({
      character_id: 'char_a',
    }),
    { characterId: 'char_a' },
  );

  assert.deepEqual(
    parseWalkCancelledPayload({
      character_id: 'char_a',
      walk_id: '   ',
    }),
    { characterId: 'char_a' },
  );

  assert.deepEqual(
    parseWalkCancelledPayload({
      character_id: 'char_a',
      walk_id: 42,
    }),
    { characterId: 'char_a' },
  );
});

test('parseWalkCancelledPayload returns null for missing, blank, or non-string character_id', () => {
  assert.equal(parseWalkCancelledPayload({}), null);
  assert.equal(parseWalkCancelledPayload({ character_id: '' }), null);
  assert.equal(parseWalkCancelledPayload({ character_id: '   ' }), null);
  assert.equal(parseWalkCancelledPayload({ character_id: null, walk_id: 'walk_1' }), null);
  assert.equal(parseWalkCancelledPayload({ character_id: 123, walk_id: 'walk_1' }), null);
});

test('shouldClearMovedNoticeOnWalkCancelled clears same-character walking notice with or without walk_id', () => {
  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true, walk_id: 'walk_1' }),
      { characterId: 'char_a', walkId: 'walk_1' },
    ),
    true,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true, walk_id: 'walk_1' }),
      { characterId: 'char_a' },
    ),
    true,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true }),
      { characterId: 'char_a', walkId: 'walk_1' },
    ),
    true,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true }),
      { characterId: 'char_a' },
    ),
    true,
  );
});

test('shouldClearMovedNoticeOnWalkCancelled preserves newer walk when walk_id mismatches', () => {
  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true, walk_id: 'walk_new' }),
      { characterId: 'char_a', walkId: 'walk_old' },
    ),
    false,
  );
});

test('shouldClearMovedNoticeOnWalkCancelled preserves notice for different character or invalid input', () => {
  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ character_id: 'char_a', is_walking: true, walk_id: 'walk_1' }),
      { characterId: 'char_b', walkId: 'walk_1' },
    ),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(null, { characterId: 'char_a', walkId: 'walk_1' }),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true }),
      { characterId: '' },
    ),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: true }),
      { characterId: '   ' },
    ),
    false,
  );
});

test('shouldClearMovedNoticeOnWalkCancelled preserves arrived notice (is_walking: false) without matching walk_id', () => {
  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: false }),
      { characterId: 'char_a', walkId: 'walk_1' },
    ),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: false }),
      { characterId: 'char_a' },
    ),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: false, walk_id: 'walk_2' }),
      { characterId: 'char_a', walkId: 'walk_1' },
    ),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: false, walk_id: 'walk_2' }),
      { characterId: 'char_a' },
    ),
    false,
  );

  assert.equal(
    shouldClearMovedNoticeOnWalkCancelled(
      makeNotice({ is_walking: undefined }),
      { characterId: 'char_a', walkId: 'walk_1' },
    ),
    false,
  );
});

test('formatMoveNoticeReason maps internal source enums case-insensitively and trims whitespace', () => {
  const cases: ReadonlyArray<readonly [string, string]> = [
    ['minute_sync', '按日程安排'],
    ['  MINUTE_SYNC  ', '按日程安排'],
    ['schedule', '按日程安排'],
    ['\tSchedule\n', '按日程安排'],
    ['daily_regen', '按日程安排'],
    [' Daily_Regen ', '按日程安排'],
    ['user_interaction', '按对话约定'],
    ['  USER_INTERACTION  ', '按对话约定'],
    ['manual', '按你的安排'],
    [' Manual ', '按你的安排'],
    ['manual_invite', '按你的安排'],
    ['  MANUAL_INVITE\t', '按你的安排'],
    ['in_person_chat_hold', '继续陪你聊天'],
    [' In_Person_Chat_Hold ', '继续陪你聊天'],
  ];

  for (const [input, expected] of cases) {
    assert.equal(formatMoveNoticeReason(input), expected, `unexpected label for ${JSON.stringify(input)}`);
  }
});

test('formatMoveNoticeReason returns empty string for empty, blank, nullish, or non-string inputs', () => {
  assert.equal(formatMoveNoticeReason(), '');
  assert.equal(formatMoveNoticeReason(undefined), '');
  assert.equal(formatMoveNoticeReason(null), '');
  assert.equal(formatMoveNoticeReason(''), '');
  assert.equal(formatMoveNoticeReason('   \t\n  '), '');
  assert.equal(formatMoveNoticeReason(123 as unknown as string), '');
  assert.equal(formatMoveNoticeReason({} as unknown as string), '');
});

test('formatMoveNoticeReason preserves trimmed non-enum natural language reasons', () => {
  assert.equal(formatMoveNoticeReason('想去咖啡馆看会儿书'), '想去咖啡馆看会儿书');
  assert.equal(formatMoveNoticeReason('  去拿刚烤好的吐司  '), '去拿刚烤好的吐司');
  assert.equal(formatMoveNoticeReason('  去 Cafe 买拿铁  '), '去 Cafe 买拿铁');
  assert.equal(formatMoveNoticeReason('toString'), 'toString');
  assert.equal(formatMoveNoticeReason('constructor'), 'constructor');
});
