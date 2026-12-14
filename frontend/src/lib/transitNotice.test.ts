import assert from 'node:assert/strict';
import test from 'node:test';
import {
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
