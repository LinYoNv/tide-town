import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { changeLabel, wearState } from '../wearState.ts';
import type { OutfitLog } from '../types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');
const PAGES_ROOT = path.join(FRONTEND_ROOT, 'src', 'pages');

function readPage(fileName: string): string {
  return fs.readFileSync(path.join(PAGES_ROOT, fileName), 'utf8');
}

function makeLog(overrides: Partial<OutfitLog> = {}): OutfitLog {
  return {
    id: 'log-1',
    character_id: 'char_a',
    local_date: '2027-01-01',
    hour: 9,
    wardrobe_item_id: null,
    outfit_name: '米白针织衫',
    outfit_description: '米白针织衫配牛仔裤',
    visual_tags: '针织衫, 牛仔裤',
    accessories_text: '',
    state_note: '',
    image_asset_id: null,
    source: 'manual',
    locked_by_user: false,
    trigger_message_id: null,
    created_at: '2027-01-01T09:00:00Z',
    ...overrides,
  };
}

test('wearState distinguishes unknown, empty and worn snapshots', () => {
  assert.equal(wearState(null), 'unknown');
  assert.equal(wearState(undefined), 'unknown');

  // Missing or blank state notes on a stored snapshot still mean "worn".
  assert.equal(wearState({}), 'worn');
  assert.equal(wearState({ state_note: '   ' }), 'worn');
  assert.equal(wearState({ state_note: '睡醒后换好的家居服' }), 'worn');

  assert.equal(wearState({ state_note: '脱下' }), 'empty');
  assert.equal(wearState({ state_note: '全部衣物已脱下' }), 'empty');
  assert.equal(wearState({ state_note: '所有衣服已脱下' }), 'empty');
  assert.equal(wearState({ state_note: '现在已全裸' }), 'empty');
  assert.equal(wearState({ state_note: '一丝不挂' }), 'empty');
});

test('wearState reads only the newest sentence of a multi-sentence state note', () => {
  assert.equal(wearState({ state_note: '全部衣物已脱下。已穿上米白针织衫' }), 'worn');
  assert.equal(wearState({ state_note: '正在穿着针织衫；现在已经全裸' }), 'empty');
  assert.equal(wearState({ state_note: '刚洗完澡，\n穿戴整齐' }), 'worn');
  // A single sentence that matches neither pattern falls back to "worn".
  assert.equal(wearState({ state_note: '衣物有些褶皱' }), 'worn');
});

test('changeLabel derives the transition from the adjacent, same-character snapshot', () => {
  const worn = makeLog({ id: 'b', state_note: '穿戴整齐' });
  const olderWorn = makeLog({ id: 'a', state_note: '穿戴整齐' });
  const empty = makeLog({ id: 'c', state_note: '全部衣物已脱下' });

  // An undressed snapshot is always labelled as removed.
  assert.equal(changeLabel(empty, worn), '已卸下');
  // First record in history (or a foreign character) yields no inferred action.
  assert.equal(changeLabel(worn), '穿搭记录');
  assert.equal(changeLabel(worn, makeLog({ id: 'z', character_id: 'char_b', state_note: '全部衣物已脱下' })), '穿搭记录');
  // Dressing again after the previous snapshot was undressed.
  assert.equal(changeLabel(worn, empty), '穿上');
  // Same outfit text -> a note/tag/accessory edit, or a plain repeat.
  assert.equal(changeLabel(worn, olderWorn), '同款记录');
  assert.equal(changeLabel(makeLog({ state_note: '穿戴整齐，头发微乱' }), olderWorn), '状态调整');
  assert.equal(changeLabel(makeLog({ accessories_text: '米色围巾' }), olderWorn), '状态调整');
  // Different outfit -> an explicit outfit swap.
  assert.equal(changeLabel(makeLog({ outfit_name: '黑色长裙' }), olderWorn), '换装');
});

test('FreeDressingPanel replaces window.confirm with ConfirmDialog and resets on character switch', () => {
  const src = readPage('FreeDressingPanel.tsx');

  assert.ok(!src.includes('window.confirm'), 'FreeDressingPanel.tsx must not call window.confirm');
  assert.ok(
    src.includes("import { ConfirmDialog } from '../components/ConfirmDialog';"),
    'FreeDressingPanel.tsx must reuse the shared ConfirmDialog',
  );
  assert.ok(src.includes('<ConfirmDialog'), 'FreeDressingPanel.tsx must render a <ConfirmDialog>');
  assert.ok(
    /useEffect\(\(\) => \{\s*setPendingConfirm\(null\);\s*setCurrent\(undefined\);\s*\+\+splitSeqRef\.current;\s*\}, \[characterId\]\);/.test(src),
    'FreeDressingPanel.tsx must clear pendingConfirm and current when characterId changes',
  );
});

test('FreeDressingPanel snapshots the outfit version into pendingConfirm and submits it', () => {
  const src = readPage('FreeDressingPanel.tsx');

  assert.ok(
    /type PendingConfirm = \{\s*action: 'replace-draft' \| 'wear-over-removed';\s*(?:\/\/[^\n]*\n\s*)*expectedVersion\?: string;\s*\};/.test(src),
    'pendingConfirm must carry the version snapshot taken when the dialog opens',
  );
  assert.ok(
    /setPendingConfirm\(\{ action: 'wear-over-removed', expectedVersion: current\.version \}\)/.test(src),
    'the wear-over-removed dialog must record the current snapshot version',
  );
  assert.ok(
    /function wear\(change: WearChange, expectedVersionOverride\?: string\)/.test(src),
    'wear() must accept an expectedVersion override',
  );
  assert.ok(
    /version: expectedVersionOverride \?\? current\.version,/.test(src),
    'wear() must submit the override version, falling back to the current snapshot',
  );
  assert.ok(
    /wear\(\{ pieces: draft\.pieces, category \}, pending\.expectedVersion\);/.test(src),
    'confirmPending() must forward the snapshotted version to wear()',
  );
});

test('FreeDressingPanel never clears the current snapshot on failure paths', () => {
  const src = readPage('FreeDressingPanel.tsx');

  // Only the character-switch effect may drop `current`; a failed wear or
  // refresh keeps the last good snapshot so the reading placeholder never flashes.
  const clears = src.match(/setCurrent\(undefined\)/g) ?? [];
  assert.equal(clears.length, 1, 'setCurrent(undefined) must appear exactly once, in the character-switch effect');
  assert.ok(
    /useEffect\(\(\) => \{\s*setPendingConfirm\(null\);\s*setCurrent\(undefined\);\s*\+\+splitSeqRef\.current;\s*\}, \[characterId\]\);/.test(src),
    'the single setCurrent(undefined) must belong to the characterId switch',
  );

  const wearBody = src.slice(src.indexOf('function wear('), src.indexOf('function copyCurrent()'));
  assert.ok(
    !/setCurrent\(undefined\)/.test(wearBody),
    'wear() must not clear the snapshot when the wear request fails',
  );
  const loadBody = src.slice(
    src.indexOf('apiRequest<Snapshot>(`${url}/current`'),
    src.indexOf('}, [open, data?.free_dressing, data?.ai_dressing, url, outfit, revision])'),
  );
  assert.ok(
    loadBody.length > 0 && !/setCurrent\(undefined\)/.test(loadBody),
    'the /current refresh must not clear the snapshot when the read fails',
  );
});

test('WardrobePage keeps the wearState import at the top and avoids unmapped theme colors', () => {
  const src = readPage('WardrobePage.tsx');
  const importIndex = src.indexOf("import { wearState, changeLabel } from '../lib/wearState';");

  assert.ok(importIndex >= 0, 'WardrobePage.tsx must import wearState/changeLabel from ../lib/wearState');
  assert.ok(
    importIndex < src.indexOf('type WardrobeRefGenBackend'),
    'the wearState import must sit in the top import block, before any local type declaration',
  );

  for (const unmapped of ['#EADCCC', '#995437', '#816D5C']) {
    assert.ok(
      !src.includes(unmapped),
      `WardrobePage.tsx must not use the unmapped world-theme color ${unmapped}`,
    );
  }
});

test('FreeDressingPanel refreshes weather on AI changes and ignores stale previews', () => {
  const src = readPage('FreeDressingPanel.tsx');
  assert.doesNotMatch(src, /#(?:F6F1EA|725541|E8D0BD)/i);
  assert.match(src, /\[open, data\?\.free_dressing, data\?\.ai_dressing, url, outfit, revision\]/);
  assert.match(src, /const splitSeqRef = useRef\(0\)/);
  const split = src.slice(src.indexOf('function splitCurrent()'), src.indexOf('function copyCurrent()'));
  assert.match(split, /const seq = \+\+splitSeqRef\.current;[\s\S]*\/preview[\s\S]*if \(seq !== splitSeqRef\.current .*\) return;\s*setDraft\(result\)/);
  assert.match(src, /current\.legacy\.description && current\.legacy\.visual_tags/);
});
