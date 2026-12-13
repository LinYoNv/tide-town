import assert from 'node:assert/strict';
import test from 'node:test';
import {
  LONG_PRESS_DELAY_MS,
  LONG_PRESS_MOVE_THRESHOLD_PX,
  MENU_VIEWPORT_MARGIN_PX,
  buildMessageMenuGroups,
  canOpenMessageMenu,
  computeContextMenuPosition,
  computePointerDistance,
  flattenMessageMenuItems,
  formatMenuPreviewExcerpt,
  getNextEnabledMenuIndex,
  isContextMenuKeyboardShortcut,
  isLongPressExcludedTarget,
  resolveMenuPresentation,
  shouldBypassCustomContextMenu,
  shouldCancelLongPress,
} from './chatMessageMenu.ts';

function hasLoneSurrogate(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        i += 1;
        continue;
      }
      return true;
    }
    if (code >= 0xdc00 && code <= 0xdfff) return true;
  }
  return false;
}

test('canOpenMessageMenu rejects streaming, unsaved, and system_event messages', () => {
  assert.equal(
    canOpenMessageMenu({ messageId: 12, senderType: 'user', isStreaming: false }),
    true,
  );
  assert.equal(
    canOpenMessageMenu({ messageId: 12, senderType: 'character', isStreaming: false }),
    true,
  );
  assert.equal(
    canOpenMessageMenu({ messageId: 12, senderType: 'character', isStreaming: true }),
    false,
  );
  assert.equal(
    canOpenMessageMenu({ messageId: 0, senderType: 'user', isStreaming: false }),
    false,
  );
  assert.equal(
    canOpenMessageMenu({ messageId: -5, senderType: 'character', isStreaming: false }),
    false,
  );
  assert.equal(
    canOpenMessageMenu({ messageId: Number.NaN, senderType: 'user', isStreaming: false }),
    false,
  );
  assert.equal(
    canOpenMessageMenu({ messageId: 99, senderType: 'system_event', isStreaming: false }),
    false,
  );

  assert.deepEqual(
    buildMessageMenuGroups({ messageId: 99, senderType: 'system_event' }),
    [],
  );
  assert.deepEqual(
    buildMessageMenuGroups({ messageId: 12, senderType: 'character', isStreaming: true }),
    [],
  );
});

test('buildMessageMenuGroups returns exact user vs character item sets, groups, and testIds', () => {
  const userGroups = buildMessageMenuGroups({
    messageId: 101,
    senderType: 'user',
    canBookmark: true,
    bookmarked: false,
    copied: false,
  });

  assert.deepEqual(
    userGroups.map((g) => g.id),
    ['common', 'danger'],
  );
  const userFlat = flattenMessageMenuItems(userGroups);
  assert.deepEqual(
    userFlat.map((item) => item.id),
    ['reply', 'copy', 'bookmark', 'recall'],
  );
  assert.deepEqual(
    userFlat.map((item) => item.testId),
    ['msg-reply', 'msg-copy', 'msg-bookmark', 'msg-recall'],
  );
  assert.deepEqual(
    userFlat.map((item) => item.label),
    ['引用', '复制', '收藏', '撤回'],
  );
  assert.equal(userFlat.find((i) => i.id === 'recall')?.tone, 'danger');

  const charGroups = buildMessageMenuGroups({
    messageId: 102,
    senderType: 'character',
    canBookmark: true,
    bookmarked: true,
    copied: true,
  });

  assert.deepEqual(
    charGroups.map((g) => g.id),
    ['common', 'character', 'danger'],
  );
  const charFlat = flattenMessageMenuItems(charGroups);
  assert.deepEqual(
    charFlat.map((item) => item.id),
    ['reply', 'copy', 'bookmark', 'regenerate', 'inspect_prompt', 'recall'],
  );
  assert.deepEqual(
    charFlat.map((item) => item.testId),
    ['msg-reply', 'msg-copy', 'msg-bookmark', 'msg-regenerate', 'msg-inspect-prompt', 'msg-recall'],
  );
  assert.deepEqual(
    charFlat.map((item) => item.label),
    ['引用', '已复制', '取消收藏', '重说', '提示词', '撤回'],
  );
  assert.equal(charFlat.find((i) => i.id === 'bookmark')?.ariaLabel, '取消收藏金句');
  assert.equal(charFlat.find((i) => i.id === 'bookmark')?.active, true);
  assert.equal(charFlat.find((i) => i.id === 'copy')?.active, true);

  // Without onToggleBookmark handler, bookmark item is omitted cleanly
  const noBookmarkItems = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 103,
      senderType: 'user',
      canBookmark: false,
    }),
  );
  assert.deepEqual(
    noBookmarkItems.map((i) => i.id),
    ['reply', 'copy', 'recall'],
  );
});

test('buildMessageMenuGroups enforces disabled states for sending, busyMsgId, and bookmarkBusy', () => {
  const whileSending = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 201,
      senderType: 'character',
      sending: true,
      busyMsgId: null,
      bookmarkBusy: false,
    }),
  );
  assert.deepEqual(
    whileSending.filter((i) => i.disabled).map((i) => i.id),
    ['regenerate', 'recall'],
  );
  assert.deepEqual(
    whileSending.filter((i) => !i.disabled).map((i) => i.id),
    ['reply', 'copy', 'bookmark', 'inspect_prompt'],
  );

  const whileBusyOtherMsg = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 202,
      senderType: 'character',
      sending: false,
      busyMsgId: 999,
      bookmarkBusy: false,
    }),
  );
  assert.deepEqual(
    whileBusyOtherMsg.filter((i) => i.disabled).map((i) => i.id),
    ['regenerate', 'recall'],
  );

  const whileBookmarkBusy = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 203,
      senderType: 'user',
      sending: false,
      busyMsgId: null,
      bookmarkBusy: true,
    }),
  );
  assert.deepEqual(
    whileBookmarkBusy.filter((i) => i.disabled).map((i) => i.id),
    ['bookmark'],
  );

  const allIdle = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 204,
      senderType: 'character',
      sending: false,
      busyMsgId: null,
      bookmarkBusy: false,
    }),
  );
  assert.deepEqual(
    allIdle.filter((i) => i.disabled).map((i) => i.id),
    [],
  );
});

test('computeContextMenuPosition clamps and flips cleanly across all viewport edges', () => {
  const viewport = { width: 1280, height: 800 };
  const menu = { width: 200, height: 260 };

  // Center click -> opens downward-right from cursor without flipping
  const center = computeContextMenuPosition({ x: 400, y: 300 }, menu, viewport);
  assert.deepEqual(center, {
    left: 400,
    top: 300,
    originX: 'left',
    originY: 'top',
    maxHeight: 800 - MENU_VIEWPORT_MARGIN_PX * 2,
  });

  // Near bottom-right corner -> flips left & upward and never exceeds viewport - margin
  const bottomRight = computeContextMenuPosition({ x: 1250, y: 780 }, menu, viewport);
  assert.equal(bottomRight.originX, 'right');
  assert.equal(bottomRight.originY, 'bottom');
  assert.equal(bottomRight.left, 1050);
  assert.equal(bottomRight.top, 520);
  assert.ok(bottomRight.left + menu.width <= viewport.width - MENU_VIEWPORT_MARGIN_PX);
  assert.ok(bottomRight.top + menu.height <= viewport.height - MENU_VIEWPORT_MARGIN_PX);

  // Extreme right/bottom outside viewport -> strictly clamped within margin
  const extremeCorner = computeContextMenuPosition({ x: 1400, y: 950 }, menu, viewport);
  assert.equal(extremeCorner.left, viewport.width - menu.width - MENU_VIEWPORT_MARGIN_PX);
  assert.equal(extremeCorner.top, viewport.height - menu.height - MENU_VIEWPORT_MARGIN_PX);

  // Near top-left or negative anchor -> clamps to safe margin
  const topLeft = computeContextMenuPosition({ x: -30, y: 2 }, menu, viewport);
  assert.equal(topLeft.left, MENU_VIEWPORT_MARGIN_PX);
  assert.equal(topLeft.top, MENU_VIEWPORT_MARGIN_PX);
  assert.equal(topLeft.originX, 'left');
  assert.equal(topLeft.originY, 'top');

  // Very short viewport -> menu maxHeight adapts and never goes negative
  const tinyViewport = computeContextMenuPosition(
    { x: 100, y: 180 },
    { width: 200, height: 320 },
    { width: 300, height: 220 },
    10,
  );
  assert.equal(tinyViewport.maxHeight, 200);
  assert.equal(tinyViewport.top, 10);
  assert.ok(tinyViewport.left >= 10);
  assert.ok(tinyViewport.left + 200 <= 290);

  // Non-finite anchor gracefully falls back to margin
  const invalidAnchor = computeContextMenuPosition(
    { x: Number.NaN, y: Number.POSITIVE_INFINITY },
    menu,
    viewport,
  );
  assert.equal(invalidAnchor.left, MENU_VIEWPORT_MARGIN_PX);
  assert.equal(invalidAnchor.top, MENU_VIEWPORT_MARGIN_PX);
});

test('long-press movement cancellation enforces > 10px Euclidean displacement threshold', () => {
  assert.equal(LONG_PRESS_DELAY_MS, 420);
  assert.equal(LONG_PRESS_MOVE_THRESHOLD_PX, 10);

  const origin = { x: 100, y: 200 };
  assert.equal(computePointerDistance(origin, { x: 100, y: 200 }), 0);
  assert.equal(shouldCancelLongPress(origin, { x: 100, y: 200 }), false);
  assert.equal(shouldCancelLongPress(origin, { x: 105, y: 205 }), false); // ~7.07px <= 10px

  // Exact boundary (6, 8) -> distance === 10px must NOT cancel
  assert.equal(computePointerDistance(origin, { x: 106, y: 208 }), 10);
  assert.equal(shouldCancelLongPress(origin, { x: 106, y: 208 }), false);
  assert.equal(shouldCancelLongPress(origin, { x: 110, y: 200 }), false);

  // Strictly > 10px cancels immediately (vertical scroll or diagonal swipe)
  assert.equal(shouldCancelLongPress(origin, { x: 100, y: 210.1 }), true);
  assert.equal(shouldCancelLongPress(origin, { x: 107, y: 208 }), true); // ~10.63px
  assert.equal(shouldCancelLongPress(origin, { x: 92, y: 193 }), true); // ~10.63px

  // Non-finite pointer coordinate cancels defensively
  assert.equal(shouldCancelLongPress(origin, { x: Number.NaN, y: 200 }), true);

  // Custom threshold
  assert.equal(shouldCancelLongPress(origin, { x: 100, y: 206 }, 5), true);
  assert.equal(shouldCancelLongPress(origin, { x: 100, y: 205 }, 5), false);
});

test('Shift+right-click passthrough, keyboard shortcuts, presentation mode, and target exclusion', () => {
  // Shift + right-click lets native browser context menu through
  assert.equal(shouldBypassCustomContextMenu({ shiftKey: true }), true);
  assert.equal(shouldBypassCustomContextMenu({ shiftKey: false }), false);
  assert.equal(shouldBypassCustomContextMenu({}), false);

  // Keyboard shortcuts
  assert.equal(isContextMenuKeyboardShortcut({ key: 'ContextMenu' }), true);
  assert.equal(isContextMenuKeyboardShortcut({ key: 'F10', shiftKey: true }), true);
  assert.equal(isContextMenuKeyboardShortcut({ key: 'F10', shiftKey: false }), false);
  assert.equal(isContextMenuKeyboardShortcut({ key: 'F10', shiftKey: true, ctrlKey: true }), false);
  assert.equal(isContextMenuKeyboardShortcut({ key: 'ContextMenu', altKey: true }), false);
  assert.equal(isContextMenuKeyboardShortcut({ key: 'Enter' }), false);

  // Presentation mode
  assert.equal(resolveMenuPresentation({ trigger: 'touch', viewportWidth: 1280 }), 'sheet');
  assert.equal(resolveMenuPresentation({ trigger: 'mouse', viewportWidth: 390 }), 'sheet');
  assert.equal(resolveMenuPresentation({ trigger: 'keyboard', viewportWidth: 639 }), 'sheet');
  assert.equal(resolveMenuPresentation({ trigger: 'mouse', viewportWidth: 640 }), 'popover');
  assert.equal(resolveMenuPresentation({ trigger: 'keyboard', viewportWidth: 1440 }), 'popover');

  // Excluded targets for long-press
  assert.equal(isLongPressExcludedTarget('input'), true);
  assert.equal(isLongPressExcludedTarget('INPUT'), true);
  assert.equal(isLongPressExcludedTarget('textarea'), true);
  assert.equal(isLongPressExcludedTarget('div', true), true);
  assert.equal(isLongPressExcludedTarget('div', false), false);
  assert.equal(isLongPressExcludedTarget('button', false), false);
  assert.equal(isLongPressExcludedTarget(null, false), false);
});

test('getNextEnabledMenuIndex skips disabled items and wraps cleanly', () => {
  const items = flattenMessageMenuItems(
    buildMessageMenuGroups({
      messageId: 301,
      senderType: 'character',
      sending: true, // disables index 3 (regenerate) and index 5 (recall)
    }),
  );
  // Enabled indices: 0 (reply), 1 (copy), 2 (bookmark), 4 (inspect_prompt)
  assert.equal(getNextEnabledMenuIndex(items, -1, 'first'), 0);
  assert.equal(getNextEnabledMenuIndex(items, -1, 'last'), 4);
  assert.equal(getNextEnabledMenuIndex(items, 2, 1), 4); // skips disabled 3
  assert.equal(getNextEnabledMenuIndex(items, 4, 1), 0); // skips disabled 5 and wraps to 0
  assert.equal(getNextEnabledMenuIndex(items, 0, -1), 4); // wraps backward skipping 5
  assert.equal(getNextEnabledMenuIndex(items, 4, -1), 2); // skips disabled 3

  // All disabled or empty -> -1
  assert.equal(getNextEnabledMenuIndex([{ disabled: true }, { disabled: true }], 0, 1), -1);
  assert.equal(getNextEnabledMenuIndex([], 0, 'first'), -1);
});

test('formatMenuPreviewExcerpt collapses whitespace and truncates without splitting emoji', () => {
  assert.equal(formatMenuPreviewExcerpt('   \n\t  ', '语音消息'), '语音消息');
  assert.equal(formatMenuPreviewExcerpt('今晚去\n海边  看星星吧'), '今晚去 海边 看星星吧');

  const withEmoji = '今天喝了☕🍵🌸✨🐱好开心呀一起去散步吧';
  const cut = formatMenuPreviewExcerpt(withEmoji, '默认', 8);
  assert.equal(cut, '今天喝了☕🍵🌸…');
  assert.equal(Array.from(cut).length, 8);
  assert.equal(hasLoneSurrogate(cut), false);
});
