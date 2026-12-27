/**
 * Pure interaction, layout, and menu-definition helpers for ChatMessageBubble
 * context menus (desktop right-click, mobile touch long-press, keyboard shortcuts).
 */

export type MessageMenuActionId =
  | 'reply'
  | 'copy'
  | 'bookmark'
  | 'regenerate'
  | 'inspect_prompt'
  | 'recall';

export type MessageMenuGroupId = 'common' | 'character' | 'danger';
export type MessageMenuTone = 'default' | 'danger';
export type MessageMenuTrigger = 'mouse' | 'touch' | 'keyboard';
export type MessageMenuPresentation = 'popover' | 'sheet';

export interface MessageMenuItemSpec {
  id: MessageMenuActionId;
  group: MessageMenuGroupId;
  label: string;
  testId: string;
  title: string;
  ariaLabel?: string;
  ariaPressed?: boolean;
  disabled: boolean;
  active?: boolean;
  tone: MessageMenuTone;
}

export interface MessageMenuGroupSpec {
  id: MessageMenuGroupId;
  label: string;
  items: MessageMenuItemSpec[];
}

export interface BuildMessageMenuInput {
  messageId: number;
  senderType: 'user' | 'character' | 'system_event' | string;
  isStreaming?: boolean;
  copied?: boolean;
  bookmarked?: boolean;
  bookmarkBusy?: boolean;
  canBookmark?: boolean;
  sending?: boolean;
  busyMsgId?: number | null;
  readOnlyArchived?: boolean;
}

export interface ContextMenuPoint {
  x: number;
  y: number;
}

export interface RectSize {
  width: number;
  height: number;
}

export interface ViewportSize {
  width: number;
  height: number;
}

export interface ContextMenuPosition {
  left: number;
  top: number;
  originX: 'left' | 'right';
  originY: 'top' | 'bottom';
  maxHeight: number;
}

export const LONG_PRESS_DELAY_MS = 420;
export const LONG_PRESS_MOVE_THRESHOLD_PX = 10;
export const POST_LONG_PRESS_CLICK_GUARD_MS = 500;
export const POST_LONG_PRESS_CONTEXTMENU_GUARD_MS = 800;
export const MENU_VIEWPORT_MARGIN_PX = 12;
export const MENU_ESTIMATED_WIDTH_PX = 204;
export const MENU_ESTIMATED_HEIGHT_PX = 264;
export const MOBILE_SHEET_BREAKPOINT_PX = 640;

const GROUP_LABELS: Record<MessageMenuGroupId, string> = {
  common: '常用操作',
  character: '角色操作',
  danger: '危险操作',
};

const EXCLUDED_LONG_PRESS_TAGS = new Set([
  'INPUT',
  'TEXTAREA',
  'SELECT',
  'OPTION',
  'AUDIO',
  'VIDEO',
]);

/**
 * Determine whether a timeline message is eligible to open the context menu.
 * Streaming messages, unsaved temporary messages (id <= 0), and system events do not open a menu.
 */
export function canOpenMessageMenu(
  input: Pick<BuildMessageMenuInput, 'messageId' | 'senderType' | 'isStreaming'>,
): boolean {
  if (input.senderType === 'system_event') return false;
  if (input.isStreaming) return false;
  if (!Number.isFinite(input.messageId) || input.messageId <= 0) return false;
  return true;
}

/**
 * Build grouped message context menu items with consistent ordering, disabled states,
 * accessibility metadata, and stable data-testid contracts.
 */
export function buildMessageMenuGroups(input: BuildMessageMenuInput): MessageMenuGroupSpec[] {
  if (!canOpenMessageMenu(input)) return [];

  const isUser = input.senderType === 'user';
  const copied = Boolean(input.copied);
  const bookmarked = Boolean(input.bookmarked);
  const bookmarkBusy = Boolean(input.bookmarkBusy);
  const canBookmark = input.canBookmark ?? true;
  const readOnlyArchived = Boolean(input.readOnlyArchived);
  const mutationBusy = Boolean(input.sending) || (input.busyMsgId !== undefined && input.busyMsgId !== null);

  const commonItems: MessageMenuItemSpec[] = [];

  if (!readOnlyArchived) {
    commonItems.push({
      id: 'reply',
      group: 'common',
      label: '引用',
      testId: 'msg-reply',
      title: '引用这条消息',
      disabled: false,
      tone: 'default',
    });
  }

  commonItems.push({
    id: 'copy',
    group: 'common',
    label: copied ? '已复制' : '复制',
    testId: 'msg-copy',
    title: '复制消息正文',
    disabled: false,
    active: copied,
    tone: 'default',
  });

  if (canBookmark) {
    commonItems.push({
      id: 'bookmark',
      group: 'common',
      label: bookmarked ? '取消收藏' : '收藏',
      testId: 'msg-bookmark',
      title: bookmarked ? '取消收藏这条金句' : '收藏为金句（写入回忆录）',
      ariaLabel: bookmarked ? '取消收藏金句' : '收藏金句',
      ariaPressed: bookmarked,
      disabled: bookmarkBusy,
      active: bookmarked,
      tone: 'default',
    });
  }

  const groups: MessageMenuGroupSpec[] = [
    {
      id: 'common',
      label: GROUP_LABELS.common,
      items: commonItems,
    },
  ];

  if (!isUser) {
    const characterItems: MessageMenuItemSpec[] = [];
    if (!readOnlyArchived) {
      characterItems.push({
        id: 'regenerate',
        group: 'character',
        label: '重说',
        testId: 'msg-regenerate',
        title: '重新生成这条回复',
        disabled: mutationBusy,
        tone: 'default',
      });
    }
    characterItems.push({
      id: 'inspect_prompt',
      group: 'character',
      label: '提示词',
      testId: 'msg-inspect-prompt',
      title: '查看本条回复的完整提示词与原始抓包',
      disabled: false,
      tone: 'default',
    });
    groups.push({
      id: 'character',
      label: GROUP_LABELS.character,
      items: characterItems,
    });
  }

  if (!readOnlyArchived) {
    groups.push({
      id: 'danger',
      label: GROUP_LABELS.danger,
      items: [
        {
          id: 'recall',
          group: 'danger',
          label: '撤回',
          testId: 'msg-recall',
          title: '撤回这条消息',
          disabled: mutationBusy,
          tone: 'danger',
        },
      ],
    });
  }

  return groups;
}

/**
 * Flatten grouped menu items in visual & keyboard traversal order.
 */
export function flattenMessageMenuItems(groups: readonly MessageMenuGroupSpec[]): MessageMenuItemSpec[] {
  const flat: MessageMenuItemSpec[] = [];
  for (const group of groups) {
    for (const item of group.items) {
      flat.push(item);
    }
  }
  return flat;
}

/**
 * Compute viewport-clamped popover coordinates, flipping left/up when approaching
 * the right or bottom edge so the menu never overflows outside the visible viewport.
 */
export function computeContextMenuPosition(
  anchor: ContextMenuPoint,
  menuSize: RectSize,
  viewport: ViewportSize,
  marginPx = MENU_VIEWPORT_MARGIN_PX,
): ContextMenuPosition {
  const safeViewportW = Number.isFinite(viewport.width) && viewport.width > 0 ? viewport.width : 0;
  const safeViewportH = Number.isFinite(viewport.height) && viewport.height > 0 ? viewport.height : 0;
  const rawMargin = Number.isFinite(marginPx) && marginPx >= 0 ? marginPx : MENU_VIEWPORT_MARGIN_PX;
  const marginX = Math.min(rawMargin, safeViewportW / 2);
  const marginY = Math.min(rawMargin, safeViewportH / 2);

  const availableW = Math.max(0, safeViewportW - marginX * 2);
  const availableH = Math.max(0, safeViewportH - marginY * 2);

  const rawMenuW = Number.isFinite(menuSize.width) && menuSize.width > 0 ? menuSize.width : MENU_ESTIMATED_WIDTH_PX;
  const rawMenuH = Number.isFinite(menuSize.height) && menuSize.height > 0 ? menuSize.height : MENU_ESTIMATED_HEIGHT_PX;
  const effectiveW = Math.min(rawMenuW, availableW);
  const effectiveH = Math.min(rawMenuH, availableH);

  const anchorX = Number.isFinite(anchor.x) ? anchor.x : marginX;
  const anchorY = Number.isFinite(anchor.y) ? anchor.y : marginY;

  const maxLeft = Math.max(marginX, safeViewportW - effectiveW - marginX);
  const maxTop = Math.max(marginY, safeViewportH - effectiveH - marginY);

  let left = anchorX;
  let originX: 'left' | 'right' = 'left';
  if (anchorX + effectiveW + marginX > safeViewportW) {
    left = anchorX - effectiveW;
    originX = 'right';
  }
  left = Math.min(maxLeft, Math.max(marginX, left));

  let top = anchorY;
  let originY: 'top' | 'bottom' = 'top';
  if (anchorY + effectiveH + marginY > safeViewportH) {
    top = anchorY - effectiveH;
    originY = 'bottom';
  }
  top = Math.min(maxTop, Math.max(marginY, top));

  return {
    left: Math.round(left),
    top: Math.round(top),
    originX,
    originY,
    maxHeight: Math.round(availableH),
  };
}

/**
 * Euclidean pointer movement distance in CSS pixels.
 * Non-finite coordinates return Infinity so callers safely cancel gestures.
 */
export function computePointerDistance(start: ContextMenuPoint, current: ContextMenuPoint): number {
  if (
    !Number.isFinite(start.x) ||
    !Number.isFinite(start.y) ||
    !Number.isFinite(current.x) ||
    !Number.isFinite(current.y)
  ) {
    return Number.POSITIVE_INFINITY;
  }
  return Math.hypot(current.x - start.x, current.y - start.y);
}

/**
 * Cancel a pending long-press timer when finger displacement strictly exceeds thresholdPx (default 10px).
 */
export function shouldCancelLongPress(
  start: ContextMenuPoint,
  current: ContextMenuPoint,
  thresholdPx = LONG_PRESS_MOVE_THRESHOLD_PX,
): boolean {
  const safeThreshold = Number.isFinite(thresholdPx) && thresholdPx >= 0 ? thresholdPx : LONG_PRESS_MOVE_THRESHOLD_PX;
  return computePointerDistance(start, current) > safeThreshold;
}

/**
 * Shift + right-click intentionally bypasses the custom menu so desktop users
 * can always reach the browser's native context menu.
 */
export function shouldBypassCustomContextMenu(eventLike: { shiftKey?: boolean }): boolean {
  return Boolean(eventLike.shiftKey);
}

/**
 * Standard accessibility shortcuts that invoke a context menu on a focused message bubble.
 */
export function isContextMenuKeyboardShortcut(eventLike: {
  key?: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  altKey?: boolean;
  metaKey?: boolean;
}): boolean {
  if (eventLike.ctrlKey || eventLike.altKey || eventLike.metaKey) return false;
  if (eventLike.key === 'ContextMenu') return true;
  if (eventLike.key === 'F10' && Boolean(eventLike.shiftKey)) return true;
  return false;
}

/**
 * Adaptive menu surface selection:
 * - Touch long-press or narrow mobile viewports render an ergonomic bottom action sheet (>= 44px rows).
 * - Desktop right-click and keyboard shortcuts render a viewport-clamped floating popover.
 */
export function resolveMenuPresentation(options: {
  trigger: MessageMenuTrigger;
  viewportWidth: number;
  mobileBreakpointPx?: number;
}): MessageMenuPresentation {
  if (options.trigger === 'touch') return 'sheet';
  const breakpoint = options.mobileBreakpointPx ?? MOBILE_SHEET_BREAKPOINT_PX;
  if (!Number.isFinite(options.viewportWidth) || options.viewportWidth < breakpoint) {
    return 'sheet';
  }
  return 'popover';
}

/**
 * Exclude native form/media controls (e.g. audio progress range sliders) from long-press capture.
 */
export function isLongPressExcludedTarget(
  tagName: string | null | undefined,
  hasExcludedAncestor = false,
): boolean {
  if (hasExcludedAncestor) return true;
  if (!tagName) return false;
  return EXCLUDED_LONG_PRESS_TAGS.has(tagName.toUpperCase());
}

/**
 * Compute next focusable (enabled) item index for keyboard navigation inside the menu.
 * Returns -1 when no item is enabled.
 */
export function getNextEnabledMenuIndex(
  items: ReadonlyArray<{ disabled?: boolean }>,
  currentIndex: number,
  direction: 1 | -1 | 'first' | 'last',
): number {
  const len = items.length;
  if (len === 0) return -1;

  if (direction === 'first') {
    for (let i = 0; i < len; i += 1) {
      if (!items[i]?.disabled) return i;
    }
    return -1;
  }

  if (direction === 'last') {
    for (let i = len - 1; i >= 0; i -= 1) {
      if (!items[i]?.disabled) return i;
    }
    return -1;
  }

  const start =
    currentIndex >= 0 && currentIndex < len
      ? currentIndex
      : direction === 1
        ? -1
        : 0;

  for (let step = 1; step <= len; step += 1) {
    const idx = (start + direction * step + len * 2) % len;
    if (!items[idx]?.disabled) return idx;
  }
  return -1;
}

/**
 * Format a compact single-line message preview for the mobile action sheet header,
 * truncating safely by Unicode code points without splitting emoji surrogate pairs.
 */
export function formatMenuPreviewExcerpt(
  content: string | null | undefined,
  fallbackLabel = '消息操作',
  maxChars = 44,
): string {
  const collapsed = (content ?? '').replace(/\s+/g, ' ').trim();
  if (!collapsed) return fallbackLabel;
  if (!Number.isFinite(maxChars) || maxChars <= 0) return '';
  const codePoints = Array.from(collapsed);
  if (codePoints.length <= maxChars) return collapsed;
  if (maxChars === 1) return '…';
  return `${codePoints.slice(0, maxChars - 1).join('').trimEnd()}…`;
}
