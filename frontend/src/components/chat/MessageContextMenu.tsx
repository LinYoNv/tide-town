import {
  Fragment,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
} from 'react';
import { createPortal } from 'react-dom';
import {
  Check,
  Copy,
  CornerUpLeft,
  Eye,
  RotateCcw,
  Star,
  Undo2,
} from 'lucide-react';
import {
  MENU_ESTIMATED_HEIGHT_PX,
  MENU_ESTIMATED_WIDTH_PX,
  computeContextMenuPosition,
  flattenMessageMenuItems,
  formatMenuPreviewExcerpt,
  getNextEnabledMenuIndex,
  resolveMenuPresentation,
  type ContextMenuPoint,
  type ContextMenuPosition,
  type MessageMenuActionId,
  type MessageMenuGroupSpec,
  type MessageMenuItemSpec,
  type MessageMenuTrigger,
} from '../../lib/chatMessageMenu';

const GLOBAL_MENU_OPEN_EVENT = 'rp-town:msg-context-menu-open';
const FOCUS_RING_INSET =
  'focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#C86D4E]';

export type MessageContextMenuCloseReason =
  | 'action'
  | 'escape'
  | 'dismiss'
  | 'scroll'
  | 'resize'
  | 'superseded';

export interface MessageContextMenuProps {
  open: boolean;
  messageId: number;
  senderName: string;
  previewText?: string | null;
  anchor: ContextMenuPoint;
  trigger: MessageMenuTrigger;
  groups: readonly MessageMenuGroupSpec[];
  onSelect: (action: MessageMenuActionId) => void;
  onClose: (reason: MessageContextMenuCloseReason) => void;
}

function getViewportSize(): { width: number; height: number } {
  if (typeof window === 'undefined') {
    return { width: 1024, height: 768 };
  }
  return {
    width: window.innerWidth || document.documentElement?.clientWidth || 1024,
    height: window.innerHeight || document.documentElement?.clientHeight || 768,
  };
}

function renderItemIcon(item: MessageMenuItemSpec, sizeCls: string) {
  switch (item.id) {
    case 'reply':
      return <CornerUpLeft className={`${sizeCls} shrink-0`} aria-hidden="true" />;
    case 'copy':
      return item.active ? (
        <Check className={`${sizeCls} shrink-0 text-[#4C725B]`} aria-hidden="true" />
      ) : (
        <Copy className={`${sizeCls} shrink-0`} aria-hidden="true" />
      );
    case 'bookmark':
      return (
        <Star
          className={`${sizeCls} shrink-0 ${
            item.active ? 'fill-[#C86D4E] text-[#C86D4E]' : ''
          }`}
          aria-hidden="true"
        />
      );
    case 'regenerate':
      return <RotateCcw className={`${sizeCls} shrink-0`} aria-hidden="true" />;
    case 'inspect_prompt':
      return <Eye className={`${sizeCls} shrink-0`} aria-hidden="true" />;
    case 'recall':
      return <Undo2 className={`${sizeCls} shrink-0`} aria-hidden="true" />;
  }
}

export function MessageContextMenu({
  open,
  messageId,
  senderName,
  previewText,
  anchor,
  trigger,
  groups,
  onSelect,
  onClose,
}: MessageContextMenuProps) {
  const menuInstanceId = useId();
  const menuRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  // Guard against lingering touch-up ghost clicks/dismisses right after a 420ms long-press opens the sheet.
  const sawFreshMenuPointerDownRef = useRef(trigger !== 'touch');
  const backdropPointerDownRef = useRef(false);

  const flatItems = useMemo(() => flattenMessageMenuItems(groups), [groups]);
  const flatItemsRef = useRef(flatItems);
  flatItemsRef.current = flatItems;

  const itemIndexById = useMemo(() => {
    const map = new Map<MessageMenuActionId, number>();
    flatItems.forEach((item, idx) => map.set(item.id, idx));
    return map;
  }, [flatItems]);

  const [viewport, setViewport] = useState(getViewportSize);
  const presentation = useMemo(
    () =>
      resolveMenuPresentation({
        trigger,
        viewportWidth: viewport.width,
      }),
    [trigger, viewport.width],
  );

  const [position, setPosition] = useState<ContextMenuPosition>(() =>
    computeContextMenuPosition(
      anchor,
      { width: MENU_ESTIMATED_WIDTH_PX, height: MENU_ESTIMATED_HEIGHT_PX },
      getViewportSize(),
    ),
  );

  const [activeIndex, setActiveIndex] = useState<number>(() =>
    getNextEnabledMenuIndex(flatItems, -1, 'first'),
  );

  // Reset per-open gesture guards, focus first enabled item, & notify sibling open menus to close.
  useEffect(() => {
    if (!open) return;
    sawFreshMenuPointerDownRef.current = trigger !== 'touch';
    backdropPointerDownRef.current = false;
    setViewport(getViewportSize());

    window.dispatchEvent(
      new CustomEvent(GLOBAL_MENU_OPEN_EVENT, { detail: { menuId: menuInstanceId } }),
    );

    const firstEnabled = getNextEnabledMenuIndex(flatItemsRef.current, -1, 'first');
    if (trigger === 'keyboard' && firstEnabled >= 0) {
      setActiveIndex(firstEnabled);
      itemRefs.current[firstEnabled]?.focus({ preventScroll: true });
    } else if (trigger === 'mouse') {
      setActiveIndex(firstEnabled);
      menuRef.current?.focus({ preventScroll: true });
    } else {
      setActiveIndex(firstEnabled);
    }
  }, [open, messageId, trigger, menuInstanceId, anchor.x, anchor.y]);

  // Keep activeIndex valid if items dynamically disable or change length while open.
  useEffect(() => {
    if (!open) return;
    const current = flatItems[activeIndex];
    if (!current || current.disabled) {
      const next = getNextEnabledMenuIndex(flatItems, -1, 'first');
      setActiveIndex(next);
    }
  }, [open, flatItems, activeIndex]);

  // Close when another message opens its context menu.
  useEffect(() => {
    if (!open) return;
    const handleOtherOpen = (evt: Event) => {
      const custom = evt as CustomEvent<{ menuId?: string }>;
      if (custom.detail?.menuId && custom.detail.menuId !== menuInstanceId) {
        onCloseRef.current('superseded');
      }
    };
    window.addEventListener(GLOBAL_MENU_OPEN_EVENT, handleOtherOpen);
    return () => {
      window.removeEventListener(GLOBAL_MENU_OPEN_EVENT, handleOtherOpen);
    };
  }, [open, menuInstanceId]);

  // Measure actual rendered popover size and clamp strictly inside the viewport.
  useLayoutEffect(() => {
    if (!open || presentation !== 'popover') return;
    const menuEl = menuRef.current;
    const vp = getViewportSize();
    const rect = menuEl?.getBoundingClientRect();
    const measured = {
      width: rect && rect.width > 0 ? rect.width : MENU_ESTIMATED_WIDTH_PX,
      height: rect && rect.height > 0 ? rect.height : MENU_ESTIMATED_HEIGHT_PX,
    };
    setPosition(computeContextMenuPosition(anchor, measured, vp));
  }, [open, presentation, anchor.x, anchor.y, flatItems.length]);

  // Global dismissal listeners: Escape, outside click (popover), external scroll, and viewport resize.
  useEffect(() => {
    if (!open) return;

    const handleKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === 'Escape') {
        evt.preventDefault();
        evt.stopPropagation();
        onCloseRef.current('escape');
      }
    };

    const handleOutsidePointerDown = (evt: PointerEvent) => {
      if (presentation !== 'popover') return;
      const target = evt.target as Node | null;
      if (target && menuRef.current?.contains(target)) return;
      onCloseRef.current('dismiss');
    };

    const handleScroll = (evt: Event) => {
      const target = evt.target as Node | null;
      if (target && menuRef.current?.contains(target)) return;
      onCloseRef.current('scroll');
    };

    const handleResize = () => {
      if (presentation === 'popover') {
        onCloseRef.current('resize');
      } else {
        setViewport(getViewportSize());
      }
    };

    document.addEventListener('keydown', handleKeyDown, true);
    document.addEventListener('pointerdown', handleOutsidePointerDown, true);
    window.addEventListener('scroll', handleScroll, true);
    window.addEventListener('resize', handleResize);

    return () => {
      document.removeEventListener('keydown', handleKeyDown, true);
      document.removeEventListener('pointerdown', handleOutsidePointerDown, true);
      window.removeEventListener('scroll', handleScroll, true);
      window.removeEventListener('resize', handleResize);
    };
  }, [open, presentation]);

  const focusItemAt = useCallback((idx: number) => {
    if (idx < 0) return;
    setActiveIndex(idx);
    itemRefs.current[idx]?.focus({ preventScroll: true });
  }, []);

  const handleMenuKeyDown = useCallback(
    (evt: ReactKeyboardEvent<HTMLDivElement>) => {
      if (evt.key === 'ArrowDown') {
        evt.preventDefault();
        focusItemAt(getNextEnabledMenuIndex(flatItems, activeIndex, 1));
      } else if (evt.key === 'ArrowUp') {
        evt.preventDefault();
        focusItemAt(getNextEnabledMenuIndex(flatItems, activeIndex, -1));
      } else if (evt.key === 'Home') {
        evt.preventDefault();
        focusItemAt(getNextEnabledMenuIndex(flatItems, activeIndex, 'first'));
      } else if (evt.key === 'End') {
        evt.preventDefault();
        focusItemAt(getNextEnabledMenuIndex(flatItems, activeIndex, 'last'));
      } else if (evt.key === 'Tab') {
        onCloseRef.current('dismiss');
      }
    },
    [activeIndex, flatItems, focusItemAt],
  );

  const handleItemClick = useCallback(
    (item: MessageMenuItemSpec, evt: ReactMouseEvent<HTMLButtonElement>) => {
      if (item.disabled) return;
      // Guard against a touch-lift ghost click when the sheet opened directly under the user's finger.
      if (trigger === 'touch' && !sawFreshMenuPointerDownRef.current && evt.detail > 0) {
        evt.preventDefault();
        evt.stopPropagation();
        return;
      }
      onCloseRef.current('action');
      onSelect(item.id);
    },
    [onSelect, trigger],
  );

  if (!open || flatItems.length === 0 || typeof document === 'undefined') {
    return null;
  }

  itemRefs.current.length = flatItems.length;
  const isSheet = presentation === 'sheet';
  const sheetPreview = formatMenuPreviewExcerpt(previewText, '选择一条消息操作');

  const renderGroups = () =>
    groups.map((group, groupIdx) => {
      const isDangerGroup = group.id === 'danger';
      return (
        <Fragment key={group.id}>
          {groupIdx > 0 && (
            <div
              role="separator"
              className={
                isSheet
                  ? isDangerGroup
                    ? 'my-2.5 h-px bg-[#EADFD2]'
                    : 'my-1.5 h-px bg-[#EFE8DC]'
                  : 'my-1 h-px bg-[#EFE8DC]'
              }
            />
          )}
          <div
            role="group"
            aria-label={group.label}
            data-menu-group={group.id}
            className={
              isSheet && isDangerGroup
                ? 'space-y-0.5 rounded-2xl bg-[#FDF6F5] border border-[#F3D8D4]/85 p-1'
                : 'space-y-0.5'
            }
          >
            {group.items.map((item) => {
              const flatIdx = itemIndexById.get(item.id) ?? -1;
              const isDanger = item.tone === 'danger';
              const isActiveHighlight = Boolean(item.active) && !isDanger;

              const toneCls = isDanger
                ? 'text-[#B53D37] hover:bg-[#FDF0EF] hover:text-[#9E2F2A] active:bg-[#FAE3E1]'
                : isActiveHighlight
                  ? 'text-[#B35B3D] bg-[#FCEEE8]/55 hover:bg-[#FCEEE8] active:bg-[#F7E0D5]'
                  : 'text-[#3A312B] hover:bg-[#F5EFE6] hover:text-[#2C2520] active:bg-[#ECE3D6]';

              const sizeCls = isSheet
                ? 'min-h-[46px] px-3.5 py-2.5 text-[14px] gap-3 rounded-xl'
                : 'min-h-[36px] px-2.5 py-1.5 text-[13px] gap-2.5 rounded-xl';

              const iconSizeCls = isSheet ? 'w-4 h-4' : 'w-3.5 h-3.5';

              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    if (flatIdx >= 0) itemRefs.current[flatIdx] = el;
                  }}
                  type="button"
                  role="menuitem"
                  tabIndex={flatIdx === activeIndex ? 0 : -1}
                  data-testid={item.testId}
                  data-menu-action={item.id}
                  data-active={item.active ? 'true' : 'false'}
                  disabled={item.disabled}
                  aria-disabled={item.disabled || undefined}
                  aria-label={item.ariaLabel}
                  title={item.title}
                  onFocus={() => {
                    if (flatIdx >= 0) setActiveIndex(flatIdx);
                  }}
                  onMouseEnter={() => {
                    if (!item.disabled && flatIdx >= 0) setActiveIndex(flatIdx);
                  }}
                  onClick={(evt) => handleItemClick(item, evt)}
                  className={`w-full flex items-center justify-between font-medium text-left transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${sizeCls} ${toneCls} ${FOCUS_RING_INSET}`}
                >
                  <span className="inline-flex items-center gap-2.5 min-w-0">
                    {renderItemIcon(item, iconSizeCls)}
                    <span className="truncate">{item.label}</span>
                  </span>
                  {item.id === 'bookmark' && item.active && (
                    <span className="text-[10px] font-medium text-[#C86D4E] shrink-0">已收藏</span>
                  )}
                </button>
              );
            })}
          </div>
        </Fragment>
      );
    });

  const content = isSheet ? (
    <div
      data-testid="msg-context-menu-backdrop"
      onContextMenu={(evt) => evt.preventDefault()}
      onPointerDown={(evt) => {
        if (evt.target === evt.currentTarget) {
          backdropPointerDownRef.current = true;
        }
      }}
      onClick={(evt) => {
        if (evt.target === evt.currentTarget && backdropPointerDownRef.current) {
          backdropPointerDownRef.current = false;
          onCloseRef.current('dismiss');
        }
      }}
      className="fixed inset-0 z-[60] bg-[#2C2520]/32 backdrop-blur-[1.5px] flex items-end justify-center touch-none"
    >
      <div
        ref={menuRef}
        role="menu"
        tabIndex={-1}
        aria-orientation="vertical"
        aria-label={`${senderName}的消息操作菜单`}
        data-testid="msg-context-menu"
        data-message-id={messageId}
        data-presentation="sheet"
        onKeyDown={handleMenuKeyDown}
        onPointerDown={() => {
          sawFreshMenuPointerDownRef.current = true;
        }}
        onContextMenu={(evt) => evt.preventDefault()}
        className="w-full max-w-lg rounded-t-3xl border-t border-x border-[#E8E0D5] bg-[#FFFDFA] px-3 pt-2.5 pb-[calc(0.875rem+var(--sab))] shadow-[0_-16px_44px_rgba(44,37,32,0.18)] max-h-[82dvh] overflow-y-auto touch-auto select-none"
      >
        <div className="w-9 h-1 rounded-full bg-[#DDD2C4] mx-auto mb-2.5" aria-hidden="true" />
        <div className="px-3 pb-2 mb-1.5 border-b border-[#EFE8DC]">
          <div className="text-[11px] font-semibold text-[#6E6259] truncate">{senderName}</div>
          <div className="text-xs text-[#8E8176] truncate mt-0.5">{sheetPreview}</div>
        </div>
        {renderGroups()}
        <div
          data-testid="msg-context-menu-cancel-section"
          className="mt-4 pt-3 border-t-2 border-[#EFE8DC]"
        >
          <button
            type="button"
            data-testid="msg-context-menu-cancel"
            onClick={(evt) => {
              if (trigger === 'touch' && !sawFreshMenuPointerDownRef.current && evt.detail > 0) {
                return;
              }
              onCloseRef.current('dismiss');
            }}
            className={`w-full min-h-[48px] rounded-2xl bg-[#F4EFE6] hover:bg-[#ECE3D5] active:bg-[#E5DAC8] border border-[#E6DACB] text-sm font-medium text-[#534840] transition-colors cursor-pointer ${FOCUS_RING_INSET}`}
          >
            取消
          </button>
        </div>
      </div>
    </div>
  ) : (
    <div
      ref={menuRef}
      role="menu"
      tabIndex={-1}
      aria-orientation="vertical"
      aria-label={`${senderName}的消息操作菜单`}
      data-testid="msg-context-menu"
      data-message-id={messageId}
      data-presentation="popover"
      onKeyDown={handleMenuKeyDown}
      onPointerDown={() => {
        sawFreshMenuPointerDownRef.current = true;
      }}
      onContextMenu={(evt) => evt.preventDefault()}
      style={{
        left: `${position.left}px`,
        top: `${position.top}px`,
        maxHeight: position.maxHeight > 0 ? `${position.maxHeight}px` : undefined,
        transformOrigin: `${position.originX} ${position.originY}`,
      }}
      className="fixed z-[60] min-w-[188px] max-w-[236px] overflow-y-auto rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA]/98 backdrop-blur-md p-1.5 shadow-[0_14px_38px_rgba(44,37,32,0.14),0_2px_8px_rgba(44,37,32,0.06)] select-none tide-thin-scrollbar"
    >
      {renderGroups()}
    </div>
  );

  return createPortal(content, document.body);
}
