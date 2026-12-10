import { useEffect, useMemo, useState } from 'react';
import type {
  ThoughtBubbleItem,
  ThoughtBubblePlacement,
} from '../lib/thoughtBubble';
import type { TimeOfDay } from '../lib/types';

const DEFAULT_PLACEMENT: ThoughtBubblePlacement = {
  vertical: 'top',
  horizontal: 'center',
};

const DEFAULT_ROTATE_INTERVAL_MS = 4500;
const MAX_VISIBLE_DOTS = 4;

/**
 * Lightweight, SSR-safe media query hook with legacy Safari addListener fallback.
 */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState<boolean>(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false;
    }
    return window.matchMedia(query).matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mql = window.matchMedia(query);
    const onChange = (event: MediaQueryListEvent) => setMatches(event.matches);
    setMatches(mql.matches);
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', onChange);
      return () => mql.removeEventListener('change', onChange);
    }
    mql.addListener(onChange);
    return () => mql.removeListener(onChange);
  }, [query]);

  return matches;
}

export interface ThoughtBubbleRotationState {
  activeItem: ThoughtBubbleItem | null;
  activeIndex: number;
  total: number;
}

/**
 * Zero-idle-overhead multi-character thought bubble carousel hook.
 * Only subscribes to visibilitychange and starts a 4.5s interval when:
 *   - there are >= 2 candidate bubbles
 *   - rotation is not paused
 *   - prefers-reduced-motion is not set to reduce
 *   - the document is visible
 * Under prefers-reduced-motion: reduce, always stays pinned to index 0 (highest priority).
 */
export function useThoughtBubbleRotation(
  items: readonly ThoughtBubbleItem[],
  options: { intervalMs?: number; paused?: boolean } = {},
): ThoughtBubbleRotationState {
  const intervalMs = options.intervalMs ?? DEFAULT_ROTATE_INTERVAL_MS;
  const paused = options.paused ?? false;
  const total = items.length;
  const shouldConsiderRotation = total > 1 && !paused;

  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false;
    }
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });
  const [pageVisible, setPageVisible] = useState<boolean>(() => {
    if (typeof document === 'undefined') return true;
    return document.visibilityState !== 'hidden';
  });
  const [index, setIndex] = useState(0);

  const itemsSignature = useMemo(
    () => items.map((it) => `${it.charId}:${it.kind}`).join('|'),
    [items],
  );

  // Keep index valid when candidate roster changes; reset to top priority when reduced motion is active
  useEffect(() => {
    setIndex((prev) => {
      if (reducedMotion || total <= 1) return 0;
      return prev >= total ? 0 : prev;
    });
  }, [itemsSignature, total, reducedMotion]);

  // Only attach matchMedia & visibilitychange listeners when rotation is actually applicable
  useEffect(() => {
    if (!shouldConsiderRotation || typeof window === 'undefined') return;

    let cleanupMql: (() => void) | undefined;
    if (typeof window.matchMedia === 'function') {
      const mql = window.matchMedia('(prefers-reduced-motion: reduce)');
      const onMotionChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
      setReducedMotion(mql.matches);
      if (typeof mql.addEventListener === 'function') {
        mql.addEventListener('change', onMotionChange);
        cleanupMql = () => mql.removeEventListener('change', onMotionChange);
      } else {
        mql.addListener(onMotionChange);
        cleanupMql = () => mql.removeListener(onMotionChange);
      }
    }

    let cleanupVisibility: (() => void) | undefined;
    if (typeof document !== 'undefined') {
      const onVisibilityChange = () => {
        setPageVisible(document.visibilityState !== 'hidden');
      };
      onVisibilityChange();
      document.addEventListener('visibilitychange', onVisibilityChange);
      cleanupVisibility = () => {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      };
    }

    return () => {
      cleanupMql?.();
      cleanupVisibility?.();
    };
  }, [shouldConsiderRotation]);

  useEffect(() => {
    if (!shouldConsiderRotation || reducedMotion || !pageVisible || typeof window === 'undefined') {
      return;
    }
    const id = window.setInterval(() => {
      setIndex((prev) => (prev + 1) % total);
    }, Math.max(1500, intervalMs));
    return () => window.clearInterval(id);
  }, [shouldConsiderRotation, reducedMotion, pageVisible, total, intervalMs]);

  if (total === 0) {
    return { activeItem: null, activeIndex: 0, total: 0 };
  }
  const safeIndex = reducedMotion || index >= total ? 0 : index;
  return {
    activeItem: items[safeIndex] ?? items[0] ?? null,
    activeIndex: safeIndex,
    total,
  };
}

export interface CharacterThoughtBubbleProps {
  /** Single thought bubble item (convenience prop when there is only 1 character) */
  item?: ThoughtBubbleItem | null;
  /** Ordered candidate list for multi-character smooth rotation */
  items?: readonly ThoughtBubbleItem[];
  /** Floating overlay anchored to host edge, or inline strip inside mobile cards */
  variant?: 'floating' | 'inline';
  /** Edge-aware placement for floating bubbles */
  placement?: ThoughtBubblePlacement;
  /** Time-of-day palette hint (also inherits ancestor [data-tod]) */
  tod?: TimeOfDay;
  /** Pause multi-character rotation timer (e.g. when hidden on mobile unselected pin) */
  paused?: boolean;
  /** Rotation interval in milliseconds (default: 4500) */
  rotateIntervalMs?: number;
  /** Additional CSS class names for scope-specific styling */
  className?: string;
  /** Stable test identifier (e.g. l1-thought-bubble-{placeId} / l2-thought-bubble-{roomId}) */
  'data-testid'?: string;
}

export function CharacterThoughtBubble({
  item,
  items,
  variant = 'floating',
  placement = DEFAULT_PLACEMENT,
  tod,
  paused = false,
  rotateIntervalMs = DEFAULT_ROTATE_INTERVAL_MS,
  className,
  'data-testid': testId,
}: CharacterThoughtBubbleProps) {
  const resolvedItems = useMemo<readonly ThoughtBubbleItem[]>(() => {
    if (items && items.length > 0) return items;
    return item ? [item] : [];
  }, [items, item]);

  const { activeItem, activeIndex, total } = useThoughtBubbleRotation(resolvedItems, {
    intervalMs: rotateIntervalMs,
    paused,
  });

  if (!activeItem) return null;

  const dotCount = total > 1 ? Math.min(total, MAX_VISIBLE_DOTS) : 0;
  const activeDot = dotCount > 0 ? activeIndex % dotCount : 0;
  const isFloating = variant === 'floating';

  const classes = [
    'thought-bubble',
    `thought-bubble--${variant}`,
    `thought-bubble--${activeItem.kind}`,
    isFloating ? `thought-bubble--v-${placement.vertical}` : null,
    isFloating ? `thought-bubble--h-${placement.horizontal}` : null,
    className || null,
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <span
      data-testid={testId}
      data-bubble-kind={activeItem.kind}
      data-variant={variant}
      data-vertical={isFloating ? placement.vertical : undefined}
      data-horizontal={isFloating ? placement.horizontal : undefined}
      data-tod={tod}
      aria-hidden="true"
      className={classes}
    >
      <span className="thought-bubble-dot" />
      <span
        key={`${activeItem.charId}:${activeItem.kind}:${activeIndex}`}
        className="thought-bubble-text"
      >
        {activeItem.text}
      </span>
      {dotCount > 1 && (
        <span className="thought-bubble-dots">
          {Array.from({ length: dotCount }, (_, dotIdx) => (
            <span
              key={dotIdx}
              className={`thought-bubble-pip${dotIdx === activeDot ? ' is-active' : ''}`}
            />
          ))}
        </span>
      )}
    </span>
  );
}

export default CharacterThoughtBubble;
