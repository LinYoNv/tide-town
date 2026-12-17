import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type TouchEvent as ReactTouchEvent,
} from 'react';
import { ChevronLeft, ChevronRight, Download, ImageOff, X, ZoomIn, ZoomOut } from 'lucide-react';

export interface ImageLightboxItem {
  src: string;
  alt?: string;
  caption?: string;
  metaNode?: ReactNode;
}

export interface ImageLightboxProps {
  src: string | null;
  alt?: string;
  caption?: string;
  metaNode?: ReactNode;
  items?: ImageLightboxItem[];
  initialIndex?: number;
  onIndexChange?: (nextIndex: number) => void;
  onClose: () => void;
}

const LIGHTBOX_BTN_CLS =
  'w-9 h-9 rounded-full bg-[#1F1A16]/80 hover:bg-[#1F1A16] active:bg-[#2C2520] disabled:opacity-35 disabled:cursor-not-allowed border border-white/20 text-white flex items-center justify-center transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white';

const LIGHTBOX_NAV_BTN_CLS =
  'w-9 h-9 sm:w-10 sm:h-10 rounded-full bg-[#1F1A16]/78 hover:bg-[#1F1A16] active:bg-[#2C2520] disabled:opacity-30 disabled:cursor-not-allowed border border-white/20 text-white flex items-center justify-center backdrop-blur-xs shadow-lg transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white';

function clampIndex(index: number, length: number): number {
  if (length <= 0) return 0;
  return Math.max(0, Math.min(length - 1, Math.trunc(index)));
}

function resolveStartIndex(
  items: ImageLightboxItem[] | undefined,
  src: string | null,
  initialIndex: number | undefined,
): number {
  if (!items || items.length === 0) return 0;
  if (typeof initialIndex === 'number' && Number.isFinite(initialIndex)) {
    return clampIndex(initialIndex, items.length);
  }
  if (src) {
    const matched = items.findIndex((item) => item.src === src);
    if (matched >= 0) return matched;
  }
  return 0;
}

/**
 * Reusable full-screen image preview lightbox built on native modal <dialog>.
 * - Native showModal() + closedby="any" + Safari pointer-outside fallback
 * - Native Escape / back-gesture dismissal and automatic focus restoration
 * - Optional multi-image queue with prev/next buttons, ArrowLeft/ArrowRight, touch swipe & counter
 * - Scroll containment via CSS overscroll-behavior (never mutates body.style.overflow)
 * - Respects mobile safe-area CSS vars (--sat / --sab / --sal / --sar)
 */
export function ImageLightbox({
  src,
  alt = '大图预览',
  caption,
  metaNode,
  items,
  initialIndex,
  onIndexChange,
  onClose,
}: ImageLightboxProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const closingProgrammaticallyRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const onIndexChangeRef = useRef(onIndexChange);
  onIndexChangeRef.current = onIndexChange;

  const isOpen = Boolean(src);
  const isMulti = Boolean(items && items.length > 1);
  const totalCount = isMulti && items ? items.length : 0;

  const [currentIndex, setCurrentIndex] = useState<number>(() =>
    resolveStartIndex(items, src, initialIndex),
  );
  const prevOpenRef = useRef(isOpen);
  const prevInitialIndexRef = useRef(initialIndex);

  const [loadFailed, setLoadFailed] = useState(false);
  const [zoomed, setZoomed] = useState(false);

  const touchStartRef = useRef<{ x: number; y: number; at: number } | null>(null);

  // Sync queue index on open transition, external initialIndex change, or list shrink
  useEffect(() => {
    const openedNow = isOpen && !prevOpenRef.current;
    const initialChanged = initialIndex !== prevInitialIndexRef.current;
    prevOpenRef.current = isOpen;
    prevInitialIndexRef.current = initialIndex;

    if (!isOpen || !items || items.length === 0) return;

    if (openedNow || (initialChanged && typeof initialIndex === 'number')) {
      setCurrentIndex(resolveStartIndex(items, src, initialIndex));
      return;
    }

    setCurrentIndex((prev) => clampIndex(prev, items.length));
  }, [isOpen, initialIndex, items, src]);

  const safeIndex = isMulti && items ? clampIndex(currentIndex, items.length) : 0;
  const activeItem = isMulti && items ? items[safeIndex] : null;
  const activeSrc = isOpen ? (activeItem?.src ?? src) : null;
  const activeAlt = activeItem?.alt ?? alt;
  const activeCaption = activeItem?.caption !== undefined ? activeItem.caption : caption;
  const activeMetaNode = activeItem?.metaNode !== undefined ? activeItem.metaNode : metaNode;

  const canPrev = isMulti && safeIndex > 0;
  const canNext = isMulti && safeIndex < totalCount - 1;

  const navigateToIndex = (nextIdx: number) => {
    if (!isMulti || !items) return;
    const clamped = clampIndex(nextIdx, items.length);
    if (clamped === safeIndex) return;
    setCurrentIndex(clamped);
    onIndexChangeRef.current?.(clamped);
  };

  useEffect(() => {
    setLoadFailed(false);
    setZoomed(false);
  }, [activeSrc]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (isOpen) {
      if (!dialog.open) {
        dialog.showModal();
        closeBtnRef.current?.focus();
      }
    } else if (dialog.open) {
      closingProgrammaticallyRef.current = true;
      dialog.close('');
    }
  }, [isOpen]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined') return;
    if ('closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    let pressedOutside = false;
    const handlePointerDown = (e: PointerEvent) => {
      if (!dialog.open) {
        pressedOutside = false;
        return;
      }
      pressedOutside = isOutside(e);
    };
    const handlePointerUp = (e: PointerEvent) => {
      if (dialog.open && pressedOutside && isOutside(e)) {
        dialog.close('');
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', handlePointerDown);
    dialog.addEventListener('pointerup', handlePointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', handlePointerDown);
      dialog.removeEventListener('pointerup', handlePointerUp);
    };
  }, []);

  const handleDialogClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';

    if (closingProgrammaticallyRef.current) {
      closingProgrammaticallyRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const handleDialogKeyDown = (e: ReactKeyboardEvent<HTMLDialogElement>) => {
    if (!isMulti || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      if (canPrev) navigateToIndex(safeIndex - 1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      if (canNext) navigateToIndex(safeIndex + 1);
    }
  };

  const handleStageTouchStart = (e: ReactTouchEvent<HTMLDivElement>) => {
    if (!isMulti || zoomed) {
      touchStartRef.current = null;
      return;
    }
    if (e.touches.length !== 1) {
      touchStartRef.current = null;
      return;
    }
    const touch = e.touches[0];
    touchStartRef.current = { x: touch.clientX, y: touch.clientY, at: Date.now() };
  };

  const handleStageTouchMove = (e: ReactTouchEvent<HTMLDivElement>) => {
    if (e.touches.length > 1) {
      touchStartRef.current = null;
    }
  };

  const handleStageTouchEnd = (e: ReactTouchEvent<HTMLDivElement>) => {
    const start = touchStartRef.current;
    touchStartRef.current = null;
    if (!start || !isMulti || zoomed || e.changedTouches.length !== 1) return;
    const touch = e.changedTouches[0];
    const dx = touch.clientX - start.x;
    const dy = touch.clientY - start.y;
    const dt = Date.now() - start.at;
    if (Math.abs(dx) >= 48 && Math.abs(dx) > Math.abs(dy) * 1.35 && dt < 700) {
      if (dx < 0 && canNext) {
        navigateToIndex(safeIndex + 1);
      } else if (dx > 0 && canPrev) {
        navigateToIndex(safeIndex - 1);
      }
    }
  };

  const trimmedCaption = activeCaption?.trim() || '';
  const hasMeta = activeMetaNode !== undefined && activeMetaNode !== null && activeMetaNode !== false;
  const imgMaxHeightCls =
    trimmedCaption && hasMeta
      ? 'max-h-[62dvh]'
      : trimmedCaption || hasMeta
        ? 'max-h-[70dvh]'
        : 'max-h-[78dvh]';

  const dialogAriaLabel = isMulti
    ? `${activeAlt || '大图预览'}（第 ${safeIndex + 1} 张，共 ${totalCount} 张）`
    : activeAlt || '大图预览';

  return (
    <dialog
      ref={dialogRef}
      data-testid={activeSrc ? 'image-lightbox' : undefined}
      aria-label={dialogAriaLabel}
      onClose={handleDialogClose}
      onKeyDown={handleDialogKeyDown}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-lightbox-dialog"
    >
      {activeSrc && (
        <>
          <div
            className={`w-full flex items-center gap-2 px-1 ${
              isMulti ? 'justify-between' : 'justify-end'
            }`}
          >
            {isMulti && (
              <span
                data-testid="image-lightbox-counter"
                aria-live="polite"
                className="inline-flex items-center px-3 py-1 rounded-full bg-[#1F1A16]/80 border border-white/20 text-xs font-semibold text-white tabular-nums shrink-0"
              >
                {safeIndex + 1} / {totalCount}
              </span>
            )}

            <div className="flex items-center gap-2 shrink-0">
              {!loadFailed && (
                <>
                  <button
                    type="button"
                    data-testid="image-lightbox-zoom"
                    onClick={() => setZoomed((z) => !z)}
                    aria-label={zoomed ? '还原图片尺寸' : '放大查看原图'}
                    aria-pressed={zoomed}
                    className={LIGHTBOX_BTN_CLS}
                  >
                    {zoomed ? (
                      <ZoomOut className="w-4 h-4" aria-hidden="true" />
                    ) : (
                      <ZoomIn className="w-4 h-4" aria-hidden="true" />
                    )}
                  </button>
                  <a
                    href={activeSrc}
                    download
                    data-testid="image-lightbox-download"
                    aria-label="下载原图"
                    className={LIGHTBOX_BTN_CLS}
                  >
                    <Download className="w-4 h-4" aria-hidden="true" />
                  </a>
                </>
              )}
              <button
                ref={closeBtnRef}
                type="button"
                data-testid="image-lightbox-close"
                autoFocus
                onClick={() => dialogRef.current?.close('close')}
                aria-label="关闭大图"
                className={LIGHTBOX_BTN_CLS}
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>
          </div>

          <div
            onTouchStart={handleStageTouchStart}
            onTouchMove={handleStageTouchMove}
            onTouchEnd={handleStageTouchEnd}
            onTouchCancel={() => {
              touchStartRef.current = null;
            }}
            className={`max-w-full flex flex-col items-center justify-center gap-3 min-h-0 ${
              zoomed ? 'overflow-auto max-h-[82dvh] rounded-2xl' : ''
            }`}
          >
            <div className="relative flex items-center justify-center max-w-full">
              {isMulti && !zoomed && (
                <>
                  <button
                    type="button"
                    data-testid="image-lightbox-prev"
                    disabled={!canPrev}
                    onClick={() => navigateToIndex(safeIndex - 1)}
                    aria-label="上一张图片"
                    className={`absolute left-2 top-1/2 -translate-y-1/2 z-10 ${LIGHTBOX_NAV_BTN_CLS}`}
                  >
                    <ChevronLeft className="w-5 h-5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    data-testid="image-lightbox-next"
                    disabled={!canNext}
                    onClick={() => navigateToIndex(safeIndex + 1)}
                    aria-label="下一张图片"
                    className={`absolute right-2 top-1/2 -translate-y-1/2 z-10 ${LIGHTBOX_NAV_BTN_CLS}`}
                  >
                    <ChevronRight className="w-5 h-5" aria-hidden="true" />
                  </button>
                </>
              )}

              {loadFailed ? (
                <div className="px-6 py-8 rounded-2xl bg-[#FFFDFA]/95 border border-[#E8E0D5] text-[#6E6259] flex flex-col items-center gap-2 shadow-2xl max-w-xs text-center">
                  <ImageOff className="w-7 h-7 text-[#C86D4E]" aria-hidden="true" />
                  <div className="text-sm font-semibold text-[#2C2520]">图片加载失败</div>
                  <div className="text-xs text-[#8C7F74]">请检查网络连接或尝试重新上传参考图</div>
                </div>
              ) : (
                <img
                  src={activeSrc}
                  alt={activeAlt}
                  onError={() => setLoadFailed(true)}
                  onDoubleClick={() => setZoomed((z) => !z)}
                  className={
                    zoomed
                      ? 'max-w-none w-auto h-auto rounded-2xl shadow-2xl select-none bg-black/20 cursor-zoom-out'
                      : `max-w-[calc(100dvw-2rem-var(--sal)-var(--sar))] ${imgMaxHeightCls} w-auto h-auto rounded-2xl shadow-2xl object-contain select-none bg-black/20 cursor-zoom-in`
                  }
                />
              )}
            </div>

            {hasMeta && (
              <div
                data-testid="image-lightbox-meta"
                className="max-w-[min(92vw,42rem)] max-h-[14dvh] overflow-y-auto flex flex-col items-center gap-1.5 rounded-2xl bg-[#1F1A16]/88 border border-white/15 px-3.5 py-2 text-xs text-[#FAF7F2] shadow-lg"
              >
                {activeMetaNode}
              </div>
            )}

            {trimmedCaption && (
              <div
                data-testid="image-lightbox-caption"
                className="max-w-[min(92vw,42rem)] max-h-[16dvh] overflow-y-auto rounded-2xl bg-[#1F1A16]/85 border border-white/15 px-4 py-2.5 text-center text-xs sm:text-sm text-[#FAF7F2] leading-relaxed break-words shadow-lg"
              >
                {trimmedCaption}
              </div>
            )}
          </div>
        </>
      )}
    </dialog>
  );
}

export default ImageLightbox;
