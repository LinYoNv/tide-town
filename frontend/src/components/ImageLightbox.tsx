import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Download, ImageOff, X, ZoomIn, ZoomOut } from 'lucide-react';

export interface ImageLightboxProps {
  src: string | null;
  alt?: string;
  caption?: string;
  metaNode?: ReactNode;
  onClose: () => void;
}

const LIGHTBOX_BTN_CLS =
  'w-9 h-9 rounded-full bg-[#1F1A16]/80 hover:bg-[#1F1A16] active:bg-[#2C2520] border border-white/20 text-white flex items-center justify-center transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white';

/**
 * Reusable full-screen image preview lightbox built on native modal <dialog>.
 * - Native showModal() + closedby="any" + Safari pointer-outside fallback
 * - Native Escape / back-gesture dismissal and automatic focus restoration
 * - Scroll containment via CSS overscroll-behavior (never mutates body.style.overflow)
 * - Respects mobile safe-area CSS vars (--sat / --sab / --sal / --sar)
 */
export function ImageLightbox({
  src,
  alt = '大图预览',
  caption,
  metaNode,
  onClose,
}: ImageLightboxProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const closingProgrammaticallyRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const [loadFailed, setLoadFailed] = useState(false);
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    setLoadFailed(false);
    setZoomed(false);
  }, [src]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (src) {
      if (!dialog.open) {
        dialog.showModal();
        closeBtnRef.current?.focus();
      }
    } else if (dialog.open) {
      closingProgrammaticallyRef.current = true;
      dialog.close('');
    }
  }, [src]);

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

  const trimmedCaption = caption?.trim() || '';
  const hasMeta = metaNode !== undefined && metaNode !== null && metaNode !== false;
  const imgMaxHeightCls =
    trimmedCaption && hasMeta
      ? 'max-h-[62dvh]'
      : trimmedCaption || hasMeta
        ? 'max-h-[70dvh]'
        : 'max-h-[78dvh]';

  return (
    <dialog
      ref={dialogRef}
      data-testid={src ? 'image-lightbox' : undefined}
      aria-label={alt || '大图预览'}
      onClose={handleDialogClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-lightbox-dialog"
    >
      {src && (
        <>
          <div className="w-full flex items-center justify-end gap-2 px-1">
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
                  href={src}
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

          <div
            className={`max-w-full flex flex-col items-center justify-center gap-3 min-h-0 ${
              zoomed ? 'overflow-auto max-h-[82dvh] rounded-2xl' : ''
            }`}
          >
            {loadFailed ? (
              <div className="px-6 py-8 rounded-2xl bg-[#FFFDFA]/95 border border-[#E8E0D5] text-[#6E6259] flex flex-col items-center gap-2 shadow-2xl max-w-xs text-center">
                <ImageOff className="w-7 h-7 text-[#C86D4E]" aria-hidden="true" />
                <div className="text-sm font-semibold text-[#2C2520]">图片加载失败</div>
                <div className="text-xs text-[#8C7F74]">请检查网络连接或尝试重新上传参考图</div>
              </div>
            ) : (
              <img
                src={src}
                alt={alt}
                onError={() => setLoadFailed(true)}
                onDoubleClick={() => setZoomed((z) => !z)}
                className={
                  zoomed
                    ? 'max-w-none w-auto h-auto rounded-2xl shadow-2xl select-none bg-black/20 cursor-zoom-out'
                    : `max-w-[calc(100dvw-2rem-var(--sal)-var(--sar))] ${imgMaxHeightCls} w-auto h-auto rounded-2xl shadow-2xl object-contain select-none bg-black/20 cursor-zoom-in`
                }
              />
            )}

            {hasMeta && (
              <div
                data-testid="image-lightbox-meta"
                className="max-w-[min(92vw,42rem)] max-h-[14dvh] overflow-y-auto flex flex-col items-center gap-1.5 rounded-2xl bg-[#1F1A16]/88 border border-white/15 px-3.5 py-2 text-xs text-[#FAF7F2] shadow-lg"
              >
                {metaNode}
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
