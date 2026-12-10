import { useEffect, useId, useRef, type FormEvent, type SyntheticEvent } from 'react';
import { AlertTriangle, Loader2, X } from 'lucide-react';

export interface ConfirmDialogProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  testId?: string;
  cancelTestId?: string;
  confirmTestId?: string;
  onConfirm: () => void;
  onCancel: () => void;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

/** Native modal <dialog> confirmation component replacing blocking window.confirm. */
export function ConfirmDialog({
  open, title, description, confirmLabel = '确认', cancelLabel = '取消',
  danger = false, busy = false, testId, cancelTestId, confirmTestId, onConfirm, onCancel,
}: ConfirmDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const cancelBtnRef = useRef<HTMLButtonElement | null>(null);
  const closingByPropRef = useRef(false);
  const busyRef = useRef(busy);
  const callbacksRef = useRef({ onConfirm, onCancel });
  busyRef.current = busy;
  callbacksRef.current = { onConfirm, onCancel };
  const titleId = useId();
  const descId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
      cancelBtnRef.current?.focus();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) return;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && !busyRef.current && isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (dialog.open && !busyRef.current && pressedOutside && isOutside(e)) dialog.close('');
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  const handleClose = () => {
    const dialog = dialogRef.current;
    const result = dialog?.returnValue ?? '';
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    if (result === 'confirm') callbacksRef.current.onConfirm();
    else callbacksRef.current.onCancel();
  };

  const guardBusy = (e: SyntheticEvent | FormEvent) => {
    if (busyRef.current) e.preventDefault();
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={testId}
      aria-labelledby={titleId}
      aria-describedby={descId}
      onCancel={guardBusy}
      onClose={handleClose}
      {...({ closedby: busy ? 'none' : 'any' } as Record<string, string>)}
      className="tide-confirm-dialog"
    >
      <form method="dialog" onSubmit={guardBusy} className="p-5 sm:p-6 space-y-4">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-3 min-w-0">
            <div className={`w-9 h-9 rounded-2xl flex items-center justify-center shrink-0 border ${
              danger ? 'bg-[#FDF0EF] border-[#F3C4C1] text-[#A63530]' : 'bg-[#FDF6E4] border-[#EFE0B8] text-[#9A6520]'
            }`}>
              <AlertTriangle className="w-4 h-4" aria-hidden="true" />
            </div>
            <div className="min-w-0 space-y-1">
              <h2 id={titleId} className="text-sm sm:text-base font-bold text-[#2C2520] break-words">{title}</h2>
              <p id={descId} className="text-xs text-[#5C5148] leading-relaxed break-words">{description}</p>
            </div>
          </div>
          <button
            type="submit"
            value="cancel"
            disabled={busy}
            aria-label="关闭确认框"
            className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1.5 rounded-lg text-[#8C7F74] hover:bg-[#F4EFE6] hover:text-[#2C2520] disabled:opacity-50 shrink-0 cursor-pointer ${FOCUS_RING}`}
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          <button
            ref={cancelBtnRef}
            type="submit"
            value="cancel"
            autoFocus
            disabled={busy}
            data-testid={cancelTestId}
            className={`px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs font-medium text-[#534A43] disabled:opacity-50 transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            {cancelLabel}
          </button>
          <button
            type="submit"
            value="confirm"
            disabled={busy}
            data-testid={confirmTestId}
            className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-white text-xs font-semibold shadow-xs disabled:opacity-60 transition-colors cursor-pointer ${FOCUS_RING} ${
              danger ? 'bg-[#A63530] hover:bg-[#8E2A26]' : 'bg-[#C86D4E] hover:bg-[#B35B3D]'
            }`}
          >
            {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
            <span>{confirmLabel}</span>
          </button>
        </div>
      </form>
    </dialog>
  );
}

export default ConfirmDialog;
