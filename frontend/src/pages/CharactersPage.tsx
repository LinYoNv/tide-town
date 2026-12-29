import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type SyntheticEvent,
} from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  CalendarClock,
  ChevronRight,
  FileArchive,
  FileText,
  Loader2,
  MoreHorizontal,
  Package,
  Plus,
  Shirt,
  Sparkles,
  Upload,
  Users,
  X,
} from 'lucide-react';
import {
  CharacterFormPanel,
  buildRoomMetaById,
  type CharacterFormFocusRequest,
} from '../components/CharacterFormPanel';
import { BondBookModal } from '../components/characters/BondBookModal';
import {
  CharacterHeroCard,
  type CharacterHeroPreviewPayload,
} from '../components/characters/CharacterHeroCard';
import { CharacterPersonaView } from '../components/characters/CharacterPersonaView';
import {
  CharacterRefDrawer,
  type RefGenBackend,
} from '../components/characters/CharacterRefDrawer';
import { CharacterSchedulePanel } from '../components/characters/CharacterSchedulePanel';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ImageLightbox } from '../components/ImageLightbox';
import { StorybookAvatar } from '../components/StorybookAvatar';
import { getLocalTodayStr } from '../components/schedule/scheduleHelpers';
import { ApiError, api } from '../lib/api';
import {
  CHARACTER_ARCHIVE_COPY,
  formatArchivedSectionTitle,
  formatDisableConfirmTitle,
  formatToggleEnabledToast,
  partitionCharactersByEnabled,
} from '../lib/characterArchive';
import { imageGenApi, type ConfiguredImageGenBackends } from '../lib/imageGenApi';
import type { Character, CharacterImportCardResponse, TownPlace } from '../lib/types';
import { useAppStore } from '../stores/appStore';
import { WardrobePage } from './WardrobePage';

type CharacterSection = 'wardrobe' | 'persona' | 'schedule';

type ConfirmDialogState =
  | { kind: 'disable'; character: Character }
  | { kind: 'delete'; character: Character }
  | { kind: 'delete-ref'; character: Character }
  | { kind: 'leave-dirty'; scope: 'edit' | 'create'; actionLabel: string; onConfirm: () => void };

type ConfiguredBackendsState = ConfiguredImageGenBackends & {
  moss_image?: boolean;
};

type ImageGenConfigCompat = {
  active_backend?: string;
  configured_backends?: {
    nai_native?: boolean;
    sta1n?: boolean;
    gpt_image?: boolean;
    moss_image?: boolean;
  };
  moss_image?: { has_api_key?: boolean };
};

function pickDefaultRefGenBackend(
  configured: { nai_native: boolean; moss_image?: boolean; gpt_image: boolean },
  activeBackend?: string | null,
): RefGenBackend {
  if (activeBackend === 'nai_native' && configured.nai_native) return 'nai_native';
  if (activeBackend === 'moss_image' && configured.moss_image) return 'moss_image';
  if (activeBackend === 'gpt_image' && configured.gpt_image) return 'gpt_image';
  if (configured.nai_native) return 'nai_native';
  if (configured.moss_image) return 'moss_image';
  if (configured.gpt_image) return 'gpt_image';
  return 'nai_native';
}

function formatRefBackendLabel(
  backendUsed: string | null | undefined,
  fallback: RefGenBackend,
): string {
  const key =
    backendUsed === 'gpt_image' ||
    backendUsed === 'nai_native' ||
    backendUsed === 'moss_image'
      ? backendUsed
      : fallback;
  if (key === 'gpt_image') return 'GPT Image';
  if (key === 'moss_image') return 'MOSS Image';
  return 'NAI';
}

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const TAB_FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const CHARACTER_REF_MAX_BYTES = 10 * 1024 * 1024;
const CHARACTER_IMPORT_MAX_BYTES = 32 * 1024 * 1024;

const IMPORT_FORMAT_LABELS: Record<string, string> = {
  st_v3: 'SillyTavern v3',
  st_v2: 'SillyTavern v2',
  st_v1: 'SillyTavern v1',
  tide_town_zip: '潮汐完整角色包',
  tide_town_json: '潮汐角色卡 JSON',
};

function formatImportCardFormat(sourceFormat: string): string {
  return IMPORT_FORMAT_LABELS[sourceFormat] ?? sourceFormat;
}

function formatFileSizeShort(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function sanitizeDownloadFilename(rawName: string): string {
  const cleaned = rawName.replace(/[\\/:*?"<>|\u0000-\u001F]+/g, '_').trim();
  return cleaned || 'character';
}

function formatApiErrorText(err: unknown, fallbackMessage: string): string {
  if (err instanceof ApiError) {
    const msg = err.message || fallbackMessage;
    return err.code ? `[${err.code}] ${msg}` : msg;
  }
  if (err instanceof Error) {
    return err.message || fallbackMessage;
  }
  return fallbackMessage;
}

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isValidIsoDate(val: string | null | undefined): val is string {
  if (!val || !ISO_DATE_RE.test(val)) return false;
  const [y, m, d] = val.split('-').map((n) => Number.parseInt(n, 10));
  if (m < 1 || m > 12 || d < 1 || d > 31) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

function getTzTodayStr(tz: string): string {
  const now = new Date();
  try {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).formatToParts(now);
    const pick = (t: string) => parts.find((p) => p.type === t)?.value;
    const [y, m, d] = [pick('year'), pick('month'), pick('day')];
    return y && m && d ? `${y}-${m}-${d}` : getLocalTodayStr(now);
  } catch {
    return getLocalTodayStr(now);
  }
}

const parseSection = (raw: string | null): CharacterSection => {
  if (raw === 'persona') return 'persona';
  if (raw === 'schedule') return 'schedule';
  return 'wardrobe';
};

const HAS_NATIVE_FOCUSGROUP =
  typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');

function scrollTabIntoView(el: HTMLElement | null) {
  el?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
    container: 'nearest',
  } as ScrollIntoViewOptions);
}

function handleTabListKeyDown(
  e: ReactKeyboardEvent<HTMLDivElement>,
  allowVertical: boolean,
) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isHorizontalArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isVerticalArrow = allowVertical && (e.key === 'ArrowUp' || e.key === 'ArrowDown');
  const isArrow = isHorizontalArrow || isVerticalArrow;
  const isEdge = e.key === 'Home' || e.key === 'End';
  if (!isArrow && !isEdge) return;

  // Let native focusgroup handle arrow keys where supported;
  // always handle Home/End explicitly so both native and fallback paths match.
  if (HAS_NATIVE_FOCUSGROUP && isArrow) return;

  const tabs = Array.from(
    e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'),
  );
  if (tabs.length <= 1) return;
  const currentIndex = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (currentIndex === -1) return;

  e.preventDefault();
  let nextIndex = currentIndex;
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
    nextIndex = (currentIndex + 1) % tabs.length;
  } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
    nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
  } else if (e.key === 'Home') {
    nextIndex = 0;
  } else if (e.key === 'End') {
    nextIndex = tabs.length - 1;
  }

  const nextTab = tabs[nextIndex];
  nextTab?.focus();
  scrollTabIntoView(nextTab ?? null);
}

function useIsDesktopLg(): boolean {
  const [isDesktop, setIsDesktop] = useState<boolean>(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(min-width: 1024px)').matches
      : true,
  );

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mql = window.matchMedia('(min-width: 1024px)');
    const onChange = () => setIsDesktop(mql.matches);
    onChange();
    mql.addEventListener('change', onChange);
    return () => mql.removeEventListener('change', onChange);
  }, []);

  return isDesktop;
}

interface CreateCharacterDialogProps {
  open: boolean;
  dirty: boolean;
  saving: boolean;
  places: TownPlace[];
  onRequestClose: () => void;
  onForceClosed: () => void;
  onSaved: (created: Character) => void | Promise<void>;
  onDirtyChange: (dirty: boolean) => void;
  onSavingChange: (saving: boolean) => void;
}

/**
 * Native modal <dialog className="tide-sheet-dialog"> hosting CharacterFormPanel in create mode.
 * Supports Esc / light-dismiss (closedby="any" + Safari pointer-outside fallback) with dirty-draft & saving guards.
 */
function CreateCharacterDialog({
  open,
  dirty,
  saving,
  places,
  onRequestClose,
  onForceClosed,
  onSaved,
  onDirtyChange,
  onSavingChange,
}: CreateCharacterDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closingByPropRef = useRef(false);
  const dirtyRef = useRef(dirty);
  const savingRef = useRef(saving);
  const onRequestCloseRef = useRef(onRequestClose);
  const onForceClosedRef = useRef(onForceClosed);
  dirtyRef.current = dirty;
  savingRef.current = saving;
  onRequestCloseRef.current = onRequestClose;
  onForceClosedRef.current = onForceClosed;

  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  // Safari fallback for declarative <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (
      !dialog ||
      typeof HTMLDialogElement === 'undefined' ||
      'closedBy' in HTMLDialogElement.prototype
    ) {
      return;
    }
    const isOutside = (e: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      );
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && !savingRef.current && isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (dialog.open && !savingRef.current && pressedOutside && isOutside(e)) {
        if (dirtyRef.current) {
          onRequestCloseRef.current();
        } else {
          dialog.close('');
        }
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const handleCancel = (event: SyntheticEvent<HTMLDialogElement>) => {
    if (savingRef.current) {
      event.preventDefault();
      return;
    }
    // Check event.cancelable to avoid opening an orphan ConfirmDialog when CloseWatcher bypasses preventDefault()
    if (!dirtyRef.current || !event.cancelable) return;
    event.preventDefault();
    onRequestCloseRef.current();
  };

  const handleClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onForceClosedRef.current();
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={open ? 'character-create-dialog' : undefined}
      aria-labelledby={titleId}
      onCancel={handleCancel}
      onClose={handleClose}
      {...({ closedby: saving ? 'none' : 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{
        backgroundColor: '#FFFDFA',
        borderColor: '#E6D6C7',
      }}
    >
      {open && (
        <CharacterFormPanel
          mode="create"
          variant="dialog"
          titleId={titleId}
          autoFocusName
          places={places}
          onSaved={onSaved}
          onCancel={onRequestClose}
          onDirtyChange={onDirtyChange}
          onSavingChange={onSavingChange}
        />
      )}
    </dialog>
  );
}

interface ImportCharacterDialogProps {
  open: boolean;
  importing: boolean;
  onClose: () => void;
  onImportFile: (
    file: File,
    generateStarter: boolean,
  ) => Promise<{ ok: boolean; error?: string }>;
}

/**
 * Native modal <dialog className="tide-sheet-dialog"> for importing SillyTavern PNG v2/v3,
 * Tide Town complete .zip packs, or JSON character cards (file drop/pick or JSON paste).
 */
function ImportCharacterDialog({
  open,
  importing,
  onClose,
  onImportFile,
}: ImportCharacterDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const filePickerRef = useRef<HTMLInputElement | null>(null);
  const errorAlertRef = useRef<HTMLDivElement | null>(null);
  const closingByPropRef = useRef(false);
  const importingRef = useRef(importing);
  const onCloseRef = useRef(onClose);
  importingRef.current = importing;
  onCloseRef.current = onClose;

  const titleId = useId();
  const starterId = useId();
  const pasteId = useId();

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedJson, setPastedJson] = useState('');
  const [generateStarter, setGenerateStarter] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      setSelectedFile(null);
      setPastedJson('');
      setGenerateStarter(false);
      setIsDragging(false);
      setLocalError(null);
    }
  }, [open]);

  useEffect(() => {
    if (localError) {
      errorAlertRef.current?.scrollIntoView({ block: 'nearest', behavior: 'auto' });
    }
  }, [localError]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  // Safari fallback for declarative <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (
      !dialog ||
      typeof HTMLDialogElement === 'undefined' ||
      'closedBy' in HTMLDialogElement.prototype
    ) {
      return;
    }
    const isOutside = (e: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      );
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && !importingRef.current && isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (dialog.open && !importingRef.current && pressedOutside && isOutside(e)) {
        dialog.close('');
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const handleCancel = (event: SyntheticEvent<HTMLDialogElement>) => {
    if (importingRef.current) {
      event.preventDefault();
    }
  };

  const handleClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const acceptCandidateFile = (file: File | null | undefined) => {
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (!lower.endsWith('.png') && !lower.endsWith('.json') && !lower.endsWith('.zip')) {
      setLocalError('仅支持 .png（SillyTavern v2/v3 角色卡）、.zip（潮汐角色包）或 .json 文件');
      return;
    }
    if (file.size > CHARACTER_IMPORT_MAX_BYTES) {
      setLocalError('导入文件不能超过 32MB');
      return;
    }
    setLocalError(null);
    setSelectedFile(file);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (importing) return;
    const file = event.dataTransfer.files?.[0];
    acceptCandidateFile(file);
  };

  const handleSubmit = async () => {
    if (importing) return;
    setLocalError(null);

    let fileToUpload = selectedFile;
    if (!fileToUpload) {
      if (!pastedJson.trim()) {
        setLocalError('请先拖入或选择 .png / .zip / .json 文件，或在下方粘贴 JSON 内容');
        return;
      }
      try {
        JSON.parse(pastedJson);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'JSON 语法无效';
        setLocalError(`粘贴的 JSON 解析失败：${msg}`);
        return;
      }
      fileToUpload = new File([pastedJson], 'pasted-character-card.json', {
        type: 'application/json',
      });
    }

    const result = await onImportFile(fileToUpload, generateStarter);
    if (result.ok) {
      dialogRef.current?.close('');
    } else if (result.error) {
      setLocalError(result.error);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={open ? 'character-import-dialog' : undefined}
      aria-labelledby={titleId}
      onCancel={handleCancel}
      onClose={handleClose}
      {...({ closedby: importing ? 'none' : 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{
        backgroundColor: '#FFFDFA',
        borderColor: '#E6D6C7',
      }}
    >
      {open && (
        <div className="flex flex-col max-h-[86dvh] bg-[#FFFDFA] text-[#2C2520] min-w-0">
          <header className="px-4 sm:px-6 pt-4 pb-3.5 border-b border-[#EFE7DA] bg-[#FAF6EE] flex items-center justify-between gap-3 shrink-0">
            <div className="flex items-center gap-2.5 min-w-0">
              <span className="w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F2D3C5] text-[#C86D4E] inline-flex items-center justify-center shrink-0">
                <Upload className="w-4 h-4" aria-hidden="true" />
              </span>
              <div className="min-w-0">
                <h1 id={titleId} className="text-base font-bold text-[#2C2520] truncate">
                  导入角色卡 / 完整角色包
                </h1>
                <p className="text-[11px] text-[#7D7066] truncate">
                  兼容 SillyTavern PNG v2/v3、潮汐角色包 (.zip) 与 JSON
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={importing}
              onClick={() => dialogRef.current?.close('')}
              aria-label="关闭导入弹窗"
              className={`inline-flex items-center justify-center min-w-8 min-h-8 p-1.5 rounded-xl bg-[#FFFDFA] hover:bg-[#FCEEE8] border border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D] disabled:opacity-50 cursor-pointer ${FOCUS_RING_CLS}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </header>

          <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4 tide-thin-scrollbar min-w-0">
            {/* Hidden Modal Picker */}
            <input
              ref={filePickerRef}
              type="file"
              accept=".png,.json,.zip,image/png,application/json,application/zip"
              data-testid="character-import-modal-file-input"
              onChange={(e) => {
                acceptCandidateFile(e.target.files?.[0]);
                e.target.value = '';
              }}
              className="hidden"
            />

            {/* Drag-and-Drop Zone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                if (!importing) setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`rounded-2xl border-2 border-dashed p-5 text-center space-y-2.5 motion-safe:transition-colors ${
                isDragging
                  ? 'border-[#C86D4E] bg-[#FCEEE8]/70'
                  : 'border-[#DFD2C0] bg-[#FAF7F2]'
              }`}
            >
              <div className="w-10 h-10 rounded-2xl bg-[#FFFDFA] border border-[#EAE0D0] text-[#C86D4E] mx-auto flex items-center justify-center">
                <FileArchive className="w-5 h-5" aria-hidden="true" />
              </div>

              {selectedFile ? (
                <div className="space-y-1.5">
                  <p className="text-xs font-bold text-[#2C2520] break-all">{selectedFile.name}</p>
                  <p className="text-[11px] text-[#7D7066] tabular-nums">
                    {formatFileSizeShort(selectedFile.size)}
                  </p>
                  <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                    <button
                      type="button"
                      disabled={importing}
                      onClick={() => filePickerRef.current?.click()}
                      className={`px-3 py-1.5 rounded-xl bg-[#FFFDFA] hover:bg-[#F3ECE1] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      更换文件
                    </button>
                    <button
                      type="button"
                      disabled={importing}
                      onClick={() => {
                        setSelectedFile(null);
                        setLocalError(null);
                      }}
                      className={`px-3 py-1.5 rounded-xl bg-[#FFFDFA] hover:bg-[#FDF0EF] border border-[#E2D6C5] text-xs font-medium text-[#8C6D58] hover:text-[#A63530] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      清除
                    </button>
                  </div>
                </div>
              ) : (
                <div className="space-y-2">
                  <p className="text-xs font-semibold text-[#3B322B]">
                    拖拽角色卡文件到这里，或点击选择文件
                  </p>
                  <p className="text-[11px] text-[#8A7D72] leading-relaxed">
                    支持 <strong className="text-[#5C4E43]">.png</strong>（SillyTavern v2/v3 角色卡，自动提取头像与设定）、
                    <strong className="text-[#5C4E43]">.zip</strong>（潮汐带图完整角色包）、
                    <strong className="text-[#5C4E43]">.json</strong>（角色卡 JSON），最大 32MB
                  </p>
                  <button
                    type="button"
                    disabled={importing}
                    onClick={() => filePickerRef.current?.click()}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#FFFDFA] hover:bg-[#FCEEE8] border border-[#E2D6C5] hover:border-[#C86D4E] text-xs font-semibold text-[#534A43] hover:text-[#B35B3D] cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                  >
                    <Upload className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                    选择 .png / .zip / .json 文件
                  </button>
                </div>
              )}
            </div>

            {/* Starter Generation Option */}
            <label
              htmlFor={starterId}
              className="flex items-start gap-2.5 rounded-2xl bg-[#FAF6EE] border border-[#EAE0D0] p-3 cursor-pointer"
            >
              <input
                id={starterId}
                type="checkbox"
                checked={generateStarter}
                disabled={importing}
                onChange={(e) => setGenerateStarter(e.target.checked)}
                className={`mt-0.5 w-4 h-4 rounded accent-[#C86D4E] cursor-pointer ${FOCUS_RING_CLS}`}
              />
              <span className="min-w-0 flex-1 space-y-0.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                  <Sparkles className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  <span>入镇后自动生成初始衣橱</span>
                </span>
                <span className="block text-[11px] text-[#7D7066] leading-relaxed">
                  导入外部角色卡时，可调用已配置的对话模型为她补充更贴合角色风格的基础衣橱服饰（耗时约数秒）。
                </span>
              </span>
            </label>

            {/* Collapsible JSON Paste Compatibility Section */}
            <details className="group rounded-2xl border border-[#EAE0D0] bg-[#FFFDFA]">
              <summary
                className={`list-none flex items-center justify-between gap-2 px-3.5 py-2.5 text-xs font-semibold text-[#5C4E43] cursor-pointer select-none rounded-2xl ${FOCUS_RING_CLS}`}
              >
                <span>或者直接粘贴 JSON 角色卡文本</span>
                <ChevronRight
                  className="w-4 h-4 text-[#8A7D72] motion-safe:transition-transform group-open:rotate-90 shrink-0"
                  aria-hidden="true"
                />
              </summary>
              <div className="px-3.5 pb-3.5 pt-1 space-y-1.5 border-t border-[#F2ECE3]">
                <label htmlFor={pasteId} className="block text-[11px] text-[#7D7066]">
                  粘贴潮汐 JSON 或 SillyTavern JSON 文本（若上方已选择文件，优先使用所选文件）
                </label>
                <textarea
                  id={pasteId}
                  rows={5}
                  value={pastedJson}
                  disabled={importing}
                  onChange={(e) => {
                    setPastedJson(e.target.value);
                    if (localError) setLocalError(null);
                  }}
                  placeholder='{"character": { "name": "..." }}'
                  className={`w-full rounded-xl border border-[#E5DACB] bg-[#FAF7F2] px-3 py-2 text-xs font-mono text-[#2C2520] placeholder:text-[#A5988C] resize-y ${FOCUS_RING_CLS}`}
                />
              </div>
            </details>

            {localError && (
              <div
                ref={errorAlertRef}
                role="alert"
                data-testid="character-import-error"
                className="flex items-start gap-2 rounded-xl bg-[#FDF0EF] border border-[#F0C8C5] px-3.5 py-2.5 text-xs font-medium text-[#9E342F] break-words leading-relaxed"
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-[#C2413B]" aria-hidden="true" />
                <span className="min-w-0 flex-1">{localError}</span>
              </div>
            )}
          </div>

          <footer className="px-4 sm:px-6 py-3.5 border-t border-[#EFE7DA] bg-[#FAF6EE] flex flex-wrap items-center justify-end gap-2 shrink-0">
            <button
              type="button"
              disabled={importing}
              onClick={() => dialogRef.current?.close('')}
              className={`min-h-9 px-3.5 py-1.5 rounded-xl bg-[#FFFDFA] hover:bg-[#F3ECE1] border border-[#E2D6C5] text-xs font-semibold text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING_CLS}`}
            >
              取消
            </button>
            <button
              type="button"
              data-testid="character-import-submit-btn"
              disabled={importing || (!selectedFile && !pastedJson.trim())}
              aria-busy={importing || undefined}
              onClick={() => void handleSubmit()}
              className={`inline-flex items-center gap-1.5 min-h-9 px-4 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs disabled:opacity-50 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              {importing ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
              ) : (
                <Upload className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{importing ? '正在导入…' : '开始导入'}</span>
            </button>
          </footer>
        </div>
      )}
    </dialog>
  );
}

interface ExportPackDialogProps {
  character: Character | null;
  exporting: boolean;
  onClose: () => void;
  onConfirm: (character: Character, includeCoreCard: boolean) => Promise<void>;
}

/**
 * Native modal <dialog className="tide-confirm-dialog"> for exporting a complete .zip character pack.
 */
function ExportPackDialog({
  character,
  exporting,
  onClose,
  onConfirm,
}: ExportPackDialogProps) {
  const open = Boolean(character);
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closingByPropRef = useRef(false);
  const exportingRef = useRef(exporting);
  const onCloseRef = useRef(onClose);
  exportingRef.current = exporting;
  onCloseRef.current = onClose;

  const titleId = useId();
  const checkboxId = useId();
  const [includeCoreCard, setIncludeCoreCard] = useState(false);

  useEffect(() => {
    if (!open) {
      setIncludeCoreCard(false);
    }
  }, [open, character?.id]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (
      !dialog ||
      typeof HTMLDialogElement === 'undefined' ||
      'closedBy' in HTMLDialogElement.prototype
    ) {
      return;
    }
    const isOutside = (e: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      );
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && !exportingRef.current && isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (dialog.open && !exportingRef.current && pressedOutside && isOutside(e)) {
        dialog.close('');
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const handleCancel = (event: SyntheticEvent<HTMLDialogElement>) => {
    if (exportingRef.current) {
      event.preventDefault();
    }
  };

  const handleClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={open ? 'character-export-pack-dialog' : undefined}
      aria-labelledby={titleId}
      onCancel={handleCancel}
      onClose={handleClose}
      {...({ closedby: exporting ? 'none' : 'any' } as Record<string, string>)}
      className="tide-confirm-dialog"
      style={{
        backgroundColor: '#FFFDFA',
        borderColor: '#E6D6C7',
      }}
    >
      {character && (
        <div className="p-5 sm:p-6 space-y-4 text-[#2C2520]">
          <div className="flex items-start gap-3">
            <span className="w-9 h-9 rounded-2xl bg-[#FCEEE8] border border-[#F2D3C5] text-[#C86D4E] inline-flex items-center justify-center shrink-0">
              <Package className="w-4 h-4" aria-hidden="true" />
            </span>
            <div className="min-w-0 space-y-1">
              <h1 id={titleId} className="text-base font-bold text-[#2C2520] break-words">
                导出「{character.name}」完整角色包 (.zip)
              </h1>
              <p className="text-xs text-[#6E6259] leading-relaxed">
                将自动打包人设档案、固定作息、头像与立绘参考图以及衣橱服饰清单与穿搭图片，方便在其他实例完整迁移导入。
              </p>
            </div>
          </div>

          <label
            htmlFor={checkboxId}
            className="flex items-start gap-2.5 rounded-2xl bg-[#FAF6EE] border border-[#EAE0D0] p-3 cursor-pointer"
          >
            <input
              id={checkboxId}
              type="checkbox"
              checked={includeCoreCard}
              disabled={exporting}
              onChange={(e) => setIncludeCoreCard(e.target.checked)}
              className={`mt-0.5 w-4 h-4 rounded accent-[#C86D4E] cursor-pointer ${FOCUS_RING_CLS}`}
            />
            <span className="min-w-0 flex-1 space-y-0.5">
              <span className="block text-xs font-semibold text-[#2C2520]">
                同时导出私人核心记忆卡
              </span>
              <span className="block text-[11px] text-[#7D7066] leading-relaxed">
                默认不勾选，避免分享给他人时附带个人称呼与相处约定等私密记忆。
              </span>
            </span>
          </label>

          <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
            <button
              type="button"
              disabled={exporting}
              onClick={() => dialogRef.current?.close('')}
              className={`min-h-9 px-3.5 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F3ECE1] border border-[#E2D6C5] text-xs font-semibold text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING_CLS}`}
            >
              取消
            </button>
            <button
              type="button"
              data-testid="character-export-pack-confirm-btn"
              disabled={exporting}
              aria-busy={exporting || undefined}
              onClick={async () => {
                await onConfirm(character, includeCoreCard);
                dialogRef.current?.close('');
              }}
              className={`inline-flex items-center gap-1.5 min-h-9 px-4 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs disabled:opacity-50 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              {exporting ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
              ) : (
                <Package className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{exporting ? '正在打包…' : '下载 .zip 角色包'}</span>
            </button>
          </div>
        </div>
      )}
    </dialog>
  );
}

export function CharactersPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const clearCharacterTransit = useAppStore((s) => s.clearCharacterTransit);
  const setMovedNotice = useAppStore((s) => s.setMovedNotice);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';

  const isDesktop = useIsDesktopLg();

  const [fallbackCharId, setFallbackCharId] = useState<string>('');
  const [createFormOpen, setCreateFormOpen] = useState(false);
  const [createDirty, setCreateDirty] = useState(false);
  const [createSaving, setCreateSaving] = useState(false);
  const [isEditingPersona, setIsEditingPersona] = useState(false);
  const [editDirty, setEditDirty] = useState(false);
  const [personaFocusRequest, setPersonaFocusRequest] = useState<CharacterFormFocusRequest | null>(
    null,
  );
  const [refDrawerOpen, setRefDrawerOpen] = useState(false);
  const [refDrawerFeedback, setRefDrawerFeedback] = useState<{
    kind: 'error' | 'success';
    text: string;
  } | null>(null);
  const [mobileRosterMenuOpen, setMobileRosterMenuOpen] = useState(false);
  const [focusMobileMenuItem, setFocusMobileMenuItem] = useState(false);

  const [deletingCharId, setDeletingCharId] = useState<string | null>(null);
  const [togglingEnabledCharId, setTogglingEnabledCharId] = useState<string | null>(null);
  const [confirmDialog, setConfirmDialog] = useState<ConfirmDialogState | null>(null);
  const [lightbox, setLightbox] = useState<CharacterHeroPreviewPayload | null>(null);

  // Single shared image-gen backend state (shared across CharacterRefDrawer & embedded WardrobePage)
  const [configuredBackends, setConfiguredBackends] =
    useState<ConfiguredBackendsState | null>(null);
  const [refGenBackend, setRefGenBackend] = useState<RefGenBackend>('nai_native');
  const [uploadingRefCharId, setUploadingRefCharId] = useState<string | null>(null);
  const [generatingRefCharId, setGeneratingRefCharId] = useState<string | null>(null);
  const [settingAvatarCharId, setSettingAvatarCharId] = useState<string | null>(null);
  const [deletingRefCharId, setDeletingRefCharId] = useState<string | null>(null);
  const [importingChar, setImportingChar] = useState(false);
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [exportingCharId, setExportingCharId] = useState<string | null>(null);
  const [exportingPackCharId, setExportingPackCharId] = useState<string | null>(null);
  const [exportPackTarget, setExportPackTarget] = useState<Character | null>(null);
  const [bondBookOpen, setBondBookOpen] = useState(false);

  const personaPanelRef = useRef<HTMLDivElement | null>(null);
  const schedulePanelRef = useRef<HTMLDivElement | null>(null);
  const charTabListRef = useRef<HTMLDivElement | null>(null);
  const sectionTabListRef = useRef<HTMLDivElement | null>(null);
  const importFileInputRef = useRef<HTMLInputElement | null>(null);
  const mobileMenuContainerRef = useRef<HTMLDivElement | null>(null);
  const mobileMoreBtnRef = useRef<HTMLButtonElement | null>(null);
  const mobileMenuListRef = useRef<HTMLDivElement | null>(null);
  const userPickedBackendRef = useRef(false);

  const charTabIdPrefix = useId();
  const archivedSectionLabelId = useId();
  const sectionTabIdPrefix = useId();
  const mobileMoreBtnId = useId();
  const mobileMenuId = useId();
  const prevSelectedCharIdRef = useRef<string | null>(null);
  const prevSectionRef = useRef<CharacterSection | null>(null);

  const queryCharId = searchParams.get('character_id') || searchParams.get('char');
  const rawQueryDate = searchParams.get('date');
  const validQueryDate = isValidIsoDate(rawQueryDate) ? rawQueryDate : undefined;
  const section: CharacterSection = parseSection(searchParams.get('section'));

  const { active: activeChars, archived: archivedChars } = useMemo(
    () => partitionCharactersByEnabled(characters),
    [characters],
  );

  // Single source of truth: URL ?character_id= if valid, else local fallback, else first active character
  const selectedChar = useMemo<Character | null>(() => {
    if (characters.length === 0) return null;
    if (queryCharId) {
      const fromQuery = characters.find((c) => c.id === queryCharId);
      if (fromQuery) return fromQuery;
    }
    if (fallbackCharId) {
      const fromFallback = characters.find((c) => c.id === fallbackCharId);
      if (fromFallback) return fromFallback;
    }
    return activeChars[0] ?? archivedChars[0] ?? characters[0];
  }, [characters, activeChars, archivedChars, queryCharId, fallbackCharId]);

  const roomMetaById = useMemo(() => buildRoomMetaById(places), [places]);

  // Fetch image-gen backend availability once (graceful degradation on failure)
  useEffect(() => {
    let cancelled = false;
    imageGenApi
      .getConfig()
      .then((cfg) => {
        if (cancelled) return;
        const cfgCompat = cfg as ImageGenConfigCompat;
        const configured: ConfiguredImageGenBackends & { moss_image: boolean } = {
          nai_native:
            cfgCompat.configured_backends?.nai_native ?? Boolean(cfg.nai_native?.has_api_key),
          sta1n: cfgCompat.configured_backends?.sta1n ?? Boolean(cfg.sta1n?.has_token),
          gpt_image:
            cfgCompat.configured_backends?.gpt_image ?? Boolean(cfg.gpt_image?.has_api_key),
          moss_image:
            cfgCompat.configured_backends?.moss_image ?? Boolean(cfgCompat.moss_image?.has_api_key),
        };
        setConfiguredBackends(configured);
        if (!userPickedBackendRef.current) {
          setRefGenBackend(pickDefaultRefGenBackend(configured, cfgCompat.active_backend));
        }
      })
      .catch(() => {
        // Silently degrade if image-gen config cannot be fetched
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Close mobile roster menu automatically when switching to desktop breakpoint
  useEffect(() => {
    if (isDesktop) {
      setMobileRosterMenuOpen(false);
      setFocusMobileMenuItem(false);
    }
  }, [isDesktop]);

  // Focus first item when mobile roster overflow menu opens via keyboard
  useEffect(() => {
    if (!mobileRosterMenuOpen || !focusMobileMenuItem) return;
    const firstItem = mobileMenuListRef.current?.querySelector<HTMLButtonElement>(
      '[role="menuitem"]:not([disabled])',
    );
    firstItem?.focus();
    setFocusMobileMenuItem(false);
  }, [mobileRosterMenuOpen, focusMobileMenuItem]);

  // Close mobile roster overflow menu on outside pointerdown, focus leaving, or Escape
  useEffect(() => {
    if (!mobileRosterMenuOpen) return;
    const handlePointerDown = (event: PointerEvent) => {
      if (!mobileMenuContainerRef.current?.contains(event.target as Node)) {
        setMobileRosterMenuOpen(false);
      }
    };
    const handleFocusIn = (event: FocusEvent) => {
      if (!mobileMenuContainerRef.current?.contains(event.target as Node)) {
        setMobileRosterMenuOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setMobileRosterMenuOpen(false);
        mobileMoreBtnRef.current?.focus();
      }
    };
    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('focusin', handleFocusIn);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('focusin', handleFocusIn);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [mobileRosterMenuOpen]);

  // Keep selected tabs scrolled into view & reset character-scoped transient states when switching characters
  const selectedCharId = selectedChar?.id ?? null;
  useEffect(() => {
    if (
      prevSelectedCharIdRef.current !== null &&
      selectedCharId !== prevSelectedCharIdRef.current
    ) {
      setIsEditingPersona(false);
      setEditDirty(false);
      setPersonaFocusRequest(null);
      setRefDrawerOpen(false);
      setRefDrawerFeedback(null);
      setBondBookOpen(false);
      if (selectedCharId) {
        const activeTab =
          charTabListRef.current?.querySelector<HTMLElement>('[aria-selected="true"]');
        scrollTabIntoView(activeTab ?? null);
      }
    }
    prevSelectedCharIdRef.current = selectedCharId;
  }, [selectedCharId]);

  useEffect(() => {
    if (prevSectionRef.current !== null && prevSectionRef.current !== section) {
      if (section !== 'persona') {
        setIsEditingPersona(false);
        setEditDirty(false);
        setPersonaFocusRequest(null);
      }
      const activeTab =
        sectionTabListRef.current?.querySelector<HTMLElement>('[aria-selected="true"]');
      scrollTabIntoView(activeTab ?? null);
    }
    prevSectionRef.current = section;
  }, [section]);

  const syncUrlParams = (charId: string, nextSection: CharacterSection) => {
    const next = new URLSearchParams(searchParams);
    next.delete('char');
    if (charId) next.set('character_id', charId);
    else next.delete('character_id');
    next.set('section', nextSection);
    if (nextSection !== 'schedule') {
      next.delete('date');
    }
    setSearchParams(next, { replace: true });
  };

  const handleScheduleDateChange = useCallback(
    (nextDate: string) => {
      if (!isValidIsoDate(nextDate)) return;
      const tz = systemConfig?.system_timezone || 'Asia/Shanghai';
      const todayStr = getTzTodayStr(tz);
      const nextParam = nextDate === todayStr ? null : nextDate;
      setSearchParams(
        (prev) => {
          const currentParam = prev.get('date');
          if (currentParam === nextParam) return prev;
          const next = new URLSearchParams(prev);
          if (nextParam === null) next.delete('date');
          else next.set('date', nextParam);
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams, systemConfig?.system_timezone],
  );

  const requestLeaveDirtyEdit = (actionLabel: string, onConfirm: () => void) => {
    if (section !== 'persona' || !isEditingPersona || !editDirty) {
      onConfirm();
      return;
    }
    setConfirmDialog({ kind: 'leave-dirty', scope: 'edit', actionLabel, onConfirm });
  };

  const handleSelectCharacter = (charId: string) => {
    if (charId === selectedChar?.id) return;
    requestLeaveDirtyEdit('切换角色', () => {
      setIsEditingPersona(false);
      setEditDirty(false);
      setPersonaFocusRequest(null);
      setRefDrawerFeedback(null);
      setFallbackCharId(charId);
      syncUrlParams(charId, section);
    });
  };

  const handleSelectSection = (nextSection: CharacterSection) => {
    if (nextSection === section) return;
    const apply = () => {
      if (nextSection !== 'persona') {
        setIsEditingPersona(false);
        setEditDirty(false);
        setPersonaFocusRequest(null);
      }
      syncUrlParams(selectedChar?.id ?? '', nextSection);
    };
    if (section === 'persona') {
      requestLeaveDirtyEdit('切换标签页', apply);
    } else {
      apply();
    }
  };

  const handleOpenCreateForm = () => {
    if (createFormOpen) return;
    setMobileRosterMenuOpen(false);
    requestLeaveDirtyEdit('打开新增角色弹窗', () => {
      setEditDirty(false);
      setIsEditingPersona(false);
      setPersonaFocusRequest(null);
      setCreateDirty(false);
      setCreateSaving(false);
      setCreateFormOpen(true);
    });
  };

  const handleRequestCloseCreateDialog = () => {
    if (createSaving) return;
    if (!createDirty) {
      setCreateFormOpen(false);
      return;
    }
    setConfirmDialog({
      kind: 'leave-dirty',
      scope: 'create',
      actionLabel: '关闭新增角色弹窗',
      onConfirm: () => {
        setCreateDirty(false);
        setCreateSaving(false);
        setCreateFormOpen(false);
      },
    });
  };

  const handleForceClosedCreateDialog = () => {
    setCreateDirty(false);
    setCreateSaving(false);
    setCreateFormOpen(false);
    setConfirmDialog((cur) =>
      cur?.kind === 'leave-dirty' && cur.scope === 'create' ? null : cur,
    );
  };

  const scrollToPersonaPanel = () => {
    if (typeof window === 'undefined') return;
    const reducedMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.setTimeout(() => {
      personaPanelRef.current?.scrollIntoView({
        behavior: reducedMotion ? 'auto' : 'smooth',
        block: 'nearest',
      });
    }, 50);
  };

  const handleOpenScheduleFromHero = () => {
    if (section === 'schedule') {
      const reducedMotion =
        typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      schedulePanelRef.current?.scrollIntoView({
        behavior: reducedMotion ? 'auto' : 'smooth',
        block: 'nearest',
      });
      return;
    }
    handleSelectSection('schedule');
  };

  const handleStartEditPersona = (focusField?: CharacterFormFocusRequest['field']) => {
    if (!selectedChar) return;
    if (section !== 'persona') {
      syncUrlParams(selectedChar.id, 'persona');
    }
    setIsEditingPersona(true);
    if (focusField) {
      setPersonaFocusRequest((prev) => ({ field: focusField, seq: (prev?.seq ?? 0) + 1 }));
    } else {
      setPersonaFocusRequest(null);
      scrollToPersonaPanel();
    }
  };

  const handleEditAppearanceTagsFromDrawer = () => {
    setRefDrawerOpen(false);
    setRefDrawerFeedback(null);
    handleStartEditPersona('appearance_tags');
  };

  const handleOpenRefDrawer = () => {
    setRefDrawerFeedback(null);
    setRefDrawerOpen(true);
  };

  const handleCloseRefDrawer = () => {
    setRefDrawerOpen(false);
    setRefDrawerFeedback(null);
  };

  const handleRequestCancelEditPersona = () => {
    requestLeaveDirtyEdit('退出编辑', () => {
      setEditDirty(false);
      setIsEditingPersona(false);
      setPersonaFocusRequest(null);
    });
  };

  const handleCreateSaved = async (created: Character) => {
    setCreateDirty(false);
    setCreateSaving(false);
    setCreateFormOpen(false);
    setIsEditingPersona(false);
    setEditDirty(false);
    setPersonaFocusRequest(null);
    await refreshWorld();
    setFallbackCharId(created.id);
    syncUrlParams(created.id, 'wardrobe');
    pushToast({ type: 'success', message: `新角色「${created.name}」已创建` });
  };

  const handleEditSaved = async (updated: Character) => {
    setEditDirty(false);
    setIsEditingPersona(false);
    setPersonaFocusRequest(null);
    await refreshWorld();
    pushToast({ type: 'success', message: `角色「${updated.name}」人设已保存` });
  };

  const executeDeleteCharacter = async (ch: Character) => {
    if (deletingCharId) return;
    const nextCharId = characters.filter((c) => c.id !== ch.id)[0]?.id ?? '';
    setDeletingCharId(ch.id);
    try {
      await api.deleteCharacter(ch.id);
      await refreshWorld();
      setRefDrawerOpen(false);
      setRefDrawerFeedback(null);
      setIsEditingPersona(false);
      setEditDirty(false);
      setPersonaFocusRequest(null);
      setFallbackCharId(nextCharId);
      syncUrlParams(nextCharId, nextCharId ? section : 'wardrobe');
      pushToast({ type: 'success', message: `已删除角色「${ch.name}」` });
    } catch (err) {
      pushApiError(err, '删除角色失败');
    } finally {
      setDeletingCharId(null);
    }
  };

  const handleDeleteCharacter = (ch: Character) => {
    if (deletingCharId) return;
    setConfirmDialog({ kind: 'delete', character: ch });
  };

  const executeToggleCharacterEnabled = async (ch: Character, nextEnabled: boolean) => {
    if (togglingEnabledCharId) return;
    setTogglingEnabledCharId(ch.id);
    // Anchor selection & URL before calling API so neither WS broadcast nor refreshWorld
    // silently jumps selection/focus to the next active character.
    setFallbackCharId(ch.id);
    syncUrlParams(ch.id, section);
    try {
      await api.setCharacterEnabled(ch.id, nextEnabled);
      if (!nextEnabled) {
        clearCharacterTransit(ch.id);
        if (useAppStore.getState().movedNotice?.character_id === ch.id) {
          setMovedNotice(null);
        }
      }
      await refreshWorld({ immediate: true });
      pushToast({
        type: 'success',
        message: formatToggleEnabledToast(ch.name, nextEnabled),
      });
    } catch (err) {
      pushApiError(err, nextEnabled ? '重新启用角色失败' : '停用封存角色失败');
    } finally {
      setTogglingEnabledCharId((cur) => (cur === ch.id ? null : cur));
    }
  };

  const handleToggleCharacterEnabled = (ch: Character) => {
    if (togglingEnabledCharId) return;
    if (ch.enabled) {
      setConfirmDialog({ kind: 'disable', character: ch });
    } else {
      void executeToggleCharacterEnabled(ch, true);
    }
  };

  const handleTriggerImportChar = () => {
    if (importingChar) return;
    setMobileRosterMenuOpen(false);
    requestLeaveDirtyEdit('导入角色卡', () => {
      setImportDialogOpen(true);
    });
  };

  const formatImportSuccessMessage = (res: CharacterImportCardResponse): string => {
    const formatLabel = formatImportCardFormat(res.source_format);
    const parts: string[] = [`已按 ${formatLabel} 导入角色「${res.character.name}」`];
    if (res.imported_wardrobe_count > 0) {
      parts.push(`含 ${res.imported_wardrobe_count} 件衣橱服饰`);
    }
    if (res.imported_core_cards_count > 0) {
      parts.push(`${res.imported_core_cards_count} 张核心卡`);
    }
    if (res.starter_generated) {
      parts.push('并已生成初始衣橱');
    }
    return parts.join('，');
  };

  const executeImportCharacterCard = async (
    file: File,
    generateStarter: boolean,
  ): Promise<{ ok: boolean; error?: string }> => {
    if (importingChar) return { ok: false };
    if (file.size > CHARACTER_IMPORT_MAX_BYTES) {
      const msg = '角色卡导入文件不能超过 32MB';
      pushToast({
        type: 'error',
        code: 'FILE_TOO_LARGE',
        message: msg,
      });
      return { ok: false, error: msg };
    }
    setImportingChar(true);
    try {
      const res = await api.importCharacterCard(file, { generateStarter });
      setCreateDirty(false);
      setCreateSaving(false);
      setCreateFormOpen(false);
      setRefDrawerOpen(false);
      setRefDrawerFeedback(null);
      setBondBookOpen(false);
      setIsEditingPersona(false);
      setEditDirty(false);
      setPersonaFocusRequest(null);
      await refreshWorld();
      setFallbackCharId(res.character.id);
      syncUrlParams(res.character.id, 'wardrobe');
      pushToast({
        type: 'success',
        message: formatImportSuccessMessage(res),
      });
      if (res.starter_error) {
        pushToast({
          type: 'info',
          message: `角色已入镇，但自动生成初始衣橱未完成：${res.starter_error}`,
        });
      }
      return { ok: true };
    } catch (err) {
      const errMsg = formatApiErrorText(err, '导入角色卡失败');
      pushApiError(err, '导入角色卡失败');
      return { ok: false, error: errMsg };
    } finally {
      setImportingChar(false);
    }
  };

  const handleImportCharFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    await executeImportCharacterCard(file, false);
  };

  const handleExportCharacterPack = async (ch: Character, includeCoreCard: boolean) => {
    if (exportingPackCharId === ch.id) return;
    setExportingPackCharId(ch.id);
    try {
      const { blob, filename } = await api.downloadCharacterExportPack(ch.id, includeCoreCard);
      triggerBlobDownload(blob, filename || `${sanitizeDownloadFilename(ch.name)}-pack.zip`);
      pushToast({
        type: 'success',
        message: includeCoreCard
          ? `已导出「${ch.name}」完整角色包（含私人核心卡）`
          : `已导出「${ch.name}」完整角色包 (.zip)`,
      });
    } catch (err) {
      pushApiError(err, '导出完整角色包失败');
    } finally {
      setExportingPackCharId((cur) => (cur === ch.id ? null : cur));
    }
  };

  const handleExportCharacter = async (ch: Character) => {
    if (exportingCharId === ch.id) return;
    setExportingCharId(ch.id);
    try {
      const bundle = await api.exportCharacterBundle(ch.id);
      const jsonStr = JSON.stringify(bundle, null, 2);
      const blob = new Blob([jsonStr], { type: 'application/json;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${sanitizeDownloadFilename(ch.name)}-card.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      pushToast({
        type: 'success',
        message:
          bundle.wardrobe.length > 0
            ? `已导出「${ch.name}」角色卡（含 ${bundle.wardrobe.length} 件衣橱服饰）`
            : `已导出「${ch.name}」角色卡`,
      });
    } catch (err) {
      pushApiError(err, '导出角色卡失败');
    } finally {
      setExportingCharId((cur) => (cur === ch.id ? null : cur));
    }
  };

  const handleSelectRefBackend = (backend: RefGenBackend) => {
    userPickedBackendRef.current = true;
    setRefGenBackend(backend);
  };

  const handleUploadRefFile = async (file: File) => {
    if (!selectedChar) return;
    if (uploadingRefCharId === selectedChar.id || generatingRefCharId === selectedChar.id) return;
    if (file.size > CHARACTER_REF_MAX_BYTES) {
      const msg = '角色参考图不能超过 10MB';
      setRefDrawerFeedback({ kind: 'error', text: msg });
      pushToast({ type: 'error', message: msg });
      return;
    }
    const charId = selectedChar.id;
    const charName = selectedChar.name;
    const prevTags = (selectedChar.appearance_tags ?? '').trim();
    setRefDrawerFeedback(null);
    setUploadingRefCharId(charId);
    try {
      const updated = await api.uploadCharacterRefImage(charId, file, { extract_tags: true });
      await refreshWorld();
      const nextTags = (updated.appearance_tags ?? '').trim();
      const msg =
        nextTags && nextTags !== prevTags
          ? `已上传「${charName}」的角色参考图，并自动提取永久外貌标签`
          : `已上传「${charName}」的角色参考图`;
      setRefDrawerFeedback({ kind: 'success', text: msg });
      pushToast({ type: 'success', message: msg });
    } catch (err) {
      setRefDrawerFeedback({ kind: 'error', text: formatApiErrorText(err, '上传角色参考图失败') });
      pushApiError(err, '上传角色参考图失败');
    } finally {
      setUploadingRefCharId((cur) => (cur === charId ? null : cur));
    }
  };

  const handleGenerateRefImage = async (ch: Character) => {
    if (generatingRefCharId === ch.id || uploadingRefCharId === ch.id) return;
    const charId = ch.id;
    const backend = refGenBackend;
    setRefDrawerFeedback(null);
    setGeneratingRefCharId(charId);
    try {
      const res = await api.generateCharacterRefImage(charId, {
        backend_override: backend,
        set_as_avatar: !ch.avatar_url,
      });
      await refreshWorld();
      const usedLabel = formatRefBackendLabel(res.backend_used, backend);
      const msg = `已为「${ch.name}」生成角色参考图（${usedLabel}）`;
      setRefDrawerFeedback({ kind: 'success', text: msg });
      pushToast({ type: 'success', message: msg });
    } catch (err) {
      setRefDrawerFeedback({ kind: 'error', text: formatApiErrorText(err, 'AI 生成角色参考图失败') });
      pushApiError(err, 'AI 生成角色参考图失败');
    } finally {
      setGeneratingRefCharId((cur) => (cur === charId ? null : cur));
    }
  };

  const handleSetRefAsAvatar = async (ch: Character) => {
    if (!ch.ref_image_url || settingAvatarCharId === ch.id) return;
    const charId = ch.id;
    setRefDrawerFeedback(null);
    setSettingAvatarCharId(charId);
    try {
      await api.setCharacterRefAsAvatar(charId);
      await refreshWorld();
      const msg = `已将「${ch.name}」的参考图设为头像`;
      setRefDrawerFeedback({ kind: 'success', text: msg });
      pushToast({ type: 'success', message: msg });
    } catch (err) {
      setRefDrawerFeedback({ kind: 'error', text: formatApiErrorText(err, '同步角色头像失败') });
      pushApiError(err, '同步角色头像失败');
    } finally {
      setSettingAvatarCharId((cur) => (cur === charId ? null : cur));
    }
  };

  const executeDeleteRefImage = async (ch: Character) => {
    if (deletingRefCharId === ch.id) return;
    const charId = ch.id;
    setRefDrawerFeedback(null);
    setDeletingRefCharId(charId);
    try {
      await api.deleteCharacterRefImage(charId);
      await refreshWorld();
      const msg = `已移除「${ch.name}」的角色参考图`;
      setRefDrawerFeedback({ kind: 'success', text: msg });
      pushToast({ type: 'success', message: msg });
    } catch (err) {
      setRefDrawerFeedback({ kind: 'error', text: formatApiErrorText(err, '移除角色参考图失败') });
      pushApiError(err, '移除角色参考图失败');
    } finally {
      setDeletingRefCharId((cur) => (cur === charId ? null : cur));
    }
  };

  const handleRequestDeleteRefImage = (ch: Character) => {
    if (deletingRefCharId === ch.id) return;
    setConfirmDialog({ kind: 'delete-ref', character: ch });
  };

  const handleConfirmDialogConfirm = () => {
    const active = confirmDialog;
    setConfirmDialog(null);
    if (!active) return;
    if (active.kind === 'disable') {
      void executeToggleCharacterEnabled(active.character, false);
    } else if (active.kind === 'delete') {
      void executeDeleteCharacter(active.character);
    } else if (active.kind === 'delete-ref') {
      void executeDeleteRefImage(active.character);
    } else {
      active.onConfirm();
    }
  };

  const handleConfirmDialogCancel = () => {
    setConfirmDialog(null);
  };

  const handleMobileMoreBtnKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (!mobileRosterMenuOpen) {
        setFocusMobileMenuItem(true);
        setMobileRosterMenuOpen(true);
      } else {
        const items = Array.from(
          mobileMenuListRef.current?.querySelectorAll<HTMLButtonElement>(
            '[role="menuitem"]:not([disabled])',
          ) ?? [],
        );
        if (items.length > 0) {
          const target = event.key === 'ArrowUp' ? items[items.length - 1] : items[0];
          target?.focus();
        }
      }
    }
  };

  const handleMobileMenuKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    const items = Array.from(
      mobileMenuListRef.current?.querySelectorAll<HTMLButtonElement>(
        '[role="menuitem"]:not([disabled])',
      ) ?? [],
    );
    if (items.length === 0) return;
    event.preventDefault();
    const currentIdx = items.indexOf(document.activeElement as HTMLButtonElement);
    let nextIdx = 0;
    if (event.key === 'Home') {
      nextIdx = 0;
    } else if (event.key === 'End') {
      nextIdx = items.length - 1;
    } else if (event.key === 'ArrowDown') {
      nextIdx = currentIdx < 0 ? 0 : (currentIdx + 1) % items.length;
    } else {
      nextIdx = currentIdx <= 0 ? items.length - 1 : currentIdx - 1;
    }
    items[nextIdx]?.focus();
  };

  const isDangerConfirm =
    confirmDialog?.kind === 'delete' || confirmDialog?.kind === 'delete-ref';
  const confirmTitle = !confirmDialog
    ? '操作确认'
    : confirmDialog.kind === 'disable'
      ? formatDisableConfirmTitle(confirmDialog.character.name)
      : confirmDialog.kind === 'delete'
        ? `删除角色「${confirmDialog.character.name}」`
        : confirmDialog.kind === 'delete-ref'
          ? `移除「${confirmDialog.character.name}」的角色参考图`
          : '放弃未保存的修改？';
  const confirmDescription = !confirmDialog
    ? ''
    : confirmDialog.kind === 'disable'
      ? CHARACTER_ARCHIVE_COPY.disableConfirmDescription
      : confirmDialog.kind === 'delete'
        ? `确定删除角色「${confirmDialog.character.name}」吗？此操作不可撤销，该角色的人设、作息与衣橱配置将被一并移除。`
        : confirmDialog.kind === 'delete-ref'
          ? `确定移除「${confirmDialog.character.name}」的角色参考图吗？若当前头像由该参考图同步，将一并恢复默认首字头像；永久外貌标签会保留。`
          : confirmDialog.scope === 'create'
            ? `新建角色表单中已有填写内容，${confirmDialog.actionLabel}将丢弃当前草稿。`
            : `当前人设与作息表单有未保存的修改，${confirmDialog.actionLabel}将丢失这些修改。`;
  const confirmCancelLabel =
    confirmDialog?.kind === 'leave-dirty'
      ? '留在当前页'
      : confirmDialog?.kind === 'disable'
        ? CHARACTER_ARCHIVE_COPY.disableConfirmCancelLabel
        : '取消';
  const confirmOkLabel =
    confirmDialog?.kind === 'disable'
      ? CHARACTER_ARCHIVE_COPY.disableConfirmOkLabel
      : confirmDialog?.kind === 'delete'
        ? '确认删除'
        : confirmDialog?.kind === 'delete-ref'
          ? '确认移除'
          : '放弃修改并继续';

  const activeBucketHasSelected = Boolean(
    selectedChar && activeChars.some((ch) => ch.id === selectedChar.id),
  );
  const archivedBucketHasSelected = Boolean(
    selectedChar && archivedChars.some((ch) => ch.id === selectedChar.id),
  );

  const renderCharacterTab = (ch: Character, indexInBucket: number, bucketHasSelected: boolean) => {
    const active = ch.id === selectedChar?.id;
    const isRovingTabStop = active || (!bucketHasSelected && indexInBucket === 0);
    const isAsleep = ch.enabled && ch.sleep_state === 'asleep';
    const isDrowsy = ch.enabled && ch.sleep_state === 'drowsy';
    const roomLabel = ch.enabled
      ? ch.room_name || (ch.room_id ? '当前房间' : '未分配房间')
      : '已封存 · 记录已保留';
    return (
      <button
        key={ch.id}
        id={`${charTabIdPrefix}-${ch.id}`}
        type="button"
        role="tab"
        aria-selected={active}
        tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : isRovingTabStop ? 0 : -1}
        data-testid={`character-tab-${ch.id}`}
        onClick={() => handleSelectCharacter(ch.id)}
        onFocus={(e) => scrollTabIntoView(e.currentTarget)}
        {...(isRovingTabStop ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
        className={`tide-tab shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1.5 min-h-9 rounded-full border text-xs font-semibold whitespace-nowrap cursor-pointer motion-safe:transition-colors lg:w-full lg:px-2.5 lg:py-2 lg:rounded-2xl lg:gap-2.5 lg:text-left lg:whitespace-normal ${TAB_FOCUS_RING_CLS} ${
          active
            ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#9E4B30] shadow-2xs'
            : ch.enabled
              ? 'bg-[#FFFDFA] lg:bg-transparent border-[#E8E0D5] lg:border-transparent text-[#534A43] hover:bg-[#FAF5EC] hover:border-[#D4C5B4] lg:hover:border-[#EFE6D9]'
              : 'bg-[#F6F3ED] lg:bg-transparent border-[#E3DBD0] lg:border-transparent text-[#5E5248] hover:bg-[#EFEAE1] hover:border-[#D3C8B8] lg:hover:border-[#E8DFD2]'
        }`}
      >
        <span className={ch.enabled ? 'shrink-0' : 'shrink-0 opacity-80 grayscale-[25%]'}>
          <StorybookAvatar char={ch} size={isDesktop ? 28 : 22} showMoodDot={ch.enabled} />
        </span>
        <span className="min-w-0 flex-1 flex flex-col">
          <span className="flex items-center gap-1.5 min-w-0">
            <span
              className={`truncate max-w-[6.5rem] lg:max-w-none font-semibold ${
                active ? 'text-[#9E4B30]' : ch.enabled ? 'text-[#2C2520]' : 'text-[#4F463F]'
              }`}
            >
              {ch.name}
            </span>
            {!ch.enabled && (
              <span className="inline-flex px-1.5 py-0.5 rounded-md bg-[#EAE3D8] text-[#594F46] text-[10px] font-medium leading-tight shrink-0">
                {CHARACTER_ARCHIVE_COPY.archivedCompactBadge}
              </span>
            )}
          </span>
          <span className="hidden lg:flex items-center gap-1 text-[11px] font-normal text-[#7A6E64] mt-0.5 min-w-0">
            <span className="truncate">{roomLabel}</span>
            {isAsleep && (
              <span className="shrink-0 text-[10px] font-semibold text-[#4A5D7A]">· 熟睡</span>
            )}
            {isDrowsy && (
              <span className="shrink-0 text-[10px] font-medium text-[#6C7B95]">· 犯困</span>
            )}
          </span>
        </span>
      </button>
    );
  };

  const isSelectedUploadingRef = Boolean(selectedChar && uploadingRefCharId === selectedChar.id);
  const isSelectedGeneratingRef = Boolean(selectedChar && generatingRefCharId === selectedChar.id);
  const isSelectedSettingAvatar = Boolean(selectedChar && settingAvatarCharId === selectedChar.id);
  const isSelectedDeletingRef = Boolean(selectedChar && deletingRefCharId === selectedChar.id);

  return (
    <div
      data-testid="characters-page"
      className="max-w-6xl mx-auto w-full px-3 sm:px-6 py-3 sm:py-5 lg:py-6"
    >
      <h1 className="visually-hidden">角色管理</h1>

      {/* Shared Hidden Multi-Format Import Input (.png / .json / .zip) */}
      <input
        ref={importFileInputRef}
        type="file"
        accept=".png,.json,.zip,image/png,application/json,application/zip"
        data-testid="character-import-file-input"
        onChange={(e) => void handleImportCharFile(e)}
        className="hidden"
      />

      <div className="grid grid-cols-1 lg:grid-cols-[240px_minmax(0,1fr)] gap-3 sm:gap-4 lg:gap-5 items-start">
        {/* Resident Roster: Desktop 240px Sticky Card / Mobile Compact Single-Row Bar */}
        <aside
          aria-label={`${worldShortName}居民名录`}
          className="min-w-0 lg:sticky lg:top-6 lg:bg-[#FFFDFA] lg:border lg:border-[#E8E0D5] lg:rounded-3xl lg:p-3.5 lg:shadow-[0_2px_14px_rgba(44,37,32,0.04)] lg:flex lg:flex-col lg:max-h-[calc(100dvh-3rem)]"
        >
          {/* Desktop Roster Header */}
          <div className="hidden lg:flex items-center justify-between gap-2 px-1.5 pb-2.5 mb-2.5 border-b border-[#EFE8DC] shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <div className="w-7 h-7 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center shrink-0">
                <Users className="w-3.5 h-3.5" aria-hidden="true" />
              </div>
              <h2 className="text-sm font-bold text-[#2C2520] truncate">{worldShortName}居民</h2>
            </div>
            <span className="inline-flex items-center justify-center min-w-6 h-5 px-1.5 rounded-full bg-[#F4EFE6] border border-[#E6DDD0] text-[11px] font-semibold text-[#6E6259] tabular-nums shrink-0">
              {characters.length}
            </span>
          </div>

          {/* Mobile Single-Row Bar / Desktop Vertical Stack */}
          <div className="flex items-center gap-2 min-w-0 lg:flex-col lg:items-stretch lg:gap-2.5 lg:min-h-0 lg:flex-1">
            {characters.length > 0 ? (
              <div
                ref={charTabListRef}
                className="flex-1 min-w-0 flex flex-nowrap items-center gap-1.5 overflow-x-auto no-scrollbar tide-tab-scroll py-1 px-1 -my-1 -mx-1 lg:flex-col lg:items-stretch lg:gap-1 lg:overflow-x-visible lg:overflow-y-auto lg:tide-thin-scrollbar lg:p-1 lg:-m-1"
              >
                {activeChars.length > 0 && (
                  <div
                    role="tablist"
                    aria-label={`${worldShortName}居民列表`}
                    aria-orientation={isDesktop ? 'vertical' : 'horizontal'}
                    onKeyDown={(e) => handleTabListKeyDown(e, isDesktop)}
                    {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
                    className="flex flex-nowrap items-center gap-1.5 shrink-0 lg:flex-col lg:items-stretch lg:gap-1 lg:shrink"
                  >
                    {activeChars.map((ch, idx) =>
                      renderCharacterTab(ch, idx, activeBucketHasSelected),
                    )}
                  </div>
                )}

                {archivedChars.length > 0 && (
                  <>
                    {activeChars.length > 0 && (
                      <span
                        aria-hidden="true"
                        className="lg:hidden h-5 w-px bg-[#DFD5C6] shrink-0 mx-0.5"
                      />
                    )}
                    <div
                      id={archivedSectionLabelId}
                      data-testid="characters-archived-section-label"
                      className={`shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-full bg-[#F1ECE4] border border-[#E3DBD0] text-[10.5px] font-semibold text-[#5E5248] whitespace-nowrap select-none lg:w-full lg:px-2 lg:py-1 lg:rounded-none lg:bg-transparent lg:border-0 lg:text-[11px] lg:text-[#6E6259] ${
                        activeChars.length > 0
                          ? 'lg:mt-2 lg:pt-2.5 lg:border-t lg:border-[#ECE4D8]'
                          : ''
                      }`}
                    >
                      <span>{formatArchivedSectionTitle(archivedChars.length)}</span>
                    </div>
                    <div
                      role="tablist"
                      aria-labelledby={archivedSectionLabelId}
                      aria-orientation={isDesktop ? 'vertical' : 'horizontal'}
                      onKeyDown={(e) => handleTabListKeyDown(e, isDesktop)}
                      {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
                      className="flex flex-nowrap items-center gap-1.5 shrink-0 lg:flex-col lg:items-stretch lg:gap-1 lg:shrink"
                    >
                      {archivedChars.map((ch, idx) =>
                        renderCharacterTab(ch, idx, archivedBucketHasSelected),
                      )}
                    </div>
                  </>
                )}
              </div>
            ) : (
              <div className="flex-1 min-w-0 flex items-center gap-2 lg:block lg:py-4 lg:text-center">
                <span className="text-sm font-bold text-[#2C2520] truncate lg:hidden">{worldShortName}居民</span>
                <span className="text-xs text-[#8C7F74] tabular-nums lg:hidden">0 位</span>
                <p className="hidden lg:block text-xs text-[#8C7F74]">还没有居民入住{worldShortName}</p>
              </div>
            )}

            {/* Roster Action Controls (Single DOM Add Button + Responsive Import Action) */}
            <div className="shrink-0 flex items-center gap-1.5 lg:flex-col lg:items-stretch lg:gap-1.5 lg:pt-2.5 lg:border-t lg:border-[#EFE8DC]">
              <button
                type="button"
                data-testid="character-add-btn"
                aria-label="新增角色"
                onClick={handleOpenCreateForm}
                className={`inline-flex items-center justify-center gap-1.5 min-w-9 min-h-9 px-2 lg:w-full lg:px-3 lg:py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <Plus className="w-4 h-4 lg:w-3.5 lg:h-3.5 shrink-0" aria-hidden="true" />
                <span className="hidden lg:inline">新增角色</span>
              </button>

              {isDesktop ? (
                <button
                  type="button"
                  data-testid="character-import-btn"
                  disabled={importingChar}
                  aria-busy={importingChar || undefined}
                  onClick={handleTriggerImportChar}
                  className={`w-full inline-flex items-center justify-center gap-1.5 min-h-9 px-3 py-2 rounded-xl bg-[#FAF7F2] hover:bg-[#F3ECE1] border border-[#E5DACB] hover:border-[#C86D4E] text-[#534A43] hover:text-[#B35B3D] text-xs font-semibold disabled:opacity-55 whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                >
                  {importingChar ? (
                    <Loader2
                      className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0"
                      aria-hidden="true"
                    />
                  ) : (
                    <Upload className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  )}
                  <span>{importingChar ? '导入中…' : '导入角色卡'}</span>
                </button>
              ) : (
                <div ref={mobileMenuContainerRef} className="relative">
                  <button
                    ref={mobileMoreBtnRef}
                    id={mobileMoreBtnId}
                    type="button"
                    data-testid="character-roster-more-btn"
                    aria-haspopup="menu"
                    aria-expanded={mobileRosterMenuOpen}
                    aria-controls={mobileRosterMenuOpen ? mobileMenuId : undefined}
                    aria-label="更多角色列表操作"
                    onClick={(event) => {
                      const willOpen = !mobileRosterMenuOpen;
                      if (willOpen && event.detail === 0) {
                        setFocusMobileMenuItem(true);
                      }
                      setMobileRosterMenuOpen(willOpen);
                    }}
                    onKeyDown={handleMobileMoreBtnKeyDown}
                    className={`inline-flex items-center justify-center min-w-9 min-h-9 p-1.5 rounded-xl border cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                      mobileRosterMenuOpen
                        ? 'bg-[#FCEEE8] border-[#E2BFA9] text-[#B35B3D]'
                        : 'bg-[#FFFDFA] hover:bg-[#F3ECE1] border-[#E8E0D5] text-[#6E6259] hover:text-[#2C2520]'
                    }`}
                  >
                    {importingChar ? (
                      <Loader2
                        className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]"
                        aria-hidden="true"
                      />
                    ) : (
                      <MoreHorizontal className="w-4 h-4" aria-hidden="true" />
                    )}
                  </button>

                  {mobileRosterMenuOpen && (
                    <div
                      ref={mobileMenuListRef}
                      id={mobileMenuId}
                      role="menu"
                      aria-labelledby={mobileMoreBtnId}
                      onKeyDown={handleMobileMenuKeyDown}
                      className="absolute right-0 top-full mt-1.5 z-30 min-w-[148px] rounded-2xl bg-[#FFFDFA] border border-[#E6DACB] shadow-[0_10px_28px_rgba(44,37,32,0.14)] p-1.5"
                    >
                      <button
                        type="button"
                        role="menuitem"
                        data-testid="character-import-btn"
                        disabled={importingChar}
                        aria-busy={importingChar || undefined}
                        onClick={handleTriggerImportChar}
                        className={`w-full flex items-center gap-2 min-h-9 px-2.5 py-1.5 rounded-xl text-xs font-medium text-[#3E352E] hover:bg-[#FAF5EC] disabled:opacity-50 text-left whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                      >
                        {importingChar ? (
                          <Loader2
                            className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0"
                            aria-hidden="true"
                          />
                        ) : (
                          <Upload
                            className="w-3.5 h-3.5 text-[#C86D4E] shrink-0"
                            aria-hidden="true"
                          />
                        )}
                        <span>{importingChar ? '导入中…' : '导入角色卡'}</span>
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </aside>

        {/* Main Profile Stage */}
        <div className="min-w-0">
          {characters.length === 0 ? (
            <section className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-8 sm:p-10 text-center space-y-3.5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
              <div className="w-12 h-12 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] mx-auto flex items-center justify-center">
                <Users className="w-6 h-6" aria-hidden="true" />
              </div>
              <h2 className="text-base font-bold text-[#2C2520]">还没有角色入住{worldShortName}</h2>
              <p className="text-xs text-[#6E6259] max-w-md mx-auto leading-relaxed [text-wrap:pretty]">
                先创建第一位居民角色或导入已有角色卡，即可在这里统一管理她的人设档案、固定作息、每日衣橱穿搭与今日日程。
              </p>
              <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
                <button
                  type="button"
                  data-testid="character-empty-add-btn"
                  onClick={handleOpenCreateForm}
                  className={`inline-flex items-center gap-1.5 min-h-9 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                >
                  <Plus className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>新增角色</span>
                </button>
                <button
                  type="button"
                  disabled={importingChar}
                  onClick={handleTriggerImportChar}
                  className={`inline-flex items-center gap-1.5 min-h-9 px-3.5 py-2 rounded-xl bg-[#FAF7F2] hover:bg-[#F3ECE1] border border-[#E2D6C5] text-[#534A43] text-xs font-semibold disabled:opacity-55 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                >
                  {importingChar ? (
                    <Loader2
                      className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0"
                      aria-hidden="true"
                    />
                  ) : (
                    <Upload className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  )}
                  <span>{importingChar ? '导入中…' : '导入角色卡'}</span>
                </button>
              </div>
            </section>
          ) : (
            selectedChar && (
              <div
                role="tabpanel"
                aria-labelledby={`${charTabIdPrefix}-${selectedChar.id}`}
                className="min-w-0 space-y-3 sm:space-y-4"
              >
                {/* Deduplicated Compact Character Hero Card */}
                <CharacterHeroCard
                  character={selectedChar}
                  onOpenRefDrawer={handleOpenRefDrawer}
                  onEdit={() => handleStartEditPersona()}
                  onToggleEnabled={() => handleToggleCharacterEnabled(selectedChar)}
                  onExport={() => handleExportCharacter(selectedChar)}
                  onExportPack={() => setExportPackTarget(selectedChar)}
                  onDelete={() => handleDeleteCharacter(selectedChar)}
                  onOpenSchedule={handleOpenScheduleFromHero}
                  onOpenBondBook={() => setBondBookOpen(true)}
                  activeSection={section}
                  onPreviewImage={(payload) => setLightbox(payload)}
                  togglingEnabled={togglingEnabledCharId === selectedChar.id}
                  exporting={exportingCharId === selectedChar.id}
                  exportingPack={exportingPackCharId === selectedChar.id}
                  deleting={deletingCharId === selectedChar.id}
                />

                {/* Refined 3-Tab Segmented Switcher (WAI-ARIA Tablist + URL ?section= Sync) */}
                <div
                  ref={sectionTabListRef}
                  role="tablist"
                  aria-label="角色详情分区"
                  onKeyDown={(e) => handleTabListKeyDown(e, false)}
                  {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
                  className="grid grid-cols-3 sm:inline-flex flex-nowrap items-center gap-1 p-1 rounded-2xl bg-[#F4EFE6] border border-[#E8E0D5] max-w-full"
                >
                  {(
                    [
                      ['wardrobe', 'char-section-wardrobe', '衣橱与穿搭', Shirt],
                      ['persona', 'char-section-persona', '人设与固定作息', FileText],
                      ['schedule', 'char-section-schedule', '今日日程', CalendarClock],
                    ] as const
                  ).map(([key, testId, label, Icon]) => {
                    const active = section === key;
                    return (
                      <button
                        key={key}
                        id={`${sectionTabIdPrefix}-${key}`}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : active ? 0 : -1}
                        data-testid={testId}
                        onClick={() => handleSelectSection(key)}
                        onFocus={(e) => scrollTabIntoView(e.currentTarget)}
                        {...(active ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
                        className={`tide-tab min-w-0 shrink-0 inline-flex items-center justify-center gap-1 sm:gap-1.5 min-h-9 px-1.5 sm:px-3.5 py-2 rounded-xl text-[11px] sm:text-xs font-semibold motion-safe:transition-colors whitespace-nowrap cursor-pointer ${TAB_FOCUS_RING_CLS} ${
                          active
                            ? 'bg-[#FFFDFA] text-[#B35B3D] shadow-xs border border-[#E7CFC3]'
                            : 'text-[#6E6259] hover:text-[#2C2520] border border-transparent'
                        }`}
                      >
                        <Icon className="w-3 h-3 sm:w-3.5 sm:h-3.5 shrink-0" aria-hidden="true" />
                        <span className="truncate">{label}</span>
                        {key === 'persona' && isEditingPersona && editDirty && (
                          <>
                            <span
                              className="w-1.5 h-1.5 rounded-full bg-[#D69B2D] shrink-0"
                              aria-hidden="true"
                            />
                            <span className="visually-hidden">（有未保存修改）</span>
                          </>
                        )}
                      </button>
                    );
                  })}
                </div>

                {/* Section Tab Panel */}
                <div
                  role="tabpanel"
                  aria-labelledby={`${sectionTabIdPrefix}-${section}`}
                  className="min-w-0"
                >
                  {section === 'wardrobe' ? (
                    <WardrobePage
                      embedded
                      selectedCharId={selectedChar.id}
                      configuredBackends={configuredBackends}
                      refGenBackend={refGenBackend}
                      onRefGenBackendChange={handleSelectRefBackend}
                    />
                  ) : section === 'schedule' ? (
                    <div ref={schedulePanelRef} className="min-w-0">
                      <CharacterSchedulePanel
                        character={selectedChar}
                        initialDate={validQueryDate}
                        onDateChange={handleScheduleDateChange}
                      />
                    </div>
                  ) : (
                    <div ref={personaPanelRef} className="min-w-0">
                      {isEditingPersona ? (
                        <CharacterFormPanel
                          mode="edit"
                          variant="inline"
                          character={selectedChar}
                          places={places}
                          focusFieldRequest={personaFocusRequest}
                          onSaved={handleEditSaved}
                          onCancel={handleRequestCancelEditPersona}
                          onDirtyChange={setEditDirty}
                        />
                      ) : (
                        <CharacterPersonaView
                          character={selectedChar}
                          places={places}
                          roomMetaById={roomMetaById}
                          onStartEdit={() => handleStartEditPersona()}
                          onOpenRefDrawer={handleOpenRefDrawer}
                        />
                      )}
                    </div>
                  )}
                </div>
              </div>
            )
          )}
        </div>
      </div>

      {/* Reference Portrait Management Drawer (Native <dialog>) */}
      <CharacterRefDrawer
        open={refDrawerOpen && Boolean(selectedChar)}
        character={selectedChar}
        onClose={handleCloseRefDrawer}
        refGenBackend={refGenBackend}
        onChangeRefGenBackend={handleSelectRefBackend}
        naiConfigured={configuredBackends ? configuredBackends.nai_native : null}
        gptConfigured={configuredBackends ? configuredBackends.gpt_image : null}
        mossConfigured={configuredBackends?.moss_image ?? null}
        statusFeedback={refDrawerFeedback}
        uploading={isSelectedUploadingRef}
        generating={isSelectedGeneratingRef}
        settingAvatar={isSelectedSettingAvatar}
        removing={isSelectedDeletingRef}
        onUploadRef={handleUploadRefFile}
        onGenerateRef={() => {
          if (selectedChar) return handleGenerateRefImage(selectedChar);
        }}
        onSetAsAvatar={() => {
          if (selectedChar) return handleSetRefAsAvatar(selectedChar);
        }}
        onRequestRemoveRef={() => {
          if (selectedChar) handleRequestDeleteRefImage(selectedChar);
        }}
        onPreviewImage={(payload) => setLightbox(payload)}
        onEditAppearanceTags={handleEditAppearanceTagsFromDrawer}
      />

      {/* Create Character Modal Dialog (Native <dialog className="tide-sheet-dialog">) */}
      <CreateCharacterDialog
        open={createFormOpen}
        dirty={createDirty}
        saving={createSaving}
        places={places}
        onRequestClose={handleRequestCloseCreateDialog}
        onForceClosed={handleForceClosedCreateDialog}
        onSaved={handleCreateSaved}
        onDirtyChange={setCreateDirty}
        onSavingChange={setCreateSaving}
      />

      {/* Shared Native Modal Confirmation Dialog */}
      <ConfirmDialog
        open={Boolean(confirmDialog)}
        title={confirmTitle}
        description={confirmDescription}
        cancelLabel={confirmCancelLabel}
        confirmLabel={confirmOkLabel}
        danger={isDangerConfirm}
        testId="character-confirm-dialog"
        cancelTestId="character-confirm-cancel-btn"
        confirmTestId="character-confirm-ok-btn"
        onConfirm={handleConfirmDialogConfirm}
        onCancel={handleConfirmDialogCancel}
      />

      {/* Bond Book Modal ("她眼中的我们" 羁绊温度册) */}
      <BondBookModal
        open={bondBookOpen && Boolean(selectedChar)}
        character={selectedChar}
        onClose={() => setBondBookOpen(false)}
      />

      {/* Import Character Card / Pack Dialog (SillyTavern PNG v2/v3, .zip, .json) */}
      <ImportCharacterDialog
        open={importDialogOpen}
        importing={importingChar}
        onClose={() => setImportDialogOpen(false)}
        onImportFile={executeImportCharacterCard}
      />

      {/* Export Complete Character Pack (.zip) Dialog */}
      <ExportPackDialog
        character={exportPackTarget}
        exporting={Boolean(exportPackTarget && exportingPackCharId === exportPackTarget.id)}
        onClose={() => setExportPackTarget(null)}
        onConfirm={handleExportCharacterPack}
      />

      {/* Full-Screen Reference / Portrait Preview Lightbox */}
      <ImageLightbox
        src={lightbox?.src ?? null}
        alt={lightbox?.alt}
        caption={lightbox?.caption}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}

export default CharactersPage;
