import {
  memo,
  useCallback,
  useEffect,
  useId,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent,
  type FocusEvent,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
} from 'react';
import {
  ArrowRight,
  CornerUpLeft,
  ImagePlus,
  Loader2,
  MapPin,
  RefreshCw,
  RotateCcw,
  Send,
  Square,
  Wand2,
  X,
} from 'lucide-react';
import { StorybookAvatar } from '../StorybookAvatar';
import { buildApiUrl } from '../../lib/api';
import {
  applyMentionSelection,
  clearChatDraft,
  detectActiveMention,
  filterMentionCandidates,
  loadChatDraft,
  saveChatDraft,
} from '../../lib/chatDrafts';
import type { ChatAttachment, MessageReplyTo } from '../../lib/types';

export interface ChatComposerHandle {
  getText: () => string;
  setText: (next: string | ((prev: string) => string)) => void;
  appendMention: (name: string) => void;
  focus: () => void;
  clear: () => void;
}

export interface ChatComposerPreviewPayload {
  src: string;
  alt?: string;
  caption?: string;
}

export interface ChatMentionCandidate {
  id: string;
  name: string;
  aliases?: string[];
  avatar_url?: string | null;
  sleep_state?: string;
}

export interface ChatAssistDraftResult {
  text: string;
  mode: 'compose' | 'expand';
  preset?: string;
}

export interface ChatComposerProps {
  roomKey?: string;
  worldEpoch?: number;
  mode: 'in_person' | 'phone';
  isGroup: boolean;
  dmCharName?: string;
  dmCharRoomName?: string | null;
  mentionCandidates?: ChatMentionCandidate[];
  blockedSameRoom: boolean;
  guardTargetRoomId: string | null;
  onGotoGuardRoom: (roomId: string) => void;
  replyTarget: MessageReplyTo | null;
  onCancelReply: () => void;
  pendingAttachments: ChatAttachment[];
  onRemovePendingAttachment: (id: string) => void;
  onPreviewAttachment?: (payload: ChatComposerPreviewPayload) => void;
  uploadingCount: number;
  sending: boolean;
  allowInterruptSend?: boolean;
  submittingSend?: boolean;
  onAssistDraft?: (params: {
    draft: string;
    signal: AbortSignal;
  }) => Promise<ChatAssistDraftResult | null>;
  assistPresetLabel?: string;
  onUploadFiles: (files: FileList | File[]) => void;
  onSendText: (text: string) => boolean | void;
  onStop: () => void;
  fileInputRef: RefObject<HTMLInputElement | null>;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
  composerHandleRef?: RefObject<ChatComposerHandle | null>;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

const COMPRESS_SIZE_THRESHOLD_BYTES = Math.round(1.5 * 1024 * 1024);
const COMPRESS_DIM_THRESHOLD_PX = 2048;
const COMPRESS_TARGET_MAX_PX = 1920;
const COMPRESS_JPEG_QUALITY = 0.88;
const AUTOGROW_FALLBACK_MAX_PX = 136; // ~5 lines

function formatReplyPreviewText(reply: MessageReplyTo): string {
  const excerpt = reply.excerpt?.trim() || '';
  const hasImg = Boolean(reply.has_attachments || (reply.attachment_count ?? 0) > 0);
  if (excerpt && hasImg) return `${excerpt} [图片]`;
  return excerpt || (hasImg ? '[图片]' : '（空消息）');
}

function toJpegFilename(originalName: string): string {
  const trimmed = originalName.trim() || 'image';
  const replaced = trimmed.replace(/\.[a-z0-9]+$/i, '.jpg');
  return replaced === trimmed ? `${trimmed}.jpg` : replaced;
}

async function isAnimatedWebp(file: File): Promise<boolean> {
  if (file.type !== 'image/webp') return false;
  try {
    const buf = await file.slice(0, 65536).arrayBuffer();
    const bytes = new Uint8Array(buf);
    // Look for ASCII "ANIM" chunk inside RIFF WEBP header
    for (let i = 12; i + 3 < bytes.length; i += 1) {
      if (
        bytes[i] === 0x41 &&
        bytes[i + 1] === 0x4e &&
        bytes[i + 2] === 0x49 &&
        bytes[i + 3] === 0x4d
      ) {
        return true;
      }
    }
  } catch {
    // ignore probe error
  }
  return false;
}

function loadImageElement(objectUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode image for compression'));
    img.src = objectUrl;
  });
}

/**
 * Compress large (>1.5MB) or oversized (>2048px) non-animated images on the client
 * using an offscreen <canvas> scaled proportionally to <=1920px JPEG (0.88 quality).
 */
export async function compressImageFileForUpload(file: File): Promise<File> {
  if (typeof document === 'undefined' || typeof URL === 'undefined') return file;
  if (!file.type.startsWith('image/')) return file;
  if (file.type === 'image/gif' || file.type === 'image/svg+xml') return file;
  if (await isAnimatedWebp(file)) return file;

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    const origW = img.naturalWidth || img.width;
    const origH = img.naturalHeight || img.height;
    if (!origW || !origH) return file;

    const oversizedBytes = file.size > COMPRESS_SIZE_THRESHOLD_BYTES;
    const oversizedDims =
      origW > COMPRESS_DIM_THRESHOLD_PX || origH > COMPRESS_DIM_THRESHOLD_PX;
    if (!oversizedBytes && !oversizedDims) {
      return file;
    }

    const scale = Math.min(1, COMPRESS_TARGET_MAX_PX / Math.max(origW, origH));
    const targetW = Math.max(1, Math.round(origW * scale));
    const targetH = Math.max(1, Math.round(origH * scale));

    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return file;

    // White backdrop so transparent PNGs do not render black when encoded as JPEG
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), 'image/jpeg', COMPRESS_JPEG_QUALITY);
    });
    if (!blob) return file;
    if (!oversizedDims && blob.size >= file.size) {
      return file;
    }

    return new File([blob], toJpegFilename(file.name), {
      type: 'image/jpeg',
      lastModified: Date.now(),
    });
  } catch (err) {
    console.warn('[ChatComposer] image compression skipped, uploading original:', err);
    return file;
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function compressImageFilesForUpload(files: FileList | File[]): Promise<File[]> {
  const list = Array.from(files);
  return Promise.all(list.map((f) => compressImageFileForUpload(f)));
}

function ChatComposerImpl(props: ChatComposerProps) {
  const {
    roomKey, worldEpoch = 0, mode, isGroup, dmCharName, dmCharRoomName, mentionCandidates,
    blockedSameRoom, guardTargetRoomId, onGotoGuardRoom, replyTarget, onCancelReply,
    pendingAttachments, onRemovePendingAttachment, onPreviewAttachment, uploadingCount,
    sending, allowInterruptSend = false, submittingSend = false,
    onAssistDraft, assistPresetLabel,
    onUploadFiles, onSendText, onStop, fileInputRef, textareaRef, composerHandleRef,
  } = props;

  const inputId = useId();
  const mentionListboxId = useId();
  const formRef = useRef<HTMLFormElement | null>(null);
  const [draftState, setDraftState] = useState<{
    roomKey: string | undefined;
    text: string;
  }>(() => ({
    roomKey,
    text: roomKey ? loadChatDraft(roomKey) : '',
  }));
  const [caretPos, setCaretPos] = useState<number | null>(null);
  const [dismissedMentionAt, setDismissedMentionAt] = useState<number | null>(null);
  const [mentionActiveIdx, setMentionActiveIdx] = useState<number>(0);
  const [draftStorageWarning, setDraftStorageWarning] = useState<boolean>(false);
  const [assisting, setAssisting] = useState<boolean>(false);
  const [assistUndoState, setAssistUndoState] = useState<{
    originalDraft: string;
    mode: 'compose' | 'expand';
    generatedText: string;
  } | null>(null);
  const assistAbortRef = useRef<AbortController | null>(null);
  const assistRequestSeqRef = useRef<number>(0);
  const assistExpectedDraftRef = useRef<string | null>(null);
  const assistUndoStateRef = useRef<{
    originalDraft: string;
    mode: 'compose' | 'expand';
    generatedText: string;
  } | null>(null);
  assistUndoStateRef.current = assistUndoState;
  const isComposingRef = useRef<boolean>(false);
  const lastCompositionEndAtRef = useRef<number | null>(null);
  const mentionOptionRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const mentionKeyboardNavRef = useRef<boolean>(false);
  const mountedRef = useRef<boolean>(true);
  const activeRoomKeyRef = useRef<string | undefined>(roomKey);
  activeRoomKeyRef.current = roomKey;
  const activeWorldEpochRef = useRef<number>(worldEpoch);
  activeWorldEpochRef.current = worldEpoch;

  const updateAssistUndoState = useCallback(
    (
      next: {
        originalDraft: string;
        mode: 'compose' | 'expand';
        generatedText: string;
      } | null,
    ) => {
      assistUndoStateRef.current = next;
      setAssistUndoState(next);
    },
    [],
  );

  const abortActiveAssist = useCallback(() => {
    assistRequestSeqRef.current += 1;
    assistExpectedDraftRef.current = null;
    const ctrl = assistAbortRef.current;
    assistAbortRef.current = null;
    if (ctrl) {
      ctrl.abort();
    }
    setAssisting(false);
  }, []);

  const invalidateAssistForDraftChange = useCallback(
    (nextText: string, prevText: string) => {
      if (nextText === prevText) return;
      if (
        assistAbortRef.current !== null &&
        nextText !== assistExpectedDraftRef.current
      ) {
        abortActiveAssist();
      }
      const undo = assistUndoStateRef.current;
      if (undo && nextText !== undo.generatedText) {
        updateAssistUndoState(null);
      }
    },
    [abortActiveAssist, updateAssistUndoState],
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      assistRequestSeqRef.current += 1;
      assistExpectedDraftRef.current = null;
      assistAbortRef.current?.abort();
      assistAbortRef.current = null;
    };
  }, []);

  // Synchronously align draft state if roomKey ever changes without remounting (never clobbers target room's draft)
  if (draftState.roomKey !== roomKey) {
    setDraftState({
      roomKey,
      text: roomKey ? loadChatDraft(roomKey) : '',
    });
  }

  const inputText = draftState.roomKey === roomKey ? draftState.text : '';
  const draftTextRef = useRef<string>(inputText);
  draftTextRef.current = inputText;

  const setInputText = useCallback(
    (next: string | ((prev: string) => string)) => {
      if (typeof next !== 'function') {
        draftTextRef.current = next;
      }
      setDraftState((prev) => {
        const base =
          prev.roomKey === roomKey ? prev.text : roomKey ? loadChatDraft(roomKey) : '';
        const nextText = typeof next === 'function' ? next(base) : next;
        draftTextRef.current = nextText;
        return { roomKey, text: nextText };
      });
    },
    [roomKey],
  );

  const applyUserDraftChange = useCallback(
    (next: string | ((prev: string) => string)) => {
      const prevText = draftTextRef.current;
      const nextText = typeof next === 'function' ? next(prevText) : next;
      if (nextText === prevText) return;
      invalidateAssistForDraftChange(nextText, prevText);
      setInputText(nextText);
    },
    [invalidateAssistForDraftChange, setInputText],
  );

  useEffect(() => {
    setCaretPos(null);
    setDismissedMentionAt(null);
    setMentionActiveIdx(0);
    setDraftStorageWarning(false);
    abortActiveAssist();
    updateAssistUndoState(null);
    isComposingRef.current = false;
    mentionKeyboardNavRef.current = false;
  }, [roomKey, worldEpoch, abortActiveAssist, updateAssistUndoState]);

  const assistDisabled =
    blockedSameRoom || submittingSend || (sending && !allowInterruptSend);

  useEffect(() => {
    if (blockedSameRoom) {
      abortActiveAssist();
      updateAssistUndoState(null);
    }
  }, [blockedSameRoom, abortActiveAssist, updateAssistUndoState]);

  useEffect(() => {
    if (assistDisabled && assistAbortRef.current) {
      abortActiveAssist();
    }
  }, [assistDisabled, abortActiveAssist]);

  // Persist full verbatim user draft in sessionStorage per roomKey (never .trim(), never silently truncate)
  useEffect(() => {
    if (!roomKey || draftState.roomKey !== roomKey) return;
    if (!draftState.text) {
      saveChatDraft(roomKey, '');
      setDraftStorageWarning(false);
      return;
    }
    const saved = saveChatDraft(roomKey, draftState.text);
    let hasSessionStorage = false;
    try {
      hasSessionStorage = typeof window !== 'undefined' && Boolean(window.sessionStorage);
    } catch {
      hasSessionStorage = false;
    }
    setDraftStorageWarning(!saved && hasSessionStorage);
  }, [roomKey, draftState]);

  const supportsFieldSizingRef = useRef<boolean | null>(null);
  const syncTextareaHeight = useCallback((el: HTMLTextAreaElement | null) => {
    if (!el) return;
    if (supportsFieldSizingRef.current === null) {
      supportsFieldSizingRef.current =
        typeof CSS !== 'undefined' &&
        typeof CSS.supports === 'function' &&
        CSS.supports('field-sizing', 'content');
    }
    if (supportsFieldSizingRef.current) return;
    el.style.height = 'auto';
    const nextH = Math.min(el.scrollHeight, AUTOGROW_FALLBACK_MAX_PX);
    el.style.height = `${nextH}px`;
    el.style.overflowY = el.scrollHeight > AUTOGROW_FALLBACK_MAX_PX ? 'auto' : 'hidden';
  }, []);

  useEffect(() => {
    syncTextareaHeight(textareaRef.current);
  }, [inputText, syncTextareaHeight, textareaRef]);

  const hasMentionCandidates = Boolean(mentionCandidates && mentionCandidates.length > 0);
  const activeMentionMatch = useMemo(() => {
    if (!hasMentionCandidates || caretPos === null) return null;
    return detectActiveMention(inputText, caretPos);
  }, [hasMentionCandidates, inputText, caretPos]);

  const filteredMentionCandidates = useMemo(() => {
    if (!activeMentionMatch || !mentionCandidates || mentionCandidates.length === 0) return [];
    return filterMentionCandidates(mentionCandidates, activeMentionMatch.query);
  }, [activeMentionMatch, mentionCandidates]);

  useEffect(() => {
    if (!activeMentionMatch || activeMentionMatch.startIndex !== dismissedMentionAt) {
      setDismissedMentionAt(null);
    }
  }, [activeMentionMatch, dismissedMentionAt]);

  useEffect(() => {
    setMentionActiveIdx(0);
  }, [activeMentionMatch?.startIndex, activeMentionMatch?.query]);

  const showMentionPicker = Boolean(
    activeMentionMatch &&
      filteredMentionCandidates.length > 0 &&
      dismissedMentionAt !== activeMentionMatch.startIndex,
  );
  const safeMentionActiveIdx =
    filteredMentionCandidates.length > 0
      ? Math.min(mentionActiveIdx, filteredMentionCandidates.length - 1)
      : 0;

  // Keep keyboard-selected mention candidate visible inside the scrollable listbox
  useEffect(() => {
    if (!showMentionPicker || !mentionKeyboardNavRef.current) return;
    mentionKeyboardNavRef.current = false;
    const activeEl = mentionOptionRefs.current[safeMentionActiveIdx];
    activeEl?.scrollIntoView?.({ block: 'nearest' });
  }, [showMentionPicker, safeMentionActiveIdx]);

  // Dismiss mention picker when user taps/clicks outside the composer (iOS-safe, never races option clicks)
  useEffect(() => {
    if (!showMentionPicker || typeof document === 'undefined') return;
    const handleOutsidePointerDown = (evt: PointerEvent) => {
      const target = evt.target as Node | null;
      if (target && formRef.current?.contains(target)) return;
      setCaretPos(null);
    };
    document.addEventListener('pointerdown', handleOutsidePointerDown, true);
    return () => {
      document.removeEventListener('pointerdown', handleOutsidePointerDown, true);
    };
  }, [showMentionPicker]);

  const handleSelectMention = useCallback(
    (candidate: ChatMentionCandidate) => {
      if (!activeMentionMatch) return;
      const { nextText, nextCaret } = applyMentionSelection(
        inputText,
        activeMentionMatch,
        candidate.name,
      );
      applyUserDraftChange(nextText);
      setCaretPos(nextCaret);
      setDismissedMentionAt(null);
      setMentionActiveIdx(0);
      window.requestAnimationFrame(() => {
        const ta = textareaRef.current;
        if (!ta) return;
        ta.focus();
        try {
          ta.setSelectionRange(nextCaret, nextCaret);
        } catch {
          // ignore selection range errors on unsupported inputs
        }
      });
    },
    [activeMentionMatch, applyUserDraftChange, inputText, textareaRef],
  );

  const syncCaretFromTextarea = useCallback((el: HTMLTextAreaElement | null) => {
    if (!el) return;
    setCaretPos(typeof el.selectionStart === 'number' ? el.selectionStart : el.value.length);
  }, []);

  useImperativeHandle(
    composerHandleRef,
    () => ({
      getText: () => draftTextRef.current,
      setText: (next) => {
        applyUserDraftChange(next);
        setCaretPos(null);
      },
      appendMention: (name) => {
        const tag = `@${name}`;
        applyUserDraftChange((prev) => {
          if (prev.includes(tag)) return prev;
          if (!prev) return `${tag} `;
          return /\s$/.test(prev) ? `${prev}${tag} ` : `${prev} ${tag} `;
        });
        setCaretPos(null);
        setDismissedMentionAt(null);
        window.requestAnimationFrame(() => {
          const ta = textareaRef.current;
          if (!ta) return;
          ta.focus();
          try {
            const end = ta.value.length;
            ta.setSelectionRange(end, end);
          } catch {
            // ignore selection range errors
          }
        });
      },
      focus: () => {
        textareaRef.current?.focus();
      },
      clear: () => {
        abortActiveAssist();
        updateAssistUndoState(null);
        setInputText('');
        setCaretPos(null);
        setDismissedMentionAt(null);
        if (roomKey) clearChatDraft(roomKey);
      },
    }),
    [abortActiveAssist, applyUserDraftChange, roomKey, setInputText, textareaRef, updateAssistUndoState],
  );

  const runAssist = useCallback(
    async (seedDraft: string) => {
      if (!onAssistDraft || assistDisabled) return;
      assistAbortRef.current?.abort();
      const controller = new AbortController();
      assistAbortRef.current = controller;
      const reqSeq = ++assistRequestSeqRef.current;
      const originRoomKey = activeRoomKeyRef.current;
      const originWorldEpoch = activeWorldEpochRef.current;
      const expectedDraftAtStart = draftTextRef.current;
      assistExpectedDraftRef.current = expectedDraftAtStart;

      setAssisting(true);
      try {
        const res = await onAssistDraft({
          draft: seedDraft,
          signal: controller.signal,
        });
        if (
          !mountedRef.current ||
          controller.signal.aborted ||
          assistRequestSeqRef.current !== reqSeq ||
          activeRoomKeyRef.current !== originRoomKey ||
          activeWorldEpochRef.current !== originWorldEpoch ||
          draftTextRef.current !== expectedDraftAtStart
        ) {
          return;
        }
        const nextText = typeof res?.text === 'string' ? res.text : '';
        if (!nextText.trim()) {
          return;
        }
        const resolvedMode: 'compose' | 'expand' =
          res?.mode === 'expand' || res?.mode === 'compose'
            ? res.mode
            : seedDraft.trim()
              ? 'expand'
              : 'compose';
        updateAssistUndoState({
          originalDraft: seedDraft,
          mode: resolvedMode,
          generatedText: nextText,
        });
        setInputText(nextText);
        setCaretPos(null);
        setDismissedMentionAt(null);
        if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
          window.requestAnimationFrame(() => {
            const ta = textareaRef.current;
            if (
              !ta ||
              !mountedRef.current ||
              activeRoomKeyRef.current !== originRoomKey ||
              activeWorldEpochRef.current !== originWorldEpoch
            ) {
              return;
            }
            syncTextareaHeight(ta);
            ta.focus();
            try {
              const end = ta.value.length;
              ta.setSelectionRange(end, end);
            } catch {
              // ignore selection range errors on unsupported inputs
            }
          });
        }
      } catch (err) {
        if (
          !controller.signal.aborted &&
          !(err instanceof DOMException && err.name === 'AbortError') &&
          !(err instanceof Error && err.name === 'AbortError')
        ) {
          console.warn('[ChatComposer] onAssistDraft failed:', err);
        }
      } finally {
        if (mountedRef.current && assistRequestSeqRef.current === reqSeq) {
          if (assistAbortRef.current === controller) {
            assistAbortRef.current = null;
          }
          assistExpectedDraftRef.current = null;
          setAssisting(false);
        }
      }
    },
    [assistDisabled, onAssistDraft, setInputText, syncTextareaHeight, textareaRef, updateAssistUndoState],
  );

  const handleAssistButtonClick = useCallback(() => {
    if (assisting) {
      abortActiveAssist();
      return;
    }
    void runAssist(draftTextRef.current);
  }, [abortActiveAssist, assisting, runAssist]);

  const handleUndoAssist = useCallback(() => {
    if (!assistUndoState) return;
    abortActiveAssist();
    const restored = assistUndoState.originalDraft;
    setInputText(restored);
    updateAssistUndoState(null);
    setCaretPos(null);
    setDismissedMentionAt(null);
    if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
      window.requestAnimationFrame(() => {
        const ta = textareaRef.current;
        if (!ta) return;
        syncTextareaHeight(ta);
        ta.focus();
        try {
          const end = ta.value.length;
          ta.setSelectionRange(end, end);
        } catch {
          // ignore selection range errors
        }
      });
    }
  }, [abortActiveAssist, assistUndoState, setInputText, syncTextareaHeight, textareaRef, updateAssistUndoState]);

  const hasDraftContent = Boolean(inputText.trim()) || pendingAttachments.length > 0;
  const isInterruptSend = sending && allowInterruptSend;
  const canSend =
    !blockedSameRoom &&
    !submittingSend &&
    (!sending || allowInterruptSend) &&
    uploadingCount === 0 &&
    hasDraftContent;
  const showStopButton = sending && (!allowInterruptSend || !hasDraftContent);

  const triggerSend = useCallback(() => {
    if (!canSend) return;
    const raw = inputText;
    const accepted = onSendText(raw);
    if (accepted === false) return;
    abortActiveAssist();
    updateAssistUndoState(null);
    setInputText('');
    setCaretPos(null);
    setDismissedMentionAt(null);
    if (roomKey) clearChatDraft(roomKey);
  }, [abortActiveAssist, canSend, inputText, onSendText, roomKey, setInputText, updateAssistUndoState]);

  const handleFormSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    triggerSend();
  };

  const handleFormBlur = (e: FocusEvent<HTMLFormElement>) => {
    const nextTarget = e.relatedTarget as Node | null;
    // Ignore null relatedTarget (common on iOS touch tap) so option click is never cancelled before firing;
    // outside pointer taps are handled cleanly by the document pointerdown listener above.
    if (!nextTarget || formRef.current?.contains(nextTarget)) return;
    setCaretPos(null);
  };

  const isImeComposingEvent = (e: KeyboardEvent<HTMLTextAreaElement>): boolean =>
    Boolean(
      e.nativeEvent.isComposing ||
        isComposingRef.current ||
        e.keyCode === 229 ||
        (lastCompositionEndAtRef.current !== null &&
          Math.abs(e.timeStamp - lastCompositionEndAtRef.current) < 50),
    );

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // IME safety: never intercept picker navigation, Esc, Tab, or Enter while composing
    if (isImeComposingEvent(e)) {
      return;
    }

    if (showMentionPicker && activeMentionMatch) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        mentionKeyboardNavRef.current = true;
        setMentionActiveIdx((i) => (i + 1) % filteredMentionCandidates.length);
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        mentionKeyboardNavRef.current = true;
        setMentionActiveIdx(
          (i) => (i - 1 + filteredMentionCandidates.length) % filteredMentionCandidates.length,
        );
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        setDismissedMentionAt(activeMentionMatch.startIndex);
        return;
      }
      if ((e.key === 'Enter' && !e.shiftKey) || e.key === 'Tab') {
        const chosen = filteredMentionCandidates[safeMentionActiveIdx];
        if (chosen) {
          e.preventDefault();
          handleSelectMention(chosen);
          return;
        }
      }
    }

    if (e.key === 'Escape' && replyTarget) {
      e.preventDefault();
      onCancelReply();
      return;
    }
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (canSend) triggerSend();
    }
  };

  const handleFilesWithCompression = useCallback(
    async (files: FileList | File[]) => {
      const originRoomKey = activeRoomKeyRef.current;
      const compressed = await compressImageFilesForUpload(files);
      if (!mountedRef.current || activeRoomKeyRef.current !== originRoomKey) {
        return;
      }
      if (compressed.length > 0) {
        onUploadFiles(compressed);
      }
    },
    [onUploadFiles],
  );

  const handlePaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const images: File[] = [];
    for (const item of Array.from(items)) {
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const f = item.getAsFile();
        if (f) images.push(f);
      }
    }
    if (images.length > 0) {
      e.preventDefault();
      void handleFilesWithCompression(images);
    }
  };

  if (blockedSameRoom) {
    return (
      <div
        data-testid="phone-same-room-guard"
        className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4 rounded-2xl bg-[#FAF7F2] border border-[#E5DBC9]"
      >
        <div className="flex items-start gap-2.5 min-w-0">
          <MapPin className="w-4 h-4 text-[#5E836D] shrink-0 mt-0.5" aria-hidden="true" />
          <div className="text-xs sm:text-sm text-[#2C2520]">
            <div className="font-medium">
              {isGroup
                ? '大家此刻都在你身边'
                : `${dmCharName ?? '她'}就在你身边（${dmCharRoomName || '当前房间'}）`}
            </div>
            <p className="text-xs text-[#6E6259] mt-0.5">
              同处一室时禁止手机发消息，直接去房间里面对面聊吧。
            </p>
          </div>
        </div>
        {guardTargetRoomId && (
          <button
            type="button"
            data-testid="phone-guard-goto-room"
            onClick={() => onGotoGuardRoom(guardTargetRoomId)}
            className={`inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium shrink-0 cursor-pointer ${FOCUS_RING}`}
          >
            <span>去房间当面聊</span>
            <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        )}
      </div>
    );
  }

  const replySenderName = replyTarget
    ? replyTarget.sender_name?.trim() || (replyTarget.sender_type === 'user' ? '你' : replyTarget.sender_id || '消息')
    : '';

  const hasDraftText = inputText.trim().length > 0;
  const presetHintSuffix = assistPresetLabel?.trim()
    ? `（风格：${assistPresetLabel.trim()}）`
    : '';
  const assistAriaLabel = assisting
    ? '取消 AI 帮写'
    : hasDraftText
      ? 'AI 扩写润色当前草稿'
      : 'AI 帮写回复';
  const assistTitle = assisting
    ? '点击取消 AI 帮写'
    : hasDraftText
      ? `AI 扩写润色当前草稿${presetHintSuffix}`
      : `AI 帮写回复${presetHintSuffix}`;

  return (
    <form ref={formRef} onSubmit={handleFormSubmit} onBlur={handleFormBlur} className="relative space-y-2.5">
      {/* Warm-paper @-mention candidate picker (only when in-room / group candidates match) */}
      {showMentionPicker && (
        <div
          id={mentionListboxId}
          role="listbox"
          aria-label="选择要提及的角色"
          data-testid="chat-mention-picker"
          className="absolute bottom-full left-0 right-0 mb-2 z-30 rounded-2xl bg-[#FFFDFA] border border-[#E6DCD0] shadow-[0_12px_30px_rgba(44,37,32,0.14)] p-1.5 max-h-52 overflow-y-auto tide-thin-scrollbar"
        >
          <div className="flex items-center justify-between gap-2 px-2.5 py-1 text-[10.5px] text-[#948577]">
            <span>提及角色</span>
            <span className="hidden sm:inline">↑↓ 选择 · Enter / Tab 插入 · Esc 关闭</span>
          </div>
          <div className="space-y-0.5">
            {filteredMentionCandidates.map((cand, idx) => {
              const isActive = idx === safeMentionActiveIdx;
              const isAsleep = cand.sleep_state === 'asleep';
              const aliasPreview =
                Array.isArray(cand.aliases) && cand.aliases.length > 0
                  ? cand.aliases.slice(0, 2).join(' / ')
                  : '';
              return (
                <button
                  key={cand.id}
                  ref={(el) => {
                    mentionOptionRefs.current[idx] = el;
                  }}
                  id={`${mentionListboxId}-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={isActive}
                  data-testid={`chat-mention-option-${cand.id}`}
                  onMouseDown={(e) => {
                    e.preventDefault();
                  }}
                  onPointerDown={(e) => {
                    if (e.pointerType !== 'touch') e.preventDefault();
                  }}
                  onMouseEnter={() => {
                    mentionKeyboardNavRef.current = false;
                    setMentionActiveIdx(idx);
                  }}
                  onClick={() => handleSelectMention(cand)}
                  className={`w-full flex items-center justify-between gap-2.5 min-h-[38px] px-2.5 py-1.5 rounded-xl text-left text-xs transition-colors cursor-pointer ${FOCUS_RING} ${
                    isActive
                      ? 'bg-[#FCEEE8] text-[#8F3F24] font-semibold'
                      : 'text-[#3A312B] hover:bg-[#F5EFE6]'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <StorybookAvatar
                      char={{
                        id: cand.id,
                        name: cand.name,
                        avatar_url: cand.avatar_url ?? null,
                        sleep_state: cand.sleep_state ?? 'awake',
                      }}
                      size={22}
                      showMoodDot={false}
                    />
                    <span className="truncate font-medium">@{cand.name}</span>
                    {aliasPreview && (
                      <span className="text-[11px] text-[#9A8B7E] truncate font-normal">
                        ({aliasPreview})
                      </span>
                    )}
                  </span>
                  {isAsleep && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-[#EEF2F7] text-[#3F5872] border border-[#D3DFEC] shrink-0 font-normal">
                      休息中
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Reply quote preview bar (above pending attachments) */}
      {replyTarget && (
        <div
          data-testid="reply-preview-bar"
          className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E6D9C9] border-l-2 border-l-[#C86D4E] text-xs"
        >
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <CornerUpLeft className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <div className="flex items-baseline gap-1.5 min-w-0 flex-1">
              <span className="font-semibold text-[#534A43] shrink-0">回复 {replySenderName}</span>
              <span className="text-[#7D7066] truncate min-w-0">{formatReplyPreviewText(replyTarget)}</span>
            </div>
          </div>
          <button
            type="button"
            data-testid="reply-preview-cancel"
            onClick={onCancelReply}
            aria-label="取消引用"
            title="取消引用（Esc）"
            className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1 rounded-lg text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#EFE8DC] shrink-0 transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Non-destructive AI assist undo / retry bar (below replyTarget, above input row) */}
      {assistUndoState && (
        <div
          role="status"
          aria-live="polite"
          data-testid="chat-assist-bar"
          className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#FCEEE8] border border-[#E8BFA9] text-xs"
        >
          <div className="flex items-center gap-1.5 min-w-0 text-[#8F3F24]">
            <Wand2 className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span className="font-medium shrink-0">
              {assistUndoState.mode === 'expand' ? 'AI 已扩写草稿' : 'AI 已帮写回复'}
            </span>
            {assistPresetLabel?.trim() && (
              <span className="text-[11px] text-[#6E6259] truncate max-w-[140px] sm:max-w-[200px]">
                · {assistPresetLabel.trim()}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            {onAssistDraft && (
              <button
                type="button"
                data-testid="chat-assist-retry"
                disabled={assisting || assistDisabled}
                onClick={() => void runAssist(assistUndoState.originalDraft)}
                className={`inline-flex items-center gap-1 min-h-7 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#EFE8DC] border border-[#E8E0D5] text-[#534A43] hover:text-[#B35B3D] disabled:opacity-50 text-[11px] font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <RefreshCw
                  className={`w-3 h-3 shrink-0 ${assisting ? 'motion-safe:animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span>换一条</span>
              </button>
            )}
            <button
              type="button"
              data-testid="chat-assist-undo"
              disabled={assisting}
              onClick={handleUndoAssist}
              className={`inline-flex items-center gap-1 min-h-7 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#EFE8DC] border border-[#E8E0D5] text-[#534A43] hover:text-[#2C2520] disabled:opacity-50 text-[11px] font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
            >
              <RotateCcw className="w-3 h-3 shrink-0" aria-hidden="true" />
              <span>撤销</span>
            </button>
            <button
              type="button"
              data-testid="chat-assist-dismiss"
              onClick={() => {
                if (assisting) abortActiveAssist();
                updateAssistUndoState(null);
              }}
              aria-label="关闭 AI 帮写提示条"
              title="收起提示条（保留当前文本）"
              className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1 rounded-lg text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#EFE8DC] shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {/* Pending image previews with Lightbox click preview & 24x24px remove hit target */}
      {pendingAttachments.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {pendingAttachments.map((att) => {
            const thumbUrl = buildApiUrl(att.url || `/api/chat/uploads/${att.id}`);
            const altText = att.filename || '待发送图片';
            return (
              <div
                key={att.id}
                data-testid="pending-attachment-chip"
                className="relative group rounded-xl overflow-hidden border border-[#E8E0D5] bg-[#FAF7F2]"
              >
                <button
                  type="button"
                  data-testid="pending-attachment-preview"
                  onClick={() =>
                    onPreviewAttachment?.({
                      src: thumbUrl,
                      alt: altText,
                      caption: att.filename || '待发送图片预览',
                    })
                  }
                  aria-label={`预览待发送图片 ${altText}`}
                  className={`block cursor-zoom-in ${FOCUS_RING}`}
                >
                  <img
                    src={thumbUrl}
                    alt={altText}
                    loading="lazy"
                    decoding="async"
                    className="w-16 h-16 object-cover group-hover:opacity-90 transition-opacity"
                  />
                </button>
                <button
                  type="button"
                  onClick={() => onRemovePendingAttachment(att.id)}
                  aria-label={`移除图片 ${altText}`}
                  title="移除图片"
                  className="absolute top-0.5 right-0.5 w-6 h-6 min-w-6 min-h-6 rounded-full bg-black/65 hover:bg-black/80 text-white flex items-center justify-center cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-white"
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      {draftStorageWarning && (
        <p
          role="status"
          data-testid="chat-draft-storage-warning"
          className="px-3 py-1.5 rounded-xl bg-[#FDF6E9] border border-[#EBD5B0] text-[11px] text-[#7D4F16]"
        >
          当前草稿超出了浏览器会话缓存空间，切换页面前建议先发送或复制保存。
        </p>
      )}

      <div className="flex items-end gap-2">
        <input
          ref={fileInputRef}
          data-testid="chat-upload"
          type="file"
          accept="image/*"
          multiple
          aria-label="选择上传图片"
          className="hidden"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              const picked = Array.from(e.target.files);
              e.target.value = '';
              void handleFilesWithCompression(picked);
            }
          }}
        />
        <button
          type="button"
          data-testid="chat-upload-btn"
          disabled={submittingSend || (sending && !allowInterruptSend)}
          onClick={() => fileInputRef.current?.click()}
          aria-label="上传图片"
          title="上传图片（大图自动压缩，支持粘贴或拖拽）"
          className={`w-[42px] h-[42px] inline-flex items-center justify-center rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D] disabled:opacity-50 shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
        >
          {uploadingCount > 0 ? (
            <Loader2 className="w-5 h-5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
          ) : (
            <ImagePlus className="w-5 h-5" aria-hidden="true" />
          )}
        </button>

        <label htmlFor={inputId} className="visually-hidden">
          {mode === 'in_person' ? '输入当面聊消息' : '输入手机消息'}
        </label>
        <textarea
          id={inputId}
          ref={textareaRef}
          name="chat_message"
          data-testid="chat-input"
          rows={1}
          enterKeyHint="send"
          aria-autocomplete={hasMentionCandidates ? 'list' : undefined}
          aria-expanded={showMentionPicker ? true : undefined}
          aria-controls={showMentionPicker ? mentionListboxId : undefined}
          aria-activedescendant={
            showMentionPicker ? `${mentionListboxId}-opt-${safeMentionActiveIdx}` : undefined
          }
          value={inputText}
          onChange={(e) => {
            applyUserDraftChange(e.target.value);
            syncCaretFromTextarea(e.currentTarget);
          }}
          onClick={(e) => syncCaretFromTextarea(e.currentTarget)}
          onKeyUp={(e) => {
            if (
              e.key === 'ArrowLeft' ||
              e.key === 'ArrowRight' ||
              e.key === 'Home' ||
              e.key === 'End' ||
              e.key === 'Backspace' ||
              e.key === 'Delete'
            ) {
              syncCaretFromTextarea(e.currentTarget);
            }
          }}
          onInput={(e) => syncTextareaHeight(e.currentTarget)}
          onCompositionStart={() => {
            isComposingRef.current = true;
          }}
          onCompositionEnd={(e) => {
            isComposingRef.current = false;
            lastCompositionEndAtRef.current = e.timeStamp;
            syncCaretFromTextarea(e.currentTarget);
          }}
          onBlur={() => {
            isComposingRef.current = false;
          }}
          onKeyDown={handleTextareaKeyDown}
          onPaste={handlePaste}
          placeholder="说点什么…"
          className={`tide-autogrow-textarea flex-1 min-w-0 w-full resize-none max-h-[8.5rem] px-3.5 py-2 sm:py-2.5 rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] text-base sm:text-sm text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white motion-safe:transition-colors ${FOCUS_RING}`}
        />

        {onAssistDraft && (
          <button
            type="button"
            data-testid="chat-assist-btn"
            data-assisting={assisting ? 'true' : undefined}
            disabled={assistDisabled}
            aria-busy={assisting || undefined}
            aria-label={assistAriaLabel}
            title={assistTitle}
            onClick={handleAssistButtonClick}
            className={`w-[42px] h-[42px] inline-flex items-center justify-center rounded-xl border disabled:opacity-50 shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
              assisting
                ? 'bg-[#FCEEE8] hover:bg-[#F7DFD3] border-[#E8BFA9] text-[#B35B3D]'
                : 'bg-[#FAF7F2] hover:bg-[#FCEEE8] border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D]'
            }`}
          >
            {assisting ? (
              <Loader2 className="w-5 h-5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
            ) : (
              <Wand2 className="w-5 h-5" aria-hidden="true" />
            )}
          </button>
        )}

        {showStopButton ? (
          <button
            type="button"
            data-testid="chat-stop"
            onClick={onStop}
            aria-label="停止生成"
            title="停止生成"
            className={`w-[42px] h-[42px] inline-flex items-center justify-center rounded-xl bg-[#EFE8DC] hover:bg-[#E4DACB] text-[#2C2520] shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <Square className="w-5 h-5 fill-current" aria-hidden="true" />
          </button>
        ) : (
          <button
            type="submit"
            data-testid="chat-send"
            data-interrupt={isInterruptSend ? 'true' : undefined}
            disabled={!canSend}
            aria-busy={submittingSend || undefined}
            aria-label={isInterruptSend ? '插话发送' : '发送'}
            title={isInterruptSend ? '插话发送（中止当前剩余接力并直接发送）' : '发送消息'}
            className={`h-[42px] min-w-[42px] px-3 sm:px-4 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-45 text-white shrink-0 motion-safe:transition-colors inline-flex items-center justify-center gap-1.5 text-xs font-medium cursor-pointer ${FOCUS_RING}`}
          >
            {submittingSend ? (
              <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <Send className="w-4 h-4" aria-hidden="true" />
            )}
            <span className="hidden sm:inline">{isInterruptSend ? '插话' : '发送'}</span>
          </button>
        )}
      </div>
    </form>
  );
}

export const ChatComposer = memo(ChatComposerImpl);
