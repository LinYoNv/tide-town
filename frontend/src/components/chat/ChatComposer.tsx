import {
  memo,
  useCallback,
  useEffect,
  useId,
  useImperativeHandle,
  useRef,
  useState,
  type ClipboardEvent,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
} from 'react';
import {
  ArrowRight, CornerUpLeft, ImagePlus, Loader2, MapPin, Send, Square, X,
} from 'lucide-react';
import { buildApiUrl } from '../../lib/api';
import type { ChatAttachment, MessageReplyTo } from '../../lib/types';

export interface ChatComposerHandle {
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

export interface ChatComposerProps {
  mode: 'in_person' | 'phone';
  isGroup: boolean;
  dmCharName?: string;
  dmCharRoomName?: string | null;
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
  onUploadFiles: (files: FileList | File[]) => void;
  onSendText: (text: string) => void;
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
    mode, isGroup, dmCharName, dmCharRoomName, blockedSameRoom, guardTargetRoomId,
    onGotoGuardRoom, replyTarget, onCancelReply, pendingAttachments,
    onRemovePendingAttachment, onPreviewAttachment, uploadingCount, sending,
    allowInterruptSend = false, submittingSend = false,
    onUploadFiles, onSendText, onStop, fileInputRef, textareaRef, composerHandleRef,
  } = props;

  const inputId = useId();
  const [inputText, setInputText] = useState('');
  const lastCompositionEndAtRef = useRef<number | null>(null);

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

  useImperativeHandle(
    composerHandleRef,
    () => ({
      setText: (next) => {
        setInputText((prev) => (typeof next === 'function' ? next(prev) : next));
      },
      appendMention: (name) => {
        const tag = `@${name}`;
        setInputText((prev) =>
          prev.includes(tag) ? prev : prev ? `${prev} ${tag} ` : `${tag} `,
        );
        window.requestAnimationFrame(() => {
          textareaRef.current?.focus();
        });
      },
      focus: () => {
        textareaRef.current?.focus();
      },
      clear: () => {
        setInputText('');
      },
    }),
    [textareaRef],
  );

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
    setInputText('');
    onSendText(raw);
  }, [canSend, inputText, onSendText]);

  const handleFormSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    triggerSend();
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Escape' && replyTarget) {
      e.preventDefault();
      onCancelReply();
      return;
    }
    if (e.key === 'Enter' && !e.shiftKey) {
      // IME safety: never submit while composing, on Safari keyCode 229, or within 50ms of compositionend
      if (
        e.nativeEvent.isComposing ||
        e.keyCode === 229 ||
        (lastCompositionEndAtRef.current !== null &&
          Math.abs(e.timeStamp - lastCompositionEndAtRef.current) < 50)
      ) {
        return;
      }
      e.preventDefault();
      if (canSend) triggerSend();
    }
  };

  const handleFilesWithCompression = useCallback(
    async (files: FileList | File[]) => {
      const compressed = await compressImageFilesForUpload(files);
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

  return (
    <form onSubmit={handleFormSubmit} className="space-y-2.5">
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
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          onInput={(e) => syncTextareaHeight(e.currentTarget)}
          onCompositionEnd={(e) => {
            lastCompositionEndAtRef.current = e.timeStamp;
          }}
          onKeyDown={handleTextareaKeyDown}
          onPaste={handlePaste}
          placeholder="说点什么…"
          className={`tide-autogrow-textarea flex-1 min-w-0 w-full resize-none max-h-[8.5rem] px-3.5 py-2 sm:py-2.5 rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] text-base sm:text-sm text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white motion-safe:transition-colors ${FOCUS_RING}`}
        />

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
