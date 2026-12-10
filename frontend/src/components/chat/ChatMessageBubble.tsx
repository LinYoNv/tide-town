import { memo, useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import {
  AlertTriangle, Check, ChevronDown, ChevronUp, Copy, CornerUpLeft, Eye, Loader2, Palette, RotateCcw, Sparkles, Star, Undo2,
} from 'lucide-react';
import { AudioBubble } from '../AudioBubble';
import { buildApiUrl } from '../../lib/api';
import type { TtsSynthesizeResponse } from '../../lib/m4Api';
import type { ChatAttachment, MessageReplyTo, TimelineMessage } from '../../lib/types';
import { useAppStore } from '../../stores/appStore';

export type GenerateImageRequestMode = 'auto' | 'scene' | 'selfie';

export interface AudioAssetReadyMeta {
  durationMs?: number | null;
  usedDefaultVoice?: boolean;
}

export interface ChatMessageLightboxPayload {
  src: string;
  alt?: string;
  caption?: string;
}

export interface ChatMessageBubbleProps {
  msg: TimelineMessage;
  senderName: string;
  isThoughtOpen: boolean;
  onToggleThought: (msgId: number) => void;
  generatingMode?: GenerateImageRequestMode;
  isHighlighted: boolean;
  isBookmarked?: boolean;
  bookmarkBusy?: boolean;
  audioPlaySignal?: number;
  sending: boolean;
  busyMsgId: number | null;
  rowRef?: (el: HTMLDivElement | null) => void;
  onRegisterRow?: (msgId: number, el: HTMLDivElement | null) => void;
  onOpenLightbox: (payload: ChatMessageLightboxPayload) => void;
  onAudioAssetReady: (messageId: number, assetId: string, meta?: AudioAssetReadyMeta) => void;
  onAudioEnded?: (messageId: number) => void;
  onGenerateImage: (msg: TimelineMessage, mode: GenerateImageRequestMode) => void;
  onReply: (msg: TimelineMessage) => void;
  onToggleBookmark?: (msg: TimelineMessage) => void;
  onInspectPrompt: (traceId?: string | null) => void;
  onRegenerate: (msg: TimelineMessage) => void;
  onRecall: (msg: TimelineMessage) => void;
  onJumpToMessage: (targetMessageId: number) => void;
  curatedBadgesNode?: ReactNode;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const FOCUS_RING_INSET =
  'focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#C86D4E]';
const ACTION_BTN = `inline-flex items-center gap-1 min-h-[28px] px-1.5 py-0.5 text-[11px] text-[#8E8176] hover:text-[#C86D4E] hover:bg-[#F4EFE6]/80 disabled:opacity-40 transition-colors cursor-pointer rounded-md ${FOCUS_RING}`;
const GEN_MODE_BTN = `inline-flex items-center min-h-[28px] px-2 py-0.5 text-[10px] font-medium transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer ${FOCUS_RING_INSET}`;
const HIGHLIGHT_CLS =
  'ring-2 ring-[#C86D4E]/75 ring-offset-2 ring-offset-[#FAF7F2] bg-[#FCEEE8]/60 rounded-2xl px-1.5 py-1 -mx-1.5 -my-1 motion-safe:animate-[pulse_0.8s_ease-in-out_2]';

const GEN_MODE_OPTIONS = [
  { mode: 'selfie' as const, label: '自拍', testId: 'msg-gen-selfie', title: '指定生成角色自拍', aria: '生成自拍' },
  { mode: 'scene' as const, label: '场景画', testId: 'msg-gen-scene', title: '指定生成场景画', aria: '生成场景画' },
];

const VOICE_EMOTION_TAG_RE = /(?<![A-Za-z0-9_])\[[A-Za-z][A-Za-z0-9 _-]{0,46}[A-Za-z0-9]\]/g;

function formatVoiceTranscriptForDisplay(text: string): string {
  if (!text) return '';
  const cleaned = text
    .replace(VOICE_EMOTION_TAG_RE, '')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/[ \t]*\n[ \t]*/g, '\n')
    .trim();
  return cleaned || text.trim();
}

function formatTime(iso: string): string {
  if (!iso) return '';
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? ''
    : d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
}

function isGeneratedChatAttachment(att: ChatAttachment): boolean {
  return att.source === 'generated' || att.mode === 'selfie' || att.mode === 'scene';
}

function getGeneratedImageModeMeta(mode?: string): { label: string } | null {
  if (mode === 'selfie') return { label: '自拍' };
  if (mode === 'scene') return { label: '场景画' };
  return null;
}

function buildGeneratedImageLightboxCaption(att: ChatAttachment): string | undefined {
  const base = (att.image_prompt || att.filename || '').trim();
  if (att.char_reference_degraded === true) {
    const reason = att.char_reference_degrade_reason?.trim();
    const notice = reason ? `参考图未生效·已降级（${reason}）` : '参考图未生效·已降级';
    return base ? `${notice}\n${base}` : notice;
  }
  return base || undefined;
}

function formatQuoteSummary(replyTo: MessageReplyTo): string {
  const excerpt = replyTo.excerpt?.trim() || '';
  const hasImg = Boolean(replyTo.has_attachments || (replyTo.attachment_count ?? 0) > 0);
  if (excerpt && hasImg) return `${excerpt} [图片]`;
  return excerpt || (hasImg ? '[图片]' : '（空消息）');
}

function getGeneratingLabel(mode: GenerateImageRequestMode): { loadingText: string; badge: string } {
  if (mode === 'selfie') return { loadingText: '正在拍自拍…', badge: '自拍' };
  if (mode === 'scene') return { loadingText: '正在绘制当前场景图…', badge: '场景画' };
  return { loadingText: '正在智能构图绘图…', badge: '智能生图' };
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  if (
    typeof navigator !== 'undefined' &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback to execCommand below (e.g. non-HTTPS HTTP LAN / NAT context)
    }
  }
  if (typeof document === 'undefined') return false;
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.top = '-9999px';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    ta.setSelectionRange(0, text.length);
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function ChatMessageBubbleImpl(props: ChatMessageBubbleProps) {
  const {
    msg, senderName, isThoughtOpen, onToggleThought, generatingMode, isHighlighted,
    isBookmarked, bookmarkBusy = false, audioPlaySignal = 0, sending, busyMsgId,
    rowRef, onRegisterRow, onOpenLightbox, onAudioAssetReady, onAudioEnded,
    onGenerateImage, onReply, onToggleBookmark, onInspectPrompt, onRegenerate,
    onRecall, onJumpToMessage, curatedBadgesNode,
  } = props;

  const [copied, setCopied] = useState(false);
  const [showVoiceTranscript, setShowVoiceTranscript] = useState(true);
  const [showMixedVoiceTranscript, setShowMixedVoiceTranscript] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleRowRef = useCallback(
    (el: HTMLDivElement | null) => {
      rowRef?.(el);
      onRegisterRow?.(msg.id, el);
    },
    [msg.id, onRegisterRow, rowRef],
  );

  const handleAudioAssetReady = useCallback(
    (asset: TtsSynthesizeResponse) => {
      if (asset.asset_id) {
        onAudioAssetReady(msg.id, asset.asset_id, {
          durationMs: asset.duration_ms ?? null,
          usedDefaultVoice: asset.used_default_voice,
        });
      }
    },
    [msg.id, onAudioAssetReady],
  );

  const handleAudioEnded = useCallback(() => {
    onAudioEnded?.(msg.id);
  }, [msg.id, onAudioEnded]);

  const handleCopy = useCallback(async () => {
    const content = msg.content ?? '';
    if (!content) {
      useAppStore.getState().pushToast({ type: 'info', message: '该消息没有可复制的文字' });
      return;
    }
    const ok = await copyTextToClipboard(content);
    if (ok) {
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false);
        copyTimerRef.current = null;
      }, 1600);
      useAppStore.getState().pushToast({ type: 'success', message: '已复制消息内容' });
    } else {
      useAppStore.getState().pushToast({ type: 'error', message: '复制失败，请手动选中复制' });
    }
  }, [msg.content]);

  const highlightCls = isHighlighted ? HIGHLIGHT_CLS : '';

  if (msg.sender_type === 'system_event') {
    return (
      <div
        ref={handleRowRef}
        data-testid="chat-msg-system"
        data-message-id={msg.id}
        data-sender-id={msg.sender_id}
        data-highlighted={isHighlighted ? 'true' : 'false'}
        className={`tide-cv-item flex justify-center min-w-0 transition-all duration-300 ${highlightCls}`}
      >
        <div className="inline-flex flex-wrap items-center justify-center gap-1.5 max-w-[92%] sm:max-w-[80%] px-3.5 py-1.5 rounded-full bg-[#F4EFE6] border border-[#E6DAC9] text-xs text-[#6E6259] text-center">
          <span className="break-words">{msg.content}</span>
          {msg.created_at && (
            <span className="text-[10px] text-[#9C8F84] shrink-0">{formatTime(msg.created_at)}</span>
          )}
        </div>
      </div>
    );
  }

  const isUser = msg.sender_type === 'user';
  const isPersistedCharacterMsg = !isUser && !msg._streaming && msg.id > 0;
  const isVoiceOnly = isPersistedCharacterMsg && msg.metadata?.voice_only === true;
  const rawVoiceText =
    typeof msg.metadata?.voice_text === 'string' ? msg.metadata.voice_text.trim() : '';
  const audioSpeakText = rawVoiceText || msg.content;
  const voiceOnlyTranscript = isVoiceOnly
    ? msg.content || formatVoiceTranscriptForDisplay(rawVoiceText)
    : '';
  const mixedVoiceTranscript =
    isPersistedCharacterMsg && !isVoiceOnly && rawVoiceText
      ? formatVoiceTranscriptForDisplay(rawVoiceText)
      : '';
  const audioTargetSec =
    msg.audio_target_sec ??
    (typeof msg.metadata?.voice_target_sec === 'number' && Number.isFinite(msg.metadata.voice_target_sec)
      ? msg.metadata.voice_target_sec
      : null);
  const bookmarked = isBookmarked ?? Boolean(msg.bookmarked);
  const msgAttachments = msg.attachments ?? [];
  const inlineAttachments = msgAttachments.filter((att) => isUser || !isGeneratedChatAttachment(att));
  const generatedAttachments = !isUser ? msgAttachments.filter(isGeneratedChatAttachment) : [];
  const activeGeneratingMode = isPersistedCharacterMsg ? generatingMode : undefined;
  const generatingMeta = activeGeneratingMode ? getGeneratingLabel(activeGeneratingMode) : null;
  const isImageGenDisabled = Boolean(activeGeneratingMode) || busyMsgId === msg.id;

  const replyTo = msg.reply_to ?? null;
  const replySenderName = replyTo
    ? replyTo.sender_name?.trim() || (replyTo.sender_type === 'user' ? '你' : replyTo.sender_id || '消息')
    : '';
  const replySummary = replyTo ? formatQuoteSummary(replyTo) : '';
  const hasBubbleBodyContent =
    isUser ||
    Boolean(msg._streaming) ||
    Boolean(msg.content) ||
    Boolean(replyTo) ||
    inlineAttachments.length > 0;
  const isTranscriptForcedOpen = Boolean(msg.audio_error && !msg.audio_asset_id);
  const isVoiceTranscriptExpanded = showVoiceTranscript || isTranscriptForcedOpen;
  const isMixedTranscriptExpanded = showMixedVoiceTranscript || isTranscriptForcedOpen;

  const quoteNode = replyTo
    ? replyTo.recalled ? (
        <div
          data-testid="msg-quote-block"
          className={`mb-2 rounded-lg px-2.5 py-1.5 text-xs border-l-2 select-none ${
            isUser ? 'bg-white/10 border-white/40 text-white/70' : 'bg-[#F5F1EA] border-[#C9BEB2] text-[#9C8F84]'
          }`}
        >
          <span data-testid="msg-quote-recalled" className="italic">原消息已撤回</span>
        </div>
      ) : (
        <button
          type="button"
          data-testid="msg-quote-block"
          onClick={() => onJumpToMessage(replyTo.id)}
          aria-label={`跳转到被引用消息：${replySenderName}，${replySummary}`}
          className={`mb-2 block w-full text-left rounded-lg px-2.5 py-1.5 text-xs transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 ${
            isUser
              ? 'bg-white/15 hover:bg-white/25 border-l-2 border-white/60 text-white/90 focus-visible:outline-white'
              : 'bg-[#FAF7F2] hover:bg-[#F3ECE2] border-l-2 border-[#C86D4E] text-[#6B5A4D] focus-visible:outline-[#C86D4E]'
          }`}
        >
          <span className="flex items-center gap-1 min-w-0 font-semibold leading-tight">
            <CornerUpLeft className="w-3 h-3 shrink-0 opacity-80" aria-hidden="true" />
            <span className="truncate">{replySenderName}</span>
          </span>
          <span className="block mt-0.5 truncate opacity-90 leading-snug">{replySummary}</span>
        </button>
      )
    : null;

  const inlineAttachmentsNode =
    inlineAttachments.length > 0 ? (
      <div className="flex flex-wrap gap-2 mb-2">
        {inlineAttachments.map((att) => {
          const imgSrc = buildApiUrl(att.url || `/api/chat/uploads/${att.id}`);
          return (
            <button
              key={att.id}
              type="button"
              data-testid="msg-attachment-thumb"
              onClick={() => onOpenLightbox({ src: imgSrc, alt: att.filename || '图片', caption: att.image_prompt || att.filename })}
              className={`block rounded-xl overflow-hidden border border-black/10 hover:opacity-90 transition-opacity cursor-pointer ${FOCUS_RING}`}
            >
              <img
                src={imgSrc}
                alt={att.filename || '图片'}
                loading="lazy"
                decoding="async"
                className="max-h-48 max-w-[220px] object-cover"
              />
            </button>
          );
        })}
      </div>
    ) : null;

  const audioBubbleNode = isPersistedCharacterMsg ? (
    <AudioBubble
      messageId={msg.id}
      characterId={msg.sender_id}
      text={audioSpeakText}
      initialAudioAssetId={msg.audio_asset_id ?? null}
      initialDurationMs={msg.audio_duration_ms ?? null}
      generating={Boolean(msg.audio_generating)}
      targetSec={audioTargetSec}
      usedDefaultVoice={Boolean(msg.audio_used_default_voice)}
      externalError={msg.audio_error ?? null}
      compact={isVoiceOnly}
      externalPlaySignal={audioPlaySignal}
      onEnded={handleAudioEnded}
      onAssetReady={handleAudioAssetReady}
    />
  ) : null;

  return (
    <div
      ref={handleRowRef}
      data-testid={`chat-msg-${isUser ? 'user' : 'assistant'}`}
      data-message-id={msg.id}
      data-sender-id={msg.sender_id}
      data-streaming={msg._streaming ? 'true' : 'false'}
      data-highlighted={isHighlighted ? 'true' : 'false'}
      className={`tide-cv-item flex flex-col min-w-0 transition-all duration-300 ${isUser ? 'items-end' : 'items-start'} ${highlightCls}`}
    >
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 mb-1 px-1 text-[11px] text-[#9C8F84]">
        <span className="font-medium text-[#6E6259]">{senderName}</span>
        {msg.created_at && <span>{formatTime(msg.created_at)}</span>}
        {msg._streaming && <Loader2 aria-label="正在输入" className="w-3 h-3 motion-safe:animate-spin text-[#C86D4E]" />}
        {msg.is_proactive && (
          <span
            data-testid="msg-proactive-badge"
            className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-[#FCEEE8]/85 border border-[#F3DDD2] text-[#B35B3D] text-[10px] font-medium"
          >
            主动发来
          </span>
        )}
      </div>

      {/* Thought accordion for assistant messages */}
      {!isUser && msg.thought_content && (
        <div className="max-w-[88%] sm:max-w-[78%] mb-1.5">
          <button
            type="button"
            data-testid="msg-thought-toggle"
            aria-expanded={isThoughtOpen}
            onClick={() => onToggleThought(msg.id)}
            className={`inline-flex items-center gap-1.5 min-h-[28px] px-3 py-1 rounded-xl bg-[#F4EFE6] hover:bg-[#ECE4D8] border border-[#E5DBC9] text-[11px] text-[#7A6B5D] transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <Sparkles className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
            <span>内心戏</span>
            {isThoughtOpen ? <ChevronUp className="w-3 h-3" aria-hidden="true" /> : <ChevronDown className="w-3 h-3" aria-hidden="true" />}
          </button>
          {isThoughtOpen && (
            <div
              data-testid="msg-thought-content"
              className="mt-1.5 px-3.5 py-2.5 rounded-2xl bg-[#F6F1E9] border border-[#E8DFD1] text-xs text-[#6E6259] leading-relaxed whitespace-pre-wrap break-words italic"
            >
              {msg.thought_content}
            </div>
          )}
        </div>
      )}

      {/* Message bubble: voice-first card for voice_only replies, or standard text bubble */}
      {isVoiceOnly ? (
        <div
          data-testid="chat-msg-voice-only"
          className="max-w-[88%] sm:max-w-[78%] min-w-0 rounded-2xl rounded-tl-sm bg-white border border-[#E8E0D5] px-2.5 py-2 sm:px-3.5 sm:py-2.5 text-sm leading-relaxed break-words shadow-[0_1px_6px_rgba(44,37,32,0.04)]"
        >
          {quoteNode}
          {inlineAttachmentsNode}
          <div className="min-w-0 max-w-full">{audioBubbleNode}</div>
          {voiceOnlyTranscript && (
            <div className="mt-2 pt-2 border-t border-[#EFE7DC]">
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="text-[10px] font-medium text-[#6E6259]">语音文字</span>
                {!isTranscriptForcedOpen && (
                  <button
                    type="button"
                    data-testid="msg-voice-transcript-toggle"
                    aria-expanded={isVoiceTranscriptExpanded}
                    onClick={() => setShowVoiceTranscript((v) => !v)}
                    className={`inline-flex items-center gap-0.5 min-h-[28px] px-1.5 py-0.5 rounded-md text-[10px] text-[#6E6259] hover:text-[#C86D4E] hover:bg-[#F4EFE6]/80 transition-colors cursor-pointer ${FOCUS_RING}`}
                  >
                    <span>{isVoiceTranscriptExpanded ? '收起' : '展开'}</span>
                    {isVoiceTranscriptExpanded ? (
                      <ChevronUp className="w-3 h-3" aria-hidden="true" />
                    ) : (
                      <ChevronDown className="w-3 h-3" aria-hidden="true" />
                    )}
                  </button>
                )}
              </div>
              {isVoiceTranscriptExpanded && (
                <div
                  data-testid="msg-voice-transcript"
                  className="text-xs text-[#5E534A] leading-relaxed whitespace-pre-wrap break-words"
                >
                  {voiceOnlyTranscript}
                </div>
              )}
            </div>
          )}
        </div>
      ) : hasBubbleBodyContent ? (
        <div
          className={`max-w-[88%] sm:max-w-[78%] rounded-2xl px-4 py-3 text-sm leading-relaxed break-words shadow-[0_1px_6px_rgba(44,37,32,0.04)] ${
            isUser ? 'bg-[#C86D4E] text-white rounded-tr-sm' : 'bg-white border border-[#E8E0D5] text-[#2C2520] rounded-tl-sm'
          }`}
        >
          {quoteNode}
          {inlineAttachmentsNode}

          {/* Text content */}
          {msg.content ? (
            <div className="whitespace-pre-wrap">{msg.content}</div>
          ) : msg._streaming ? (
            <span className="inline-flex items-center gap-1.5 text-xs text-[#9C8F84]">
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
              思考中…
            </span>
          ) : null}
        </div>
      ) : null}

      {/* Generated character images (selfie / scene) & live loading placeholder */}
      {!isUser && (generatedAttachments.length > 0 || activeGeneratingMode) && (
        <div className="mt-2 flex flex-wrap items-start gap-2 max-w-[88%] sm:max-w-[78%]">
          {generatedAttachments.map((att) => {
            const imgSrc = buildApiUrl(att.url || `/api/chat/uploads/${att.id}`);
            const modeMeta = getGeneratedImageModeMeta(att.mode);
            const imgAlt = modeMeta ? `${senderName} · ${modeMeta.label}` : att.filename || '图片';
            const isCharRefDegraded = att.char_reference_degraded === true;
            const degradeReason = att.char_reference_degrade_reason?.trim() || undefined;
            const degradeTitle =
              degradeReason || '角色参考图未能生效，本次已自动降级为纯文生图';

            return (
              <figure
                key={att.id}
                className="m-0 flex flex-col items-start gap-1 max-w-[230px] sm:max-w-[260px] min-w-0"
              >
                <button
                  type="button"
                  data-testid="msg-attachment-thumb"
                  data-attachment-source={att.source || 'generated'}
                  data-attachment-mode={att.mode || undefined}
                  onClick={() =>
                    onOpenLightbox({
                      src: imgSrc,
                      alt: imgAlt,
                      caption: buildGeneratedImageLightboxCaption(att),
                    })
                  }
                  className={`relative group block max-w-full rounded-2xl overflow-hidden border border-[#E5DAC9] bg-[#FAF7F2] shadow-[0_2px_10px_rgba(44,37,32,0.06)] hover:border-[#D6B8A6] transition-all cursor-zoom-in ${FOCUS_RING}`}
                >
                  <img
                    src={imgSrc}
                    alt={imgAlt}
                    loading="lazy"
                    decoding="async"
                    className="max-h-52 sm:max-h-60 max-w-[230px] sm:max-w-[260px] w-auto object-cover group-hover:scale-[1.02] transition-transform duration-200"
                  />
                  {modeMeta && (
                    <span
                      data-testid={`msg-attachment-mode-badge-${att.mode}`}
                      className="pointer-events-none absolute top-1.5 left-1.5 px-2 py-0.5 rounded-full bg-[#2C2520]/65 backdrop-blur-xs text-[#FAF7F2] text-[10px] font-medium leading-tight tracking-wide shadow-xs"
                    >
                      {modeMeta.label}
                    </span>
                  )}
                </button>

                {isCharRefDegraded && (
                  <figcaption className="flex flex-wrap items-center gap-1 max-w-full px-0.5 min-w-0">
                    <span
                      data-testid="chat-img-charref-degraded"
                      title={degradeTitle}
                      className="inline-flex items-center gap-1 max-w-full rounded-full border border-[#E0B354] bg-[#FDF3DC] px-2 py-0.5 text-[10px] font-medium leading-snug text-[#7C4309]"
                    >
                      <AlertTriangle className="w-3 h-3 shrink-0 text-[#9A4307]" aria-hidden="true" />
                      <span className="min-w-0 break-words">参考图未生效·已降级</span>
                    </span>
                  </figcaption>
                )}
              </figure>
            );
          })}

          {activeGeneratingMode && generatingMeta && (
            <div
              data-testid={`chat-msg-img-loading-${msg.id}`}
              data-mode={activeGeneratingMode}
              role="status"
              aria-live="polite"
              className="w-[216px] sm:w-[236px] max-w-full rounded-2xl border border-[#E7D8C9] bg-gradient-to-br from-[#FFFDFA] via-[#FAF4EB] to-[#F3E9DC] p-3 shadow-[0_2px_10px_rgba(44,37,32,0.05)] overflow-hidden"
            >
              <div className="relative h-28 rounded-xl bg-[#EFE6D8]/75 border border-[#E6D9C7]/70 overflow-hidden flex flex-col items-center justify-center gap-2 motion-safe:animate-pulse">
                <div className="w-9 h-9 rounded-full bg-[#FCEEE8] border border-[#F0D5C8] flex items-center justify-center text-[#C86D4E] shadow-xs">
                  <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                </div>
                <span className="text-[11px] font-medium text-[#7A6A5C] px-2 text-center">
                  {generatingMeta.loadingText}
                </span>
              </div>
              <div className="mt-2 flex items-center justify-between gap-2 px-0.5">
                <span className="inline-flex items-center gap-1 text-[10px] font-medium text-[#9A8879]">
                  <Sparkles className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                  <span>{generatingMeta.badge}</span>
                </span>
                <span className="text-[10px] text-[#A89A8D]">绘图中</span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Voice playback bar for persisted character messages (omitted here for voice_only since AudioBubble leads the bubble) */}
      {isPersistedCharacterMsg && !isVoiceOnly && (
        <div className="mt-1.5 max-w-[88%] sm:max-w-[78%] min-w-0">
          {audioBubbleNode}
          {mixedVoiceTranscript && (
            <div className="mt-1 max-w-full min-w-0">
              {!isTranscriptForcedOpen && (
                <button
                  type="button"
                  data-testid="msg-voice-transcript-toggle"
                  aria-expanded={isMixedTranscriptExpanded}
                  onClick={() => setShowMixedVoiceTranscript((v) => !v)}
                  className={`inline-flex items-center gap-1 min-h-[28px] px-2 py-0.5 rounded-lg text-[11px] text-[#6E6259] hover:text-[#C86D4E] hover:bg-[#F4EFE6]/80 transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  <span>{isMixedTranscriptExpanded ? '收起语音文字' : '语音文字'}</span>
                  {isMixedTranscriptExpanded ? (
                    <ChevronUp className="w-3 h-3" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="w-3 h-3" aria-hidden="true" />
                  )}
                </button>
              )}
              {isMixedTranscriptExpanded && (
                <div
                  data-testid="msg-voice-transcript"
                  className="mt-1 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#EAE0D3] text-xs text-[#5E534A] leading-relaxed whitespace-pre-wrap break-words"
                >
                  {isTranscriptForcedOpen && (
                    <div className="text-[10px] font-medium text-[#6E6259] mb-1">语音文字</div>
                  )}
                  {mixedVoiceTranscript}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Lightweight Action Bar (generous >= 28px mobile touch targets) */}
      {!msg._streaming && msg.id > 0 && (
        <div className="flex flex-wrap items-center gap-x-1.5 sm:gap-x-2 gap-y-1 mt-1 px-0.5">
          {isPersistedCharacterMsg && (
            <div
              role="group"
              aria-label="为本条回复生成图片"
              className="inline-flex items-center rounded-full border border-[#E7DAC9] bg-[#FAF5EC] overflow-hidden divide-x divide-[#E7DAC9]"
            >
              <button
                type="button"
                data-testid={`chat-msg-gen-image-${msg.id}`}
                disabled={isImageGenDisabled}
                onClick={() => onGenerateImage(msg, 'auto')}
                title={generatingMeta?.loadingText ?? '智能识别频道与正文内容，自动生成自拍或场景画'}
                className={`inline-flex items-center gap-1 min-h-[28px] px-2.5 py-0.5 text-[11px] font-medium text-[#7C6858] hover:bg-[#FCEEE8] hover:text-[#B35B3D] disabled:opacity-55 disabled:cursor-not-allowed transition-colors cursor-pointer ${FOCUS_RING_INSET}`}
              >
                {activeGeneratingMode ? (
                  <Loader2 className="w-3 h-3 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                ) : (
                  <Palette className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                )}
                <span>{activeGeneratingMode ? '生成中…' : '生成图片'}</span>
              </button>
              {GEN_MODE_OPTIONS.map((opt) => (
                <button
                  key={opt.mode}
                  type="button"
                  data-testid={opt.testId}
                  disabled={isImageGenDisabled}
                  onClick={() => onGenerateImage(msg, opt.mode)}
                  title={opt.title}
                  aria-label={opt.aria}
                  className={`${GEN_MODE_BTN} ${
                    activeGeneratingMode === opt.mode
                      ? 'bg-[#FCEEE8] text-[#B35B3D]'
                      : 'text-[#8C7868] hover:bg-[#FCEEE8] hover:text-[#B35B3D]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          <button type="button" data-testid="msg-reply" onClick={() => onReply(msg)} title="引用这条消息" className={ACTION_BTN}>
            <CornerUpLeft className="w-3 h-3" aria-hidden="true" />
            <span>引用</span>
          </button>

          <button
            type="button"
            data-testid="msg-copy"
            onClick={() => void handleCopy()}
            title="复制消息正文"
            className={ACTION_BTN}
          >
            {copied ? (
              <Check className="w-3 h-3 text-[#4C725B]" aria-hidden="true" />
            ) : (
              <Copy className="w-3 h-3" aria-hidden="true" />
            )}
            <span>{copied ? '已复制' : '复制'}</span>
          </button>

          {onToggleBookmark && (
            <button
              type="button"
              data-testid="msg-bookmark"
              aria-pressed={bookmarked}
              aria-label={bookmarked ? '取消收藏金句' : '收藏金句'}
              disabled={bookmarkBusy}
              onClick={() => onToggleBookmark(msg)}
              title={bookmarked ? '取消收藏这条金句' : '收藏为金句（写入回忆录）'}
              className={`${ACTION_BTN} ${
                bookmarked ? 'text-[#C86D4E] bg-[#FCEEE8]/70 hover:bg-[#FCEEE8]' : ''
              }`}
            >
              <Star
                className={`w-3 h-3 ${bookmarked ? 'fill-[#C86D4E] text-[#C86D4E]' : ''}`}
                aria-hidden="true"
              />
              <span>{bookmarked ? '已收藏' : '收藏'}</span>
            </button>
          )}

          {!isUser && (
            <button
              type="button"
              data-testid="msg-inspect-prompt"
              onClick={() => onInspectPrompt(msg.trace_id)}
              title="查看本条回复的完整提示词与原始抓包"
              className={ACTION_BTN}
            >
              <Eye className="w-3.5 h-3.5" aria-hidden="true" />
              <span>提示词</span>
            </button>
          )}

          {!isUser && (
            <button
              type="button"
              data-testid="msg-regenerate"
              disabled={sending || busyMsgId !== null}
              onClick={() => onRegenerate(msg)}
              className={ACTION_BTN}
            >
              <RotateCcw className="w-3 h-3" aria-hidden="true" />
              <span>重说</span>
            </button>
          )}

          <button
            type="button"
            data-testid="msg-recall"
            disabled={sending || busyMsgId !== null}
            onClick={() => onRecall(msg)}
            className={`${ACTION_BTN} hover:text-[#A63530]`}
          >
            <Undo2 className="w-3 h-3" aria-hidden="true" />
            <span>撤回</span>
          </button>
        </div>
      )}

      {curatedBadgesNode}
    </div>
  );
}

export const ChatMessageBubble = memo(ChatMessageBubbleImpl);
