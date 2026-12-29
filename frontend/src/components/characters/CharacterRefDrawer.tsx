import { useEffect, useId, useRef, useState, type ChangeEvent } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Edit3,
  Eye,
  Image as ImageIcon,
  Loader2,
  Sparkles,
  Tag,
  Trash2,
  Upload,
  UserCheck,
  X,
} from 'lucide-react';
import { StorybookAvatar } from '../StorybookAvatar';
import { buildApiUrl } from '../../lib/api';
import type { Character } from '../../lib/types';

export type RefGenBackend = 'nai_native' | 'gpt_image' | 'moss_image';

export interface CharacterRefPreviewPayload {
  src: string;
  alt?: string;
  caption?: string;
}

export interface CharacterRefStatusFeedback {
  kind: 'error' | 'success';
  text: string;
}

export interface CharacterRefDrawerProps {
  open: boolean;
  character: Character | null;
  onClose: () => void;
  refGenBackend: RefGenBackend;
  onChangeRefGenBackend: (backend: RefGenBackend) => void;
  naiConfigured?: boolean | null;
  gptConfigured?: boolean | null;
  mossConfigured?: boolean | null;
  isAvatarSynced?: boolean;
  statusFeedback?: CharacterRefStatusFeedback | null;
  uploading?: boolean;
  generating?: boolean;
  settingAvatar?: boolean;
  removing?: boolean;
  onUploadRef: (file: File) => void | Promise<void>;
  onGenerateRef: () => void | Promise<void>;
  onSetAsAvatar: () => void | Promise<void>;
  onRequestRemoveRef: () => void;
  onPreviewImage?: (payload: CharacterRefPreviewPayload) => void;
  onEditAppearanceTags?: () => void;
}

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

function deriveRefSyncedAsAvatar(ch: Character): boolean {
  const avatar = ch.avatar_url?.trim() || '';
  if (!avatar) return false;
  const refUrl = ch.ref_image_url?.trim() || '';
  if (refUrl && avatar === refUrl) return true;
  const assetId = ch.ref_image_asset_id?.trim() || '';
  if (assetId) {
    const rawPrefix = `/api/characters/assets/${assetId}`;
    const encodedPrefix = `/api/characters/assets/${encodeURIComponent(assetId)}`;
    if (
      avatar === rawPrefix ||
      avatar.startsWith(`${rawPrefix}?`) ||
      avatar === encodedPrefix ||
      avatar.startsWith(`${encodedPrefix}?`)
    ) {
      return true;
    }
  }
  return false;
}

/**
 * Native modal <dialog className="tide-sheet-dialog"> drawer centralizing all
 * character reference portrait operations (preview, upload, NAI/MOSS/GPT generation,
 * avatar sync, removal, appearance-tag quick entry, and gallery link).
 */
export function CharacterRefDrawer({
  open,
  character,
  onClose,
  refGenBackend,
  onChangeRefGenBackend,
  naiConfigured = null,
  gptConfigured = null,
  mossConfigured = null,
  isAvatarSynced,
  statusFeedback = null,
  uploading = false,
  generating = false,
  settingAvatar = false,
  removing = false,
  onUploadRef,
  onGenerateRef,
  onSetAsAvatar,
  onRequestRemoveRef,
  onPreviewImage,
  onEditAppearanceTags,
}: CharacterRefDrawerProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const closingByPropRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const headingId = useId();
  const [imgFailed, setImgFailed] = useState(false);

  const isActive = open && Boolean(character);

  useEffect(() => {
    setImgFailed(false);
  }, [character?.id, character?.ref_image_url]);

  // Synchronize open prop with native modal <dialog>
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (isActive && !dialog.open) {
      dialog.showModal();
      closeBtnRef.current?.focus();
    } else if (!isActive && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [isActive]);

  // Safari fallback for declarative <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) {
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
      pressedOutside = dialog.open && isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (dialog.open && pressedOutside && isOutside(e)) {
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

  const handleDialogClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    void onUploadRef(file);
  };

  const handleEditTags = () => {
    dialogRef.current?.close('edit-tags');
    onEditAppearanceTags?.();
  };

  const refImageSrc = character?.ref_image_url ? buildApiUrl(character.ref_image_url) : null;
  const showRefImage = Boolean(refImageSrc) && !imgFailed;
  const appearanceTags = character?.appearance_tags?.trim() || '';
  const avatarSynced =
    isAvatarSynced !== undefined ? isAvatarSynced : character ? deriveRefSyncedAsAvatar(character) : false;
  const isBusy = uploading || generating || settingAvatar || removing;

  const backendOptions = [
    {
      key: 'nai_native' as const,
      testId: 'character-ref-backend-nai',
      label: 'NAI',
      configured: naiConfigured,
    },
    {
      key: 'moss_image' as const,
      testId: 'character-ref-backend-moss',
      label: 'MOSS Image',
      configured: mossConfigured,
    },
    {
      key: 'gpt_image' as const,
      testId: 'character-ref-backend-gpt',
      label: 'GPT Image',
      configured: gptConfigured,
    },
  ];

  return (
    <dialog
      ref={dialogRef}
      data-testid={isActive ? 'character-ref-drawer' : undefined}
      aria-labelledby={headingId}
      onClose={handleDialogClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{
        width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 30rem)',
        backgroundColor: '#FFFDFA',
        borderColor: '#E6D6C7',
      }}
    >
      {isActive && character && (
        <div className="flex flex-col min-h-0 max-h-[calc(85dvh-var(--sat)-var(--sab))] overflow-y-auto tide-thin-scrollbar p-4 sm:p-5 space-y-4">
          {/* Header */}
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center shrink-0">
                <ImageIcon className="w-4 h-4" aria-hidden="true" />
              </div>
              <h2
                id={headingId}
                className="text-sm sm:text-base font-bold text-[#2C2520] leading-snug break-words [text-wrap:balance]"
              >
                {character.name} · 立绘与参考图
              </h2>
            </div>

            <button
              ref={closeBtnRef}
              type="button"
              autoFocus
              data-testid="character-ref-drawer-close-btn"
              onClick={() => dialogRef.current?.close('close')}
              aria-label="关闭参考图抽屉"
              className={`min-w-9 min-h-9 inline-flex items-center justify-center p-1.5 rounded-xl text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#F5EFE6] shrink-0 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          {/* Inline Status Feedback (visible inside Top-Layer dialog above backdrop) */}
          {statusFeedback?.text?.trim() && (
            <div
              role={statusFeedback.kind === 'error' ? 'alert' : 'status'}
              data-testid="character-ref-status-feedback"
              className={`rounded-2xl border px-3 py-2 flex items-start gap-2 text-xs leading-snug ${
                statusFeedback.kind === 'error'
                  ? 'bg-[#FDF0EF] border-[#F3C4C1] text-[#9E2F2A]'
                  : 'bg-[#EEF4F0] border-[#CFE3D6] text-[#3B6952]'
              }`}
            >
              {statusFeedback.kind === 'error' ? (
                <AlertCircle
                  className="w-4 h-4 shrink-0 mt-0.5 text-[#A63530]"
                  aria-hidden="true"
                />
              ) : (
                <CheckCircle2
                  className="w-4 h-4 shrink-0 mt-0.5 text-[#4B8A64]"
                  aria-hidden="true"
                />
              )}
              <p className="min-w-0 flex-1 break-words">{statusFeedback.text}</p>
            </div>
          )}

          {/* Large Portrait Preview or Warm Dashed Empty State */}
          <div className="w-full max-w-[232px] sm:max-w-[252px] mx-auto aspect-[3/4]">
            {showRefImage && refImageSrc ? (
              <button
                type="button"
                data-testid="character-ref-preview-btn"
                disabled={!onPreviewImage}
                onClick={() =>
                  onPreviewImage?.({
                    src: refImageSrc,
                    alt: `${character.name} 角色参考图`,
                    caption: appearanceTags
                      ? `${character.name} · ${appearanceTags}`
                      : `${character.name} 角色参考图`,
                  })
                }
                aria-label={`查看「${character.name}」角色参考图全屏大图`}
                className={`group relative block w-full h-full rounded-2xl overflow-hidden border border-[#E2D6C5] bg-[#F2ECE3] shadow-xs ${
                  onPreviewImage ? 'cursor-zoom-in' : 'cursor-default'
                } ${FOCUS_RING_CLS}`}
              >
                <img
                  src={refImageSrc}
                  alt={`${character.name} 角色参考图`}
                  decoding="async"
                  onError={() => setImgFailed(true)}
                  className="w-full h-full object-cover object-top motion-safe:group-hover:scale-[1.03] motion-safe:transition-transform motion-safe:duration-200"
                />
                {onPreviewImage && (
                  <span className="pointer-events-none absolute bottom-2 right-2 px-2 py-1 rounded-full bg-[#1F1A16]/72 text-[#FFFDFA] text-[11px] font-medium inline-flex items-center gap-1 backdrop-blur-xs">
                    <Eye className="w-3 h-3" aria-hidden="true" />
                    <span>查看大图</span>
                  </span>
                )}
              </button>
            ) : (
              <div className="w-full h-full rounded-2xl border-2 border-dashed border-[#DFD2C0] bg-[#FAF7F2] px-4 py-5 flex flex-col items-center justify-center gap-2.5 text-center">
                <StorybookAvatar char={character} size={56} showMoodDot={false} />
                <div className="space-y-1">
                  <p className="text-xs font-semibold text-[#3E352E]">暂无角色立绘参考图</p>
                  <p className="text-[11px] text-[#8C7F74] leading-relaxed [text-wrap:pretty]">
                    上传本地立绘或使用 AI 生成，后续穿搭与场景生图将自动保持同脸一致。
                  </p>
                </div>
              </div>
            )}
          </div>

          {/* Upload Control */}
          <div className="space-y-1.5">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              data-testid="character-ref-file-input"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              data-testid="character-ref-upload-btn"
              disabled={isBusy}
              aria-busy={uploading || undefined}
              onClick={() => fileInputRef.current?.click()}
              className={`w-full inline-flex items-center justify-center gap-2 min-h-10 px-4 py-2 rounded-2xl bg-white hover:bg-[#FAF5EC] border border-[#E2D6C5] hover:border-[#C86D4E] text-xs font-semibold text-[#3E352E] hover:text-[#B35B3D] disabled:opacity-55 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              {uploading ? (
                <Loader2
                  className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E] shrink-0"
                  aria-hidden="true"
                />
              ) : (
                <Upload className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              )}
              <span>{uploading ? '上传并提取外貌词中…' : '上传参考图'}</span>
            </button>
            <p className="text-[11px] text-[#8C7F74] text-center leading-snug">
              支持 PNG / JPG / WebP，≤ 10MB；上传后自动提取英文外貌词
            </p>
          </div>

          {/* Unified NAI / MOSS Image / GPT Image Backend Switcher + AI Generate */}
          <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-[#6E6259]">AI 生图渠道</span>
              <div
                role="group"
                aria-label="角色参考图生图渠道"
                className="inline-flex flex-wrap items-center gap-1 p-0.5 rounded-xl bg-[#F1EAE0] border border-[#E5DACB]"
              >
                {backendOptions.map((option) => {
                  const active = refGenBackend === option.key;
                  return (
                    <button
                      key={option.key}
                      type="button"
                      data-testid={option.testId}
                      aria-pressed={active}
                      title={
                        option.configured === true
                          ? `${option.label}（已配置）`
                          : option.configured === false
                            ? `${option.label}（未配置密钥）`
                            : option.label
                      }
                      onClick={() => onChangeRefGenBackend(option.key)}
                      className={`inline-flex items-center justify-center gap-1 min-h-7 px-2 sm:px-2.5 py-1 rounded-lg text-[11px] font-semibold whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                        active
                          ? 'bg-[#FFFDFA] text-[#B35B3D] border border-[#E2BFA9] shadow-2xs'
                          : 'text-[#6E6259] hover:text-[#2C2520] border border-transparent'
                      }`}
                    >
                      {active && <Check className="w-3 h-3 shrink-0" aria-hidden="true" />}
                      {option.configured !== null && (
                        <span
                          aria-hidden="true"
                          className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                            option.configured ? 'bg-[#4B8A64]' : 'bg-[#C4A484]'
                          }`}
                        />
                      )}
                      <span>{option.label}</span>
                      {option.configured === false && (
                        <span className="sr-only">（未配置）</span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              type="button"
              data-testid="character-ref-ai-btn"
              disabled={isBusy}
              aria-busy={generating || undefined}
              onClick={() => void onGenerateRef()}
              className={`w-full inline-flex items-center justify-center gap-1.5 min-h-10 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shadow-xs cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              {generating ? (
                <Loader2
                  className="w-4 h-4 motion-safe:animate-spin shrink-0"
                  aria-hidden="true"
                />
              ) : (
                <Sparkles className="w-4 h-4 shrink-0" aria-hidden="true" />
              )}
              <span>{generating ? 'AI 生成中…' : 'AI 生成参考图'}</span>
            </button>
          </div>

          {/* Existing Reference Image Actions: Set Avatar & Remove */}
          {refImageSrc && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="character-ref-set-avatar-btn"
                disabled={avatarSynced || isBusy}
                aria-busy={settingAvatar || undefined}
                onClick={() => void onSetAsAvatar()}
                className={`flex-1 inline-flex items-center justify-center gap-1.5 min-h-9 px-3 py-1.5 rounded-xl border text-xs font-semibold motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                  avatarSynced
                    ? 'bg-[#EEF4F0] border-[#CFE3D6] text-[#3B6952] cursor-default'
                    : 'bg-white hover:bg-[#F5EFE6] border-[#E2D6C5] text-[#3E352E] disabled:opacity-55 cursor-pointer'
                }`}
              >
                {settingAvatar ? (
                  <Loader2
                    className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                    aria-hidden="true"
                  />
                ) : avatarSynced ? (
                  <Check className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                ) : (
                  <UserCheck className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                )}
                <span>{avatarSynced ? '已为头像' : settingAvatar ? '同步中…' : '设为头像'}</span>
              </button>

              <button
                type="button"
                data-testid="character-ref-remove-btn"
                disabled={isBusy}
                aria-busy={removing || undefined}
                onClick={onRequestRemoveRef}
                className={`inline-flex items-center justify-center gap-1.5 min-h-9 px-3.5 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E2D6C5] hover:border-[#F0C8C5] text-xs font-semibold text-[#A63530] disabled:opacity-55 cursor-pointer shrink-0 motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                {removing ? (
                  <Loader2
                    className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                    aria-hidden="true"
                  />
                ) : (
                  <Trash2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                )}
                <span>{removing ? '移除中…' : '移除参考图'}</span>
              </button>
            </div>
          )}

          {/* Footer: Appearance Tags Preview + Edit Tags + Gallery Link */}
          <div className="pt-3 border-t border-[#EFE8DC] space-y-2.5">
            <div className="flex flex-wrap items-start justify-between gap-2 rounded-2xl bg-[#F6F2EA]/80 border border-[#EAE1D3] px-3 py-2.5">
              <div className="flex items-start gap-2 min-w-0 flex-1">
                <Tag className="w-3.5 h-3.5 text-[#C86D4E] shrink-0 mt-0.5" aria-hidden="true" />
                <div className="min-w-0 flex-1">
                  <span className="block text-[11px] font-semibold text-[#6E6259]">
                    永久外貌标签
                  </span>
                  {appearanceTags ? (
                    <p
                      title={appearanceTags}
                      className="text-[11px] font-mono text-[#534A43] line-clamp-2 break-words mt-0.5"
                    >
                      {appearanceTags}
                    </p>
                  ) : (
                    <p className="text-[11px] text-[#8C7F74] mt-0.5">
                      暂无外貌词，上传参考图会自动提取
                    </p>
                  )}
                </div>
              </div>

              {onEditAppearanceTags && (
                <button
                  type="button"
                  data-testid="character-ref-edit-tags-btn"
                  onClick={handleEditTags}
                  className={`shrink-0 inline-flex items-center gap-1 min-h-8 px-2.5 py-1 rounded-xl bg-white hover:bg-[#FCEEE8] border border-[#E5D7C6] hover:border-[#C86D4E] text-[11px] font-semibold text-[#B35B3D] cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                >
                  <Edit3 className="w-3 h-3 shrink-0" aria-hidden="true" />
                  <span>编辑外貌词</span>
                </button>
              )}
            </div>

            <div className="flex items-center justify-end">
              <Link
                to="/gallery"
                data-testid="character-ref-gallery-link"
                onClick={() => dialogRef.current?.close('navigate')}
                className={`inline-flex items-center gap-1 min-h-8 px-2.5 py-1 rounded-xl text-xs font-semibold text-[#8C6D58] hover:text-[#B35B3D] hover:bg-[#FCEEE8]/70 motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <span>从生图记录选用 →</span>
              </Link>
            </div>
          </div>
        </div>
      )}
    </dialog>
  );
}

export default CharacterRefDrawer;
