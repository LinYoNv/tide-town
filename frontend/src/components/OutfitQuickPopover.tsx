import { useEffect, useId, useMemo, useRef } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUpRight, Check, Eye, Heart, Loader2, Lock, Shirt, Sparkles, Star, Unlock, X,
} from 'lucide-react';
import { StorybookAvatar } from './StorybookAvatar';
import type { Character, CurrentOutfit, WardrobeItem } from '../lib/types';
import { OUTFIT_SOURCE_META, getWardrobeCategoryMeta, resolveWardrobeImageUrl } from '../lib/wardrobeApi';

export interface OutfitQuickPopoverLightboxPayload { src: string; alt?: string; caption?: string }

export interface OutfitQuickPopoverTestIds {
  dialog?: string; source?: string; thumb?: string; lockBtn?: string; wearItemPrefix?: string; openWardrobeLink?: string;
}

export interface OutfitQuickPopoverProps {
  open: boolean;
  onClose: () => void;
  character: (Pick<Character, 'id' | 'name'> & Partial<Pick<Character, 'avatar_url' | 'sleep_state' | 'default_routine'>>) | null;
  outfit: CurrentOutfit | null;
  items: WardrobeItem[];
  title?: string;
  fallbackDescription?: string;
  loadingItems?: boolean;
  loadError?: string | null;
  onRetryLoad?: () => void;
  locking?: boolean;
  onToggleLock: () => void | Promise<void>;
  wearingItemId?: string | null;
  onQuickWear: (item: WardrobeItem) => void | Promise<void>;
  onOpenLightbox?: (payload: OutfitQuickPopoverLightboxPayload) => void;
  wardrobeLinkLabel?: string;
  wornBadgeLabel?: string;
  showAvatar?: boolean;
  testIds?: OutfitQuickPopoverTestIds;
}

const FOCUS_RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

function sortWardrobeItems(items: WardrobeItem[], wornItemId?: string | null): WardrobeItem[] {
  return items
    .filter((item) => !item.archived)
    .toSorted((a, b) => {
      const aw = wornItemId && a.id === wornItemId ? 1 : 0;
      const bw = wornItemId && b.id === wornItemId ? 1 : 0;
      if (aw !== bw) return bw - aw;
      if (a.is_favorite !== b.is_favorite) return a.is_favorite ? -1 : 1;
      if (a.wear_count !== b.wear_count) return b.wear_count - a.wear_count;
      return (b.updated_at || '').localeCompare(a.updated_at || '');
    });
}

/** Shared native modal <dialog> quick-outfit viewer & wardrobe switcher (showModal + closedby="any" + Safari fallback). */
export function OutfitQuickPopover({
  open, onClose, character, outfit, items, title, fallbackDescription,
  loadingItems = false, loadError = null, onRetryLoad, locking = false,
  onToggleLock, wearingItemId = null, onQuickWear, onOpenLightbox,
  wardrobeLinkLabel = '打开衣橱', wornBadgeLabel = '穿着中', showAvatar = true, testIds,
}: OutfitQuickPopoverProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const closingByPropRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const headingId = useId();
  const isActive = open && Boolean(character);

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

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) return;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => { pressedOutside = dialog.open && isOutside(e); };
    const onUp = (e: PointerEvent) => { if (dialog.open && pressedOutside && isOutside(e)) dialog.close(''); pressedOutside = false; };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => { dialog.removeEventListener('pointerdown', onDown); dialog.removeEventListener('pointerup', onUp); };
  }, []);

  const sortedItems = useMemo(() => sortWardrobeItems(items, outfit?.wardrobe_item_id), [items, outfit?.wardrobe_item_id]);
  const imageUrl = resolveWardrobeImageUrl(outfit);
  const catMeta = outfit ? getWardrobeCategoryMeta(outfit.category) : null;
  const sourceMeta = outfit?.source ? (OUTFIT_SOURCE_META[outfit.source] ?? null) : null;
  const isLocked = Boolean(outfit?.locked_by_user);
  const resolvedTitle = title || (character ? `${character.name} · 今日穿搭` : '今日穿搭');
  const resolvedDescription =
    outfit?.description?.trim() || fallbackDescription?.trim() || character?.default_routine?.default_outfit?.trim() || '暂未生成今日穿搭详情，可从下方衣橱直接挑选一套换上。';
  const wardrobeHref = character?.id ? `/characters?character_id=${encodeURIComponent(character.id)}&section=wardrobe` : '/characters?section=wardrobe';
  const wearPrefix = testIds?.wearItemPrefix ?? 'outfit-wear-';

  const handleDialogClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) { closingByPropRef.current = false; return; }
    onCloseRef.current();
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={isActive ? (testIds?.dialog ?? 'outfit-quick-popover') : undefined}
      aria-labelledby={headingId}
      onClose={handleDialogClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{ width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 30rem)', backgroundColor: '#FFFDFA', borderColor: '#E6D6C7' }}
    >
      {isActive && character && (
        <div className="flex flex-col min-h-0 max-h-[calc(85dvh-var(--sat)-var(--sab))] overflow-y-auto p-4 sm:p-5 space-y-3.5">
          <div className="flex items-start justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              {showAvatar ? (
                <StorybookAvatar char={{ id: character.id, name: character.name, avatar_url: character.avatar_url ?? null, sleep_state: character.sleep_state }} size={24} />
              ) : (
                <Shirt className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
              )}
              <h2 id={headingId} className="text-xs sm:text-sm font-bold text-[#2C2520] truncate">{resolvedTitle}</h2>
              {catMeta && <span className={`inline-flex items-center px-2 py-0.5 rounded-full border text-[10px] font-semibold ${catMeta.badgeCls}`}>{catMeta.label}</span>}
              {sourceMeta && <span data-testid={testIds?.source} className={`inline-flex items-center px-2 py-0.5 rounded-full border text-[10px] font-medium ${sourceMeta.badgeCls}`}>{sourceMeta.label}</span>}
            </div>
            <button
              ref={closeBtnRef} type="button" autoFocus onClick={() => dialogRef.current?.close('close')} aria-label="关闭穿搭浮层"
              className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1 rounded-lg text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#F5EFE6] shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          <div className="flex items-start gap-3 min-w-0">
            {imageUrl && (
              <button
                type="button" data-testid={testIds?.thumb} aria-label="点击查看穿搭参考大图"
                onClick={() => onOpenLightbox?.({ src: imageUrl, alt: outfit?.name || `${character.name}今日穿搭`, caption: [outfit?.name, resolvedDescription].filter(Boolean).join(' — ') })}
                className={`relative group w-20 h-20 rounded-xl overflow-hidden border border-[#E8E0D5] bg-[#F5EFE6] shrink-0 cursor-zoom-in shadow-xs ${FOCUS_RING}`}
              >
                <img src={imageUrl} alt={outfit?.name || '今日穿搭参考图'} loading="lazy" decoding="async" className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200" />
                <span className="absolute bottom-1 right-1 px-1.5 py-0.5 rounded-md bg-black/55 text-white text-[10px] flex items-center gap-0.5">
                  <Eye className="w-2.5 h-2.5" aria-hidden="true" /><span>大图</span>
                </span>
              </button>
            )}
            <div className="flex-1 min-w-0 space-y-1.5">
              {outfit?.name && <div className="text-sm font-bold text-[#2C2520] break-words">{outfit.name}</div>}
              <p className="text-xs text-[#433A33] leading-relaxed whitespace-pre-wrap break-words">{resolvedDescription}</p>
              {(outfit?.accessories_text || outfit?.state_note) && (
                <div className="flex flex-wrap gap-1.5 pt-0.5">
                  {outfit.accessories_text && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] text-[#5C5047] break-words">
                      <Sparkles className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" /><span>{outfit.accessories_text}</span>
                    </span>
                  )}
                  {outfit.state_note && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-[#EEF4F0] border border-[#CFE3D6] text-[11px] text-[#3F6B51] break-words">
                      <Heart className="w-3 h-3 shrink-0" aria-hidden="true" /><span>{outfit.state_note}</span>
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#EFE8DC]">
            <button
              type="button" data-testid={testIds?.lockBtn} disabled={locking} onClick={() => void onToggleLock()}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-semibold transition-colors disabled:opacity-55 cursor-pointer ${FOCUS_RING} ${
                isLocked ? 'bg-[#3F5872] hover:bg-[#32475D] border-[#3F5872] text-white shadow-xs' : 'bg-white hover:bg-[#EEF2F7] border-[#E8E0D5] hover:border-[#3F5872] text-[#534A43] hover:text-[#3F5872]'
              }`}
            >
              {locking ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : isLocked ? <Lock className="w-3.5 h-3.5" aria-hidden="true" /> : <Unlock className="w-3.5 h-3.5" aria-hidden="true" />}
              <span>{isLocked ? '已锁定' : '锁定今日穿搭'}</span>
            </button>
            <span className="text-[11px] text-[#8C7F74]">{isLocked ? '日程重生成与自动换装不会覆盖' : '锁定后保留今日所选装扮'}</span>
          </div>

          <div className="space-y-2 pt-2 border-t border-[#EFE8DC]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-[#6E6259]">快速换装（{character.name}的衣橱）</span>
              <span className="text-[11px] text-[#9C8F84] tabular-nums">{sortedItems.length} 件</span>
            </div>
            {loadError ? (
              <div className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] text-[11px] text-[#9E2F2A]">
                <span>{loadError}</span>
                {onRetryLoad && <button type="button" onClick={onRetryLoad} className={`font-semibold underline shrink-0 cursor-pointer rounded ${FOCUS_RING}`}>重试</button>}
              </div>
            ) : loadingItems && sortedItems.length === 0 ? (
              <div className="flex items-center gap-2 py-3 text-xs text-[#8C7F74]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C86D4E]" aria-hidden="true" /><span>正在加载衣橱服饰…</span>
              </div>
            ) : sortedItems.length === 0 ? (
              <div className="px-3 py-3 rounded-xl bg-[#FAF7F2] border border-dashed border-[#E2D6C5] text-[11px] text-[#8C7F74] leading-relaxed">
                衣橱里还没有录入服饰，点击下方「{wardrobeLinkLabel}」即可一键生成初始衣橱或新增穿搭。
              </div>
            ) : (
              <div className="max-h-52 overflow-y-auto space-y-1.5 pr-0.5 tide-thin-scrollbar">
                {sortedItems.map((item) => {
                  const isWorn = outfit?.wardrobe_item_id === item.id;
                  const isWearing = wearingItemId === item.id;
                  const itemCat = getWardrobeCategoryMeta(item.category);
                  const itemImgUrl = resolveWardrobeImageUrl(item);
                  return (
                    <div key={item.id} className={`flex items-center justify-between gap-2.5 p-2 rounded-xl border transition-colors ${isWorn ? 'bg-[#FFF9F5] border-[#C86D4E]/70' : 'bg-white border-[#ECE4D8] hover:border-[#D9CBB8]'}`}>
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        {itemImgUrl ? (
                          <button
                            type="button" aria-label={`预览 ${item.name} 大图`}
                            onClick={() => onOpenLightbox?.({ src: itemImgUrl, alt: item.name, caption: [item.name, item.description].filter(Boolean).join(' — ') })}
                            className={`w-9 h-9 rounded-lg overflow-hidden border border-[#E8E0D5] bg-[#F5EFE6] shrink-0 cursor-zoom-in ${FOCUS_RING}`}
                          >
                            <img src={itemImgUrl} alt={item.name} loading="lazy" decoding="async" className="w-full h-full object-cover" />
                          </button>
                        ) : (
                          <div className="w-9 h-9 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[#C86D4E] flex items-center justify-center shrink-0">
                            <Shirt className="w-4 h-4" aria-hidden="true" />
                          </div>
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1 min-w-0">
                            <span className="text-xs font-semibold text-[#2C2520] truncate">{item.name}</span>
                            {item.is_favorite && <Star className="w-3 h-3 text-[#C78D30] fill-[#C78D30] shrink-0" aria-hidden="true" />}
                            <span className={`inline-flex items-center px-1.5 py-0.5 rounded-full border text-[10px] shrink-0 ${itemCat.badgeCls}`}>{itemCat.label}</span>
                          </div>
                          {item.description && <p className="text-[11px] text-[#7D7066] truncate mt-0.5">{item.description}</p>}
                        </div>
                      </div>
                      <button
                        type="button" data-testid={`${wearPrefix}${item.id}`} disabled={isWorn || Boolean(wearingItemId)} onClick={() => void onQuickWear(item)}
                        className={`inline-flex items-center gap-1 min-h-7 px-2.5 py-1 rounded-lg border text-[11px] font-semibold transition-colors shrink-0 ${FOCUS_RING} ${
                          isWorn ? 'bg-[#EEF4F0] border-[#CFE3D6] text-[#3F6B51] cursor-default' : 'bg-[#FCEEE8] hover:bg-[#C86D4E] text-[#B35B3D] hover:text-white border-[#F0D3C5] hover:border-[#C86D4E] disabled:opacity-50 cursor-pointer'
                        }`}
                      >
                        {isWearing ? <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" /> : isWorn ? <Check className="w-3 h-3" aria-hidden="true" /> : <Shirt className="w-3 h-3" aria-hidden="true" />}
                        <span>{isWorn ? wornBadgeLabel : isWearing ? '换装中…' : '换上'}</span>
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex items-center justify-end pt-2 border-t border-[#EFE8DC]">
            <Link
              to={wardrobeHref} data-testid={testIds?.openWardrobeLink} onClick={() => dialogRef.current?.close('navigate')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E8E0D5] hover:border-[#EBC5B3] text-xs font-semibold text-[#B35B3D] transition-colors ${FOCUS_RING}`}
            >
              <span>{wardrobeLinkLabel}</span><ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      )}
    </dialog>
  );
}

export default OutfitQuickPopover;
