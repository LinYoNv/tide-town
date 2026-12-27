import { useEffect, useId, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { Link } from 'react-router-dom';
import {
  BookHeart,
  Calendar,
  DoorOpen,
  Download,
  Edit3,
  History,
  Image as ImageIcon,
  Loader2,
  MapPin,
  MessageCircle,
  MoreHorizontal,
  Package,
  PauseCircle,
  PlayCircle,
  Trash2,
} from 'lucide-react';
import { StorybookAvatar } from '../StorybookAvatar';
import { buildApiUrl } from '../../lib/api';
import { CHARACTER_ARCHIVE_COPY } from '../../lib/characterArchive';
import type { Character } from '../../lib/types';

export interface CharacterHeroPreviewPayload {
  src: string;
  alt?: string;
  caption?: string;
}

export interface CharacterHeroCardProps {
  character: Character;
  onOpenRefDrawer: () => void;
  onEdit: () => void;
  onToggleEnabled?: () => void | Promise<void>;
  onExport: () => void | Promise<void>;
  onExportPack?: () => void | Promise<void>;
  onDelete: () => void | Promise<void>;
  onOpenSchedule?: () => void;
  onOpenBondBook?: () => void;
  activeSection?: 'wardrobe' | 'persona' | 'schedule';
  onPreviewImage?: (payload: CharacterHeroPreviewPayload) => void;
  togglingEnabled?: boolean;
  exporting?: boolean;
  exportingPack?: boolean;
  deleting?: boolean;
}

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

/**
 * Refined storybook character profile dossier card.
 * - Left: unobstructed vertical portrait (92×124 mobile / 116×154 desktop) with a clean below-portrait "管理参考图" micro-button
 * - Right: identity, status cues, compact Edit + overflow menu (Export / Danger Delete), short bio, clickable location + activity
 * - One-handed quick actions: 发消息 / 去房间 / 看日程
 */
export function CharacterHeroCard({
  character,
  onOpenRefDrawer,
  onEdit,
  onToggleEnabled,
  onExport,
  onExportPack,
  onDelete,
  onOpenSchedule,
  onOpenBondBook,
  activeSection,
  onPreviewImage,
  togglingEnabled = false,
  exporting = false,
  exportingPack = false,
  deleting = false,
}: CharacterHeroCardProps) {
  const [imgFailed, setImgFailed] = useState(false);
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const [focusFirstMenuItem, setFocusFirstMenuItem] = useState(false);
  const [moodOpen, setMoodOpen] = useState(false);

  const menuContainerRef = useRef<HTMLDivElement | null>(null);
  const moreBtnRef = useRef<HTMLButtonElement | null>(null);
  const menuListRef = useRef<HTMLDivElement | null>(null);

  const moreBtnId = useId();
  const moreMenuId = useId();
  const moodBubbleId = useId();

  useEffect(() => {
    setImgFailed(false);
  }, [character.ref_image_url, character.id]);

  useEffect(() => {
    setMoreMenuOpen(false);
    setFocusFirstMenuItem(false);
    setMoodOpen(false);
  }, [character.id]);

  // Focus first enabled item when opened via keyboard
  useEffect(() => {
    if (!moreMenuOpen || !focusFirstMenuItem) return;
    const firstItem = menuListRef.current?.querySelector<HTMLButtonElement>(
      '[role="menuitem"]:not([disabled])',
    );
    firstItem?.focus();
    setFocusFirstMenuItem(false);
  }, [moreMenuOpen, focusFirstMenuItem]);

  // Close overflow menu on outside pointerdown, focus leaving the menu system, or Escape
  useEffect(() => {
    if (!moreMenuOpen) return;

    const handlePointerDown = (event: PointerEvent) => {
      if (!menuContainerRef.current?.contains(event.target as Node)) {
        setMoreMenuOpen(false);
      }
    };

    const handleFocusIn = (event: FocusEvent) => {
      if (!menuContainerRef.current?.contains(event.target as Node)) {
        setMoreMenuOpen(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setMoreMenuOpen(false);
        moreBtnRef.current?.focus();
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
  }, [moreMenuOpen]);

  const handleMoreBtnKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (!moreMenuOpen) {
        setFocusFirstMenuItem(true);
        setMoreMenuOpen(true);
      } else {
        const items = Array.from(
          menuListRef.current?.querySelectorAll<HTMLButtonElement>(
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

  const handleMenuKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    const items = Array.from(
      menuListRef.current?.querySelectorAll<HTMLButtonElement>(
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

  const refImageSrc = character.ref_image_url ? buildApiUrl(character.ref_image_url) : null;
  const showRefImage = Boolean(refImageSrc) && !imgFailed;
  const isAsleep = character.sleep_state === 'asleep';
  const isDrowsy = character.sleep_state === 'drowsy';
  const moodWhisper = character.mood_whisper?.trim() || '';
  const aliasesLabel = character.aliases?.length ? character.aliases.join(' / ') : '';
  const shortBio = character.short_bio?.trim() || '';
  const activityText = character.activity_text?.trim() || '';
  const locationLabel =
    [character.place_name, character.room_name].filter(Boolean).join(' · ') ||
    (character.room_id ? '当前房间' : '小镇 · 未分配房间');
  const appearanceTags = character.appearance_tags?.trim() || '';
  const isScheduleActive = activeSection === 'schedule';
  const scheduleActionCls = `flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 min-h-9 px-3 sm:px-3.5 py-1.5 rounded-full border text-xs font-semibold whitespace-nowrap motion-safe:transition-colors ${FOCUS_RING_CLS} ${
    isScheduleActive
      ? 'bg-[#FCEEE8] hover:bg-[#F7DFD3] border-[#C86D4E] text-[#B35B3D] shadow-2xs'
      : 'bg-[#FAF7F2] hover:bg-[#F1EAE0] border-[#E5DACB] text-[#534A43]'
  }`;
  const scheduleIconCls = `w-3.5 h-3.5 shrink-0 ${isScheduleActive ? 'text-[#C86D4E]' : 'text-[#8C6D58]'}`;

  const handlePreviewPortrait = () => {
    if (!refImageSrc || !onPreviewImage) return;
    onPreviewImage({
      src: refImageSrc,
      alt: `${character.name} 角色立绘`,
      caption: appearanceTags ? `${character.name} · ${appearanceTags}` : `${character.name} 角色立绘`,
    });
  };

  return (
    <section
      data-testid={`character-card-${character.id}`}
      className={`border rounded-3xl p-3.5 sm:p-5 shadow-[0_2px_16px_rgba(44,37,32,0.045)] ${
        character.enabled
          ? 'bg-[#FFFDFA] border-[#E8E0D5]'
          : 'bg-[#FAF8F4] border-[#DFD7CA]'
      }`}
    >
      <div className="grid grid-cols-[92px_minmax(0,1fr)] sm:grid-cols-[116px_minmax(0,1fr)] gap-x-3.5 sm:gap-x-5 gap-y-3 items-start">
        {/* Left Column: Unobstructed Vertical Portrait + Clean Below-Portrait Reference Action */}
        <div className="sm:row-span-2 flex flex-col items-center gap-1.5 w-[92px] sm:w-[116px] shrink-0">
          <div className="w-[92px] h-[124px] sm:w-[116px] sm:h-[154px] rounded-2xl">
            {showRefImage && refImageSrc ? (
              <button
                type="button"
                onClick={handlePreviewPortrait}
                disabled={!onPreviewImage}
                aria-label={`查看「${character.name}」角色立绘大图`}
                className={`group relative block w-full h-full rounded-2xl overflow-hidden border border-[#E5D9C8] bg-[#F4EFE6] shadow-[0_3px_12px_rgba(44,37,32,0.08)] ring-1 ring-inset ring-white/40 ${
                  onPreviewImage ? 'cursor-zoom-in' : 'cursor-default'
                } ${FOCUS_RING_CLS}`}
              >
                <img
                  src={refImageSrc}
                  alt={`${character.name} 角色立绘`}
                  decoding="async"
                  onError={() => setImgFailed(true)}
                  className={`w-full h-full object-cover object-top motion-safe:group-hover:scale-[1.03] motion-safe:transition-transform motion-safe:duration-200 ${
                    character.enabled ? '' : 'grayscale-[25%] opacity-90'
                  }`}
                />
              </button>
            ) : (
              <div className="w-full h-full rounded-2xl border-[1.5px] border-dashed border-[#DFD2C0] bg-[#FAF7F2] flex flex-col items-center justify-center gap-1.5 px-2">
                <StorybookAvatar char={character} size={46} showMoodDot={false} />
                <span className="text-[10px] font-medium text-[#9C8F84]">暂无立绘</span>
              </div>
            )}
          </div>

          <button
            type="button"
            data-testid="character-ref-manage-btn"
            onClick={onOpenRefDrawer}
            className={`w-full inline-flex items-center justify-center gap-1 min-h-7 px-1.5 sm:px-2 py-1 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#EAE0D3] hover:border-[#E2BFA9] text-[10.5px] sm:text-[11px] font-medium text-[#6E6259] hover:text-[#B35B3D] whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
          >
            <ImageIcon className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span>管理参考图</span>
          </button>
        </div>

        {/* Right Column Top: Identity, Status Indicators, Compact Actions, Bio, Location & Activity */}
        <div className="min-w-0 space-y-2">
          {/* Header Row */}
          <div className="flex flex-wrap items-start justify-between gap-x-2 gap-y-1.5">
            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 min-w-[84px] flex-1 pt-0.5">
              <h2 className="text-[15px] sm:text-lg font-bold text-[#2C2520] leading-snug break-words [text-wrap:balance]">
                {character.name}
              </h2>

              {aliasesLabel && (
                <span
                  title={`别名：${aliasesLabel}`}
                  className="text-[11px] text-[#8C7F74] truncate max-w-[96px] sm:max-w-[180px]"
                >
                  {aliasesLabel}
                </span>
              )}

              {character.enabled && isAsleep && showRefImage && (
                <span
                  title="熟睡中"
                  className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-[#233348] text-[#FFD982] text-[10px] font-bold leading-none shrink-0"
                >
                  zZ
                </span>
              )}

              {character.enabled && isDrowsy && (
                <span
                  title="有些犯困"
                  className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-[#EEF1F7] border border-[#D5DDE9] text-[#4A5D7A] text-[10px] font-medium leading-none shrink-0"
                >
                  犯困
                </span>
              )}

              {character.enabled && moodWhisper && (
                <button
                  type="button"
                  data-testid="character-mood-toggle-btn"
                  aria-expanded={moodOpen}
                  aria-controls={moodOpen ? moodBubbleId : undefined}
                  aria-label={`展开「${character.name}」的此刻心情：${moodWhisper}`}
                  title={moodWhisper}
                  onClick={() => setMoodOpen((prev) => !prev)}
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 bg-[#FFF4EC] hover:bg-[#FCE8DC] border border-[#F3D8CC] text-[10.5px] font-medium text-[#A45035] max-w-[120px] sm:max-w-[180px] min-w-0 shrink-0 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                >
                  <span
                    aria-hidden="true"
                    className="w-2 h-2 rounded-full bg-[#E08A5E] shrink-0"
                  />
                  <span className="truncate">{moodWhisper}</span>
                </button>
              )}

              {!character.enabled && (
                <span
                  data-testid="character-archived-badge"
                  className="inline-flex items-center px-1.5 py-0.5 rounded-md bg-[#EAE4DA] border border-[#DBD2C4] text-[#594F46] text-[10px] font-semibold leading-tight shrink-0"
                >
                  {CHARACTER_ARCHIVE_COPY.archivedBadge}
                </span>
              )}
            </div>

            {/* Compact Top-Right Action Controls: Enable/Pause Toggle + Edit + Overflow Menu */}
            <div className="flex items-center gap-1.5 shrink-0 ml-auto">
              {onToggleEnabled && (
                <button
                  type="button"
                  data-testid="character-toggle-enabled-btn"
                  disabled={togglingEnabled || deleting}
                  aria-busy={togglingEnabled || undefined}
                  aria-label={
                    character.enabled
                      ? `${CHARACTER_ARCHIVE_COPY.disableActionLabel}「${character.name}」`
                      : `${CHARACTER_ARCHIVE_COPY.enableActionLabel}「${character.name}」`
                  }
                  onClick={() => void onToggleEnabled()}
                  className={`inline-flex items-center justify-center gap-1.5 min-h-8 sm:min-h-9 px-2.5 sm:px-3 rounded-xl border text-xs font-semibold whitespace-nowrap disabled:opacity-55 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                    character.enabled
                      ? 'bg-[#F5EFE6] hover:bg-[#ECE3D4] border-[#DDD1BE] hover:border-[#C7B59C] text-[#55483D] hover:text-[#332A22]'
                      : 'bg-[#B35B3D] hover:bg-[#9E4B30] border-[#A04E32] text-white shadow-2xs'
                  }`}
                >
                  {togglingEnabled ? (
                    <Loader2
                      className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                      aria-hidden="true"
                    />
                  ) : character.enabled ? (
                    <PauseCircle
                      className="w-3.5 h-3.5 text-[#846A54] shrink-0"
                      aria-hidden="true"
                    />
                  ) : (
                    <PlayCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>
                    {togglingEnabled
                      ? character.enabled
                        ? CHARACTER_ARCHIVE_COPY.disablingLabel
                        : CHARACTER_ARCHIVE_COPY.enablingLabel
                      : character.enabled
                        ? CHARACTER_ARCHIVE_COPY.disableActionLabel
                        : CHARACTER_ARCHIVE_COPY.enableActionLabel}
                  </span>
                </button>
              )}

              <button
                type="button"
                data-testid="character-edit-btn"
                onClick={onEdit}
                aria-label={`编辑「${character.name}」人设与资料`}
                className={`inline-flex items-center justify-center gap-1 min-w-8 min-h-8 sm:min-h-9 px-2 sm:px-2.5 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E8E0D5] hover:border-[#E2BFA9] text-xs font-medium text-[#534A43] hover:text-[#B35B3D] cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <Edit3 className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <span className="hidden sm:inline">编辑</span>
              </button>

              <div ref={menuContainerRef} className="relative">
                <button
                  ref={moreBtnRef}
                  id={moreBtnId}
                  type="button"
                  data-testid="character-more-btn"
                  aria-haspopup="menu"
                  aria-expanded={moreMenuOpen}
                  aria-controls={moreMenuOpen ? moreMenuId : undefined}
                  aria-label="更多角色操作"
                  onClick={(event) => {
                    const willOpen = !moreMenuOpen;
                    if (willOpen && event.detail === 0) {
                      setFocusFirstMenuItem(true);
                    }
                    setMoreMenuOpen(willOpen);
                  }}
                  onKeyDown={handleMoreBtnKeyDown}
                  className={`inline-flex items-center justify-center min-w-8 min-h-8 sm:min-h-9 p-1.5 rounded-xl border cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                    moreMenuOpen
                      ? 'bg-[#FCEEE8] border-[#E2BFA9] text-[#B35B3D]'
                      : 'bg-[#FAF7F2] hover:bg-[#F3ECE1] border-[#E8E0D5] text-[#6E6259] hover:text-[#2C2520]'
                  }`}
                >
                  <MoreHorizontal className="w-4 h-4" aria-hidden="true" />
                </button>

                {moreMenuOpen && (
                  <div
                    ref={menuListRef}
                    id={moreMenuId}
                    role="menu"
                    aria-labelledby={moreBtnId}
                    onKeyDown={handleMenuKeyDown}
                    className="absolute right-0 top-full mt-1.5 z-30 min-w-[152px] rounded-2xl bg-[#FFFDFA] border border-[#E6DACB] shadow-[0_10px_28px_rgba(44,37,32,0.14)] p-1.5"
                  >
                    {onExportPack && (
                      <button
                        type="button"
                        role="menuitem"
                        data-testid="character-export-pack-btn"
                        disabled={exportingPack}
                        aria-busy={exportingPack || undefined}
                        onClick={() => {
                          setMoreMenuOpen(false);
                          void onExportPack();
                        }}
                        className={`w-full flex items-center gap-2 min-h-9 px-2.5 py-1.5 rounded-xl text-xs font-medium text-[#3E352E] hover:bg-[#FAF5EC] disabled:opacity-50 text-left whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                      >
                        {exportingPack ? (
                          <Loader2
                            className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0"
                            aria-hidden="true"
                          />
                        ) : (
                          <Package className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        )}
                        <span>{exportingPack ? '打包中…' : '导出完整角色包 (.zip)'}</span>
                      </button>
                    )}

                    <button
                      type="button"
                      role="menuitem"
                      data-testid="character-export-btn"
                      disabled={exporting}
                      aria-busy={exporting || undefined}
                      onClick={() => {
                        setMoreMenuOpen(false);
                        void onExport();
                      }}
                      className={`w-full flex items-center gap-2 min-h-9 px-2.5 py-1.5 rounded-xl text-xs font-medium text-[#3E352E] hover:bg-[#FAF5EC] disabled:opacity-50 text-left whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                    >
                      {exporting ? (
                        <Loader2
                          className="w-3.5 h-3.5 motion-safe:animate-spin text-[#5E836D] shrink-0"
                          aria-hidden="true"
                        />
                      ) : (
                        <Download className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                      )}
                      <span>{exporting ? '导出中…' : '导出 JSON 角色卡'}</span>
                    </button>

                    <hr aria-hidden="true" className="my-1 border-[#EFE8DC]" />

                    <button
                      type="button"
                      role="menuitem"
                      data-testid="character-delete-btn"
                      disabled={deleting}
                      aria-busy={deleting || undefined}
                      onClick={() => {
                        setMoreMenuOpen(false);
                        void onDelete();
                      }}
                      className={`w-full flex items-center gap-2 min-h-9 px-2.5 py-1.5 rounded-xl text-xs font-medium text-[#A63530] hover:bg-[#FDF0EF] disabled:opacity-50 text-left whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                    >
                      {deleting ? (
                        <Loader2
                          className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                          aria-hidden="true"
                        />
                      ) : (
                        <Trash2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                      <span>{deleting ? '删除中…' : '删除角色'}</span>
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Archived Notice Banner */}
          {!character.enabled && (
            <div
              data-testid="character-archived-notice"
              role="status"
              className="flex items-start gap-2 rounded-2xl bg-[#F3EFE8] border border-[#E1D8CA] px-3 py-2 text-xs text-[#594F46] leading-relaxed break-words"
            >
              <PauseCircle
                className="w-3.5 h-3.5 text-[#7A6E63] shrink-0 mt-0.5"
                aria-hidden="true"
              />
              <span className="min-w-0 flex-1">{CHARACTER_ARCHIVE_COPY.heroArchivedNotice}</span>
            </div>
          )}

          {/* Expanded Full Mood Whisper Bubble (Mobile & Desktop friendly) */}
          {character.enabled && moodWhisper && moodOpen && (
            <div
              id={moodBubbleId}
              data-testid="character-mood-bubble"
              className="rounded-2xl bg-[#FFF6EF] border border-[#F2D5C5] px-3 py-2 text-xs text-[#6B3B28] leading-relaxed break-words flex items-start gap-2"
            >
              <span
                aria-hidden="true"
                className="w-2 h-2 rounded-full bg-[#E08A5E] mt-1.5 shrink-0"
              />
              <span className="min-w-0 flex-1">{moodWhisper}</span>
            </div>
          )}

          {/* Short Bio (max 2 lines) */}
          {shortBio && (
            <p className="text-xs sm:text-[13px] text-[#5C5148] leading-relaxed line-clamp-2 break-words [text-wrap:pretty]">
              {shortBio}
            </p>
          )}

          {/* Location Link Pill + Live Activity (Single Compact Row) */}
          <div className="flex items-center gap-1.5 text-[11px] min-w-0">
            {character.enabled && character.room_id ? (
              <Link
                to={`/room/${encodeURIComponent(character.room_id)}`}
                data-testid="character-location-link"
                title={locationLabel}
                className={`inline-flex items-center gap-1 min-h-6 px-2 py-0.5 rounded-full bg-[#EEF4F0] hover:bg-[#E1EDE5] border border-[#CFE3D6] text-[#3B6952] font-medium shrink-0 min-w-0 motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                  activityText ? 'max-w-[62%] sm:max-w-[55%]' : 'max-w-full'
                }`}
              >
                <MapPin className="w-3 h-3 text-[#5E836D] shrink-0" aria-hidden="true" />
                <span className="truncate">{locationLabel}</span>
              </Link>
            ) : (
              <span
                title={locationLabel}
                className={`inline-flex items-center gap-1 min-h-6 px-2 py-0.5 rounded-full bg-[#F4EFE6] border border-[#E6DDD0] text-[#6E6259] shrink-0 min-w-0 ${
                  character.enabled && activityText ? 'max-w-[62%] sm:max-w-[55%]' : 'max-w-full'
                }`}
              >
                <MapPin className="w-3 h-3 text-[#8C7F74] shrink-0" aria-hidden="true" />
                <span className="truncate">{locationLabel}</span>
              </span>
            )}

            {character.enabled && activityText && (
              <span
                title={activityText}
                className="text-[#7D7066] truncate min-w-0 flex-1"
              >
                {activityText}
              </span>
            )}
          </div>
        </div>

        {/* One-Handed Quick Action Bar (full width on mobile, right column on sm+) */}
        <div className="col-span-2 sm:col-span-1 sm:col-start-2 sm:self-end pt-0.5 sm:pt-1.5 sm:border-t sm:border-[#F2ECE3] flex flex-wrap items-center gap-2">
          <Link
            to={`/phone/${encodeURIComponent(character.id)}`}
            data-testid="character-quick-message-link"
            className={`flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 min-h-9 px-3 sm:px-3.5 py-1.5 rounded-full border text-xs font-semibold whitespace-nowrap motion-safe:transition-colors ${FOCUS_RING_CLS} ${
              character.enabled
                ? 'bg-[#FCEEE8] hover:bg-[#F7DFD3] border-[#EBC5B3] text-[#9E4B30]'
                : 'bg-[#F3EFE8] hover:bg-[#EAE3D8] border-[#DDD3C4] text-[#534A43]'
            }`}
          >
            {character.enabled ? (
              <MessageCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <History className="w-3.5 h-3.5 text-[#7A6E63] shrink-0" aria-hidden="true" />
            )}
            <span>
              {character.enabled
                ? CHARACTER_ARCHIVE_COPY.heroActiveMessageLabel
                : CHARACTER_ARCHIVE_COPY.heroArchivedMessageLabel}
            </span>
          </Link>

          {character.enabled && character.room_id && (
            <Link
              to={`/room/${encodeURIComponent(character.room_id)}`}
              data-testid="character-quick-room-link"
              className={`flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 min-h-9 px-3 sm:px-3.5 py-1.5 rounded-full bg-[#EEF4F0] hover:bg-[#E1EDE5] border border-[#CFE3D6] text-xs font-semibold text-[#3B6952] whitespace-nowrap motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              <DoorOpen className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>去房间</span>
            </Link>
          )}

          {onOpenSchedule ? (
            <button
              type="button"
              data-testid="character-quick-schedule-link"
              aria-pressed={activeSection !== undefined ? isScheduleActive : undefined}
              onClick={onOpenSchedule}
              className={`${scheduleActionCls} cursor-pointer`}
            >
              <Calendar className={scheduleIconCls} aria-hidden="true" />
              <span>看日程</span>
            </button>
          ) : (
            <Link
              to={`/characters?character_id=${encodeURIComponent(character.id)}&section=schedule`}
              data-testid="character-quick-schedule-link"
              className={scheduleActionCls}
            >
              <Calendar className={scheduleIconCls} aria-hidden="true" />
              <span>看日程</span>
            </Link>
          )}
          {onOpenBondBook && (
            <button
              type="button"
              data-testid="character-bond-book-btn"
              onClick={onOpenBondBook}
              className={`flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 min-h-9 px-3 sm:px-3.5 py-1.5 rounded-full bg-[#FEF6EB] hover:bg-[#FBEAD3] border border-[#EBD2AD] text-xs font-semibold text-[#8E571B] whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              <BookHeart className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>温度册</span>
            </button>
          )}
        </div>
      </div>
    </section>
  );
}

export default CharacterHeroCard;
