import { useMemo } from 'react';
import { Link } from 'react-router-dom';
import {
  BedDouble,
  Clock,
  Edit3,
  FileText,
  Image as ImageIcon,
  MapPin,
  Moon,
  Shirt,
  Tag,
} from 'lucide-react';
import {
  buildRoomMetaById,
  formatRoutineHour,
  type RoomMeta,
} from '../CharacterFormPanel';
import type { Character, TownPlace } from '../../lib/types';

export interface CharacterPersonaViewProps {
  character: Character;
  places?: TownPlace[];
  roomMetaById?: Map<string, RoomMeta>;
  onStartEdit: () => void;
  onOpenRefDrawer?: () => void;
}

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const ASCII_ONLY_RE = /^[\x20-\x7E]+$/;

function isValidHour(v: unknown): v is number {
  return typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 23;
}

function parseAppearanceTags(raw?: string | null): string[] {
  if (!raw) return [];
  return raw
    .split(/[,，、\r\n]+/)
    .map((part) => part.trim())
    .filter(Boolean);
}

/**
 * Clean read-only storybook profile sheet for a character's persona & fixed routine.
 * Keeps read and edit modes cleanly separated so mobile scrolling never summons the keyboard.
 */
export function CharacterPersonaView({
  character,
  places,
  roomMetaById,
  onStartEdit,
  onOpenRefDrawer,
}: CharacterPersonaViewProps) {
  const resolvedRoomMeta = useMemo(
    () => roomMetaById ?? buildRoomMetaById(places ?? []),
    [roomMetaById, places],
  );

  const routine = character.default_routine;
  const bedroomId =
    typeof routine?.bedroom_room_id === 'string' && routine.bedroom_room_id.trim()
      ? routine.bedroom_room_id.trim()
      : null;
  const bedroomMeta = bedroomId ? resolvedRoomMeta.get(bedroomId) : undefined;
  const bedroomLabel = bedroomMeta?.roomName ?? bedroomId ?? null;

  const wakeHour = isValidHour(routine?.wake_hour) ? routine.wake_hour : null;
  const sleepHour = isValidHour(routine?.sleep_hour) ? routine.sleep_hour : null;
  const isNightOwl = wakeHour !== null && sleepHour !== null && sleepHour < wakeHour;

  const sleepWakeLabel =
    wakeHour !== null && sleepHour !== null
      ? `${formatRoutineHour(wakeHour)} 起 · ${formatRoutineHour(sleepHour)} 睡`
      : wakeHour !== null
        ? `${formatRoutineHour(wakeHour)} 起床 · 入睡自动`
        : sleepHour !== null
          ? `起床自动 · ${formatRoutineHour(sleepHour)} 入睡`
          : null;

  const favoriteRooms = useMemo(() => {
    if (!Array.isArray(routine?.favorite_rooms)) return [];
    const seen = new Set<string>();
    const items: Array<{ id: string; label: string; fullLabel: string; known: boolean }> = [];
    for (const rawId of routine.favorite_rooms) {
      if (typeof rawId !== 'string') continue;
      const id = rawId.trim();
      if (!id || seen.has(id)) continue;
      seen.add(id);
      const meta = resolvedRoomMeta.get(id);
      items.push({
        id,
        label: meta?.roomName ?? id,
        fullLabel: meta?.fullLabel ?? id,
        known: Boolean(meta),
      });
    }
    return items;
  }, [routine?.favorite_rooms, resolvedRoomMeta]);

  const defaultOutfit =
    typeof routine?.default_outfit === 'string' && routine.default_outfit.trim()
      ? routine.default_outfit.trim()
      : null;

  const appearanceTags = useMemo(
    () => parseAppearanceTags(character.appearance_tags),
    [character.appearance_tags],
  );

  const personaLength = character.persona_text.length;
  const hasPersonaText = character.persona_text.trim().length > 0;

  return (
    <article
      data-testid="persona-readonly-view"
      className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-4 sm:p-6 shadow-[0_2px_14px_rgba(44,37,32,0.04)] space-y-5"
    >
      {/* Lightweight Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 pb-3.5 border-b border-[#EFE8DC]">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <h2 className="text-sm sm:text-base font-bold text-[#2C2520] [text-wrap:balance]">
            人设与固定作息
          </h2>
          <span
            data-testid="persona-char-count"
            className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#F4EFE6] border border-[#E6DDD0] text-[11px] font-mono text-[#7D7066] tabular-nums"
          >
            {personaLength.toLocaleString()} 字
          </span>
        </div>

        <button
          type="button"
          data-testid="persona-start-edit-btn"
          onClick={onStartEdit}
          className={`inline-flex items-center gap-1.5 min-h-9 px-3.5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs cursor-pointer whitespace-nowrap motion-safe:transition-colors ${FOCUS_RING_CLS}`}
        >
          <Edit3 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span>编辑档案</span>
        </button>
      </div>

      {/* Fixed Routine & Space Preferences: Clean 2x2 Warm-White Cards */}
      <div className="space-y-2.5">
        <h3 className="text-xs font-semibold text-[#6E6259]">固定作息与空间偏好</h3>

        <div className="grid grid-cols-2 gap-2.5 sm:gap-3">
          {/* Card 1: Dedicated Bedroom */}
          <div className="min-w-0 rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3 space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#7D7066]">
              <BedDouble className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>专属卧室</span>
            </div>
            {bedroomLabel ? (
              bedroomMeta && bedroomId ? (
                <Link
                  to={`/room/${encodeURIComponent(bedroomId)}`}
                  title={bedroomMeta.fullLabel}
                  className={`inline-flex items-center text-xs sm:text-[13px] font-semibold text-[#2C2520] hover:text-[#B35B3D] break-words rounded-md motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                >
                  {bedroomLabel}
                </Link>
              ) : (
                <p className="text-xs sm:text-[13px] font-semibold text-[#2C2520] break-words">
                  {bedroomLabel}
                </p>
              )
            ) : (
              <p className="text-xs text-[#9C8F84]">自动分配（独立卧室）</p>
            )}
          </div>

          {/* Card 2: Wake & Sleep Schedule (with Night Owl Note) */}
          <div className="min-w-0 rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3 space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#7D7066]">
              <Clock className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
              <span>起床与入睡</span>
            </div>
            {sleepWakeLabel ? (
              <div className="space-y-1">
                <p className="text-xs sm:text-[13px] font-semibold text-[#2C2520] tabular-nums break-words">
                  {sleepWakeLabel}
                </p>
                {isNightOwl && sleepHour !== null && (
                  <span className="inline-flex items-center gap-1 max-w-full px-2 py-0.5 rounded-full bg-[#FDF6E4] border border-[#EFE0B8] text-[10px] font-medium text-[#8A5D1F] leading-snug">
                    <Moon className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                    <span className="break-words">夜猫子 · 次日 {formatRoutineHour(sleepHour)} 睡</span>
                  </span>
                )}
              </div>
            ) : (
              <p className="text-xs text-[#9C8F84]">按人设自动作息</p>
            )}
          </div>

          {/* Card 3: Favorite Rooms Pills */}
          <div className="min-w-0 rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3 space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#7D7066]">
              <MapPin className="w-3.5 h-3.5 text-[#C78D30] shrink-0" aria-hidden="true" />
              <span>常去房间</span>
            </div>
            {favoriteRooms.length > 0 ? (
              <div className="flex flex-wrap gap-1">
                {favoriteRooms.map((room) =>
                  room.known ? (
                    <Link
                      key={room.id}
                      to={`/room/${encodeURIComponent(room.id)}`}
                      title={room.fullLabel}
                      className={`inline-flex items-center px-2 py-0.5 rounded-full bg-[#FFFDFA] hover:bg-[#FCEEE8] border border-[#E5DACB] hover:border-[#E2BFA9] text-[11px] font-medium text-[#534A43] hover:text-[#B35B3D] max-w-full break-words motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                    >
                      <span className="truncate">{room.label}</span>
                    </Link>
                  ) : (
                    <span
                      key={room.id}
                      className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#FFFDFA] border border-[#E5DACB] text-[11px] font-medium text-[#534A43] max-w-full break-words"
                    >
                      <span className="truncate">{room.label}</span>
                    </span>
                  ),
                )}
              </div>
            ) : (
              <p className="text-xs text-[#9C8F84]">随日程自由安排</p>
            )}
          </div>

          {/* Card 4: Default Outfit Style */}
          <div className="min-w-0 rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3 space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#7D7066]">
              <Shirt className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>默认穿搭风格</span>
            </div>
            {defaultOutfit ? (
              <p className="text-xs sm:text-[13px] font-semibold text-[#2C2520] leading-snug break-words [text-wrap:pretty]">
                {defaultOutfit}
              </p>
            ) : (
              <p className="text-xs text-[#9C8F84]">按人设与天气自由发挥</p>
            )}
          </div>
        </div>
      </div>

      {/* Permanent Appearance Tags */}
      <div className="space-y-2.5 pt-4 border-t border-[#EFE8DC]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-[#6E6259] inline-flex items-center gap-1.5">
            <Tag className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span>永久外貌特征词</span>
          </h3>
          {appearanceTags.length > 0 && (
            <span className="text-[11px] text-[#9C8F84] tabular-nums">
              {appearanceTags.length} 项
            </span>
          )}
        </div>

        {appearanceTags.length > 0 ? (
          <ul role="list" className="flex flex-wrap gap-1.5">
            {appearanceTags.map((tag, index) => (
              <li
                key={`${tag}-${index}`}
                lang={ASCII_ONLY_RE.test(tag) ? 'en' : undefined}
                className="inline-flex items-center px-2.5 py-1 rounded-full bg-[#FAF5EC] border border-[#E8DEC9] text-xs font-mono text-[#534A43] max-w-full [overflow-wrap:anywhere]"
              >
                {tag}
              </li>
            ))}
          </ul>
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-2xl border border-dashed border-[#DFD2C0] bg-[#FAF7F2]/80 px-3.5 py-2.5">
            <p className="text-xs text-[#7D7066] leading-relaxed [text-wrap:pretty]">
              暂无永久外貌词。上传角色参考图后可自动提取，生图时保持同脸与发色稳定。
            </p>
            {onOpenRefDrawer && (
              <button
                type="button"
                data-testid="persona-open-ref-btn"
                onClick={onOpenRefDrawer}
                className={`shrink-0 inline-flex items-center gap-1.5 min-h-8 px-3 py-1 rounded-xl bg-white hover:bg-[#FCEEE8] border border-[#E2D6C5] hover:border-[#C86D4E] text-xs font-semibold text-[#B35B3D] cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <ImageIcon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>管理参考图</span>
              </button>
            )}
          </div>
        )}
      </div>

      {/* Full Persona Body (Flat, Light Reading Layout — Verbatim, No Trimming) */}
      <div className="space-y-2.5 pt-4 border-t border-[#EFE8DC]">
        <h3 className="text-xs font-semibold text-[#6E6259] inline-flex items-center gap-1.5">
          <FileText className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
          <span>完整人设正文</span>
        </h3>

        {hasPersonaText ? (
          <div
            data-testid="persona-readonly-text"
            className="whitespace-pre-wrap break-words leading-relaxed text-[14.5px] text-[#3E352E] [text-wrap:pretty]"
          >
            {character.persona_text}
          </div>
        ) : (
          <p className="text-sm text-[#8C7F74]">
            暂未填写人设正文，点击右上角「编辑档案」即可补充角色设定、性格与背景故事。
          </p>
        )}
      </div>
    </article>
  );
}

export default CharacterPersonaView;
