import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  ArrowUpRight,
  Calendar,
  CalendarHeart,
  Check,
  ChevronDown,
  ChevronUp,
  CloudSun,
  Crosshair,
  Edit3,
  Footprints,
  GitCompareArrows,
  History,
  Loader2,
  Lock,
  MapPin,
  MessageCircle,
  Moon,
  PauseCircle,
  Shirt,
  Star,
  X,
} from 'lucide-react';
import { StorybookAvatar } from '../StorybookAvatar';
import { CHARACTER_ARCHIVE_COPY } from '../../lib/characterArchive';
import type { Character, ScheduleSlot } from '../../lib/types';
import {
  classifySlotMood,
  formatHourMinute,
  formatSlotTimeRange,
  groupHoursByPeriod,
  isSlotNow,
  isSlotPast,
  pickCurrentAndNextSlot,
  resolveSlotSleepBadge,
  type SlotSleepBadgeKind,
  type TimePeriodKey,
} from './scheduleHelpers';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const WEATHER_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3F5872]';
const SAGE_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4C6E5A]';

const PERIOD_SHORT_LABEL: Record<TimePeriodKey, string> = {
  dawn: '凌晨',
  morning: '晨间',
  afternoon: '午后',
  evening: '傍晚',
  night: '夜间',
};

export interface NowSpotlightCardProps {
  character: Character;
  selectedDate: string;
  todayStr: string;
  isToday: boolean;
  nowMinutes: number;
  currentHour: number;
  currentMinute: number | null;
  slots: ScheduleSlot[];
  revisionCount: number;
  onOpenRevisions?: () => void;
  weatherText: string;
  rawWeatherValue?: string;
  savingWeather?: boolean;
  onSaveWeather: (nextWeather: string) => void | boolean | Promise<boolean | void>;
  outfitLabel: string;
  isOutfitLocked: boolean;
  outfitPopoverOpen?: boolean;
  onOpenOutfitPopover: () => void;
  userBadgeName: string;
  resolveLocationLabel: (
    roomId?: string | null,
    placeName?: string | null,
    roomName?: string | null,
  ) => string;
  invitingSlotId?: number | null;
  onInviteSlot?: (slot: ScheduleSlot) => void | Promise<void>;
  onJumpToHour?: (hour: number) => void;
  onJumpToNow?: () => void;
}

export function NowSpotlightCard({
  character,
  selectedDate,
  todayStr,
  isToday,
  nowMinutes,
  currentHour,
  currentMinute,
  slots,
  revisionCount,
  onOpenRevisions,
  weatherText,
  rawWeatherValue,
  savingWeather = false,
  onSaveWeather,
  outfitLabel,
  isOutfitLocked,
  outfitPopoverOpen = false,
  onOpenOutfitPopover,
  userBadgeName,
  resolveLocationLabel,
  invitingSlotId = null,
  onInviteSlot,
  onJumpToHour,
  onJumpToNow,
}: NowSpotlightCardProps) {
  const [editingWeather, setEditingWeather] = useState(false);
  const [weatherDraft, setWeatherDraft] = useState('');
  const [weatherError, setWeatherError] = useState<string | null>(null);
  const weatherInputRef = useRef<HTMLInputElement | null>(null);
  const weatherInputId = useId();
  const weatherErrorId = useId();

  // Exit inline weather editing cleanly when switching date or character
  useEffect(() => {
    setEditingWeather(false);
    setWeatherError(null);
  }, [selectedDate, character.id]);

  // Focus inline weather input once opened
  useEffect(() => {
    if (editingWeather) {
      weatherInputRef.current?.focus();
    }
  }, [editingWeather]);

  const { current: currentSlot, next: nextSlot } = useMemo(
    () => pickCurrentAndNextSlot(slots, nowMinutes, isToday),
    [slots, nowMinutes, isToday],
  );

  // Summary metrics for non-today overview & 24h mini strip
  const dayStats = useMemo(() => {
    let userDates = 0;
    let locked = 0;
    let firstActiveSlot: ScheduleSlot | null = null;
    for (const s of slots) {
      if (s.companion_with.includes('user')) userDates += 1;
      if (s.locked_by_user) locked += 1;
      if (!firstActiveSlot && classifySlotMood(s.activity, s.place_id, s.sleep_state) !== 'sleep') {
        firstActiveSlot = s;
      }
    }
    return {
      total: slots.length,
      userDates,
      locked,
      highlightSlot: firstActiveSlot ?? slots[0] ?? null,
    };
  }, [slots]);

  // Map slots per hour for desktop 24h mini navigation strip
  const slotsByHour = useMemo(() => {
    const map = new Map<number, ScheduleSlot[]>();
    for (const s of slots) {
      const list = map.get(s.hour) ?? [];
      list.push(s);
      map.set(s.hour, list);
    }
    return map;
  }, [slots]);

  const periodAnchors = useMemo(() => {
    if (slots.length === 0) return [];
    const uniqueHours = Array.from(slotsByHour.keys())
      .toSorted((a, b) => a - b)
      .map((hour) => ({ hour }));
    return groupHoursByPeriod(uniqueHours).map((group) => {
      const hours = group.items.map((item) => item.hour);
      const hasNow =
        isToday && currentHour >= 0 && hours.includes(currentHour);
      const hasUserDate = hours.some((h) =>
        (slotsByHour.get(h) ?? []).some((s) => s.companion_with.includes('user')),
      );
      const targetHour = hasNow ? currentHour : hours[0];
      return {
        key: group.meta.key,
        label: PERIOD_SHORT_LABEL[group.meta.key] ?? group.meta.label,
        targetHour,
        hasNow,
        hasUserDate,
      };
    });
  }, [slots.length, slotsByHour, isToday, currentHour]);

  const isArchived = !character.enabled;
  const isWalking = !isArchived && isToday && Boolean(character.transit);
  const currentSleepBadge: SlotSleepBadgeKind = useMemo(() => {
    if (isArchived || !isToday) return null;
    if (currentSlot) return resolveSlotSleepBadge(currentSlot);
    if (character.sleep_state === 'asleep' || character.sleep_state === 'drowsy') {
      return character.sleep_state;
    }
    return null;
  }, [isArchived, isToday, currentSlot, character.sleep_state]);
  const currentSlotHasUserDate = Boolean(
    currentSlot && currentSlot.companion_with.includes('user'),
  );
  const canInviteCurrent = Boolean(
    !isArchived && isToday && currentSlot && !currentSlotHasUserDate && onInviteSlot,
  );
  const isInvitingCurrent = Boolean(
    currentSlot && invitingSlotId !== null && invitingSlotId === currentSlot.id,
  );

  // Location shown in the spotlight core
  const activeRoomId = isToday
    ? (currentSlot?.room_id ?? character.room_id ?? null)
    : (dayStats.highlightSlot?.room_id ?? null);
  const activeLocationLabel = isToday
    ? currentSlot
      ? resolveLocationLabel(
          currentSlot.room_id,
          currentSlot.place_name,
          currentSlot.room_name,
        )
      : resolveLocationLabel(
          character.room_id,
          character.place_name,
          character.room_name,
        )
    : dayStats.highlightSlot
      ? resolveLocationLabel(
          dayStats.highlightSlot.room_id,
          dayStats.highlightSlot.place_name,
          dayStats.highlightSlot.room_name,
        )
      : null;

  // Target room for the quick-action "去房间找她" link
  const quickRoomId =
    (isToday ? character.transit?.to_room_id : null) ??
    activeRoomId ??
    character.room_id ??
    null;

  const nextLocationLabel = nextSlot
    ? resolveLocationLabel(nextSlot.room_id, nextSlot.place_name, nextSlot.room_name)
    : '';

  const displayWeather = weatherText.trim() || '晴朗微风';
  const displayOutfit = outfitLabel.trim() || '日常舒适穿搭';

  const handleStartWeatherEdit = () => {
    setWeatherDraft(rawWeatherValue ?? weatherText ?? '');
    setWeatherError(null);
    setEditingWeather(true);
  };

  const handleCancelWeatherEdit = () => {
    setEditingWeather(false);
    setWeatherError(null);
  };

  const handleSubmitWeather = async () => {
    if (savingWeather) return;
    const trimmed = weatherDraft.trim();
    if (!trimmed) {
      setWeatherError('请输入天气描述');
      return;
    }
    if (trimmed.length > 24) {
      setWeatherError('天气描述最多 24 个字');
      return;
    }
    setWeatherError(null);
    try {
      const result = await onSaveWeather(trimmed);
      if (result !== false) {
        setEditingWeather(false);
      }
    } catch {
      // Keep editor open on failed save so draft is preserved
    }
  };

  const statusBadge = (() => {
    if (isArchived) {
      return (
        <span
          data-testid="spotlight-archived-badge"
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#EAE4DA] border border-[#DBD2C4] text-[#594F46] text-[11px] font-semibold"
        >
          <PauseCircle className="w-3 h-3 shrink-0 text-[#7A6E63]" aria-hidden="true" />
          <span>{CHARACTER_ARCHIVE_COPY.archivedBadge}</span>
        </span>
      );
    }
    if (isWalking && character.transit) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#E9F3EC] border border-[#C5DEC9] text-[#2F6346] text-[11px] font-semibold">
          <Footprints className="w-3 h-3 shrink-0" aria-hidden="true" />
          <span className="truncate max-w-[140px]">
            行走中 · 往{character.transit.to_room_name}
          </span>
        </span>
      );
    }
    if (isToday && currentHour >= 0) {
      return (
        <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F0CFC0] text-[#B35B3D] text-[11px] font-semibold tabular-nums">
          <span className="relative inline-flex w-2 h-2 shrink-0" aria-hidden="true">
            <span className="motion-safe:animate-ping absolute inline-flex h-full w-full rounded-full bg-[#C86D4E]/60" />
            <span className="relative inline-flex rounded-full w-2 h-2 bg-[#C86D4E]" />
          </span>
          <span>此刻 {formatHourMinute(currentHour, currentMinute ?? 0)}</span>
        </span>
      );
    }
    const isPastDate = selectedDate < todayStr;
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#F4EFE6] border border-[#E5DBCC] text-[#6E6259] text-[11px] font-semibold tabular-nums">
        <Calendar className="w-3 h-3 shrink-0 text-[#8C7F74]" aria-hidden="true" />
        <span>{isPastDate ? '历史日期' : '未来日程'}</span>
      </span>
    );
  })();

  const hourCells = useMemo(() => Array.from({ length: 24 }, (_, h) => h), []);

  return (
    <section
      data-testid="now-spotlight-card"
      className="bg-[#FFFDFA] border border-[#E8DFD3] rounded-3xl p-4 sm:p-4.5 shadow-[0_6px_22px_rgba(44,37,32,0.05)] space-y-3.5 min-w-0"
    >
      {/* Top Row: Avatar + Name + Status Badge + Revision Count */}
      <div className="flex items-start justify-between gap-2.5 min-w-0">
        <div className="flex items-center gap-3 min-w-0 flex-1">
          <div className={isArchived ? 'shrink-0 opacity-80 grayscale-[25%]' : 'shrink-0'}>
            <StorybookAvatar
              char={character}
              size={48}
              moodWhisper={isArchived ? undefined : character.mood_whisper}
              showMoodDot={!isArchived}
            />
          </div>
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              <h2 className="text-base font-bold tracking-tight text-[#2C2520] truncate">
                {character.name}
              </h2>
              {statusBadge}
            </div>
            {!isArchived && character.mood_whisper?.trim() && (
              <p className="text-[11px] text-[#7D6E62] truncate">
                心声：{character.mood_whisper.trim()}
              </p>
            )}
          </div>
        </div>

        {revisionCount > 0 &&
          (onOpenRevisions ? (
            <button
              type="button"
              data-testid="schedule-revision-summary-btn"
              onClick={onOpenRevisions}
              className={`shrink-0 inline-flex items-center gap-1 min-h-7 px-2.5 py-1 rounded-full bg-[#FDF6E4] hover:bg-[#FAEBC6] border border-[#EFE0B8] text-[11px] font-semibold text-[#946118] motion-safe:transition-colors cursor-pointer tabular-nums ${FOCUS_RING}`}
            >
              <GitCompareArrows className="w-3 h-3 shrink-0" aria-hidden="true" />
              <span>{isToday ? `今日 ${revisionCount} 次变动` : `${revisionCount} 次变动`}</span>
            </button>
          ) : (
            <span className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FDF6E4] border border-[#EFE0B8] text-[11px] font-semibold text-[#946118] tabular-nums">
              <GitCompareArrows className="w-3 h-3 shrink-0" aria-hidden="true" />
              <span>{isToday ? `今日 ${revisionCount} 次变动` : `${revisionCount} 次变动`}</span>
            </span>
          ))}
      </div>

      {/* Core Spotlight Area: Location Pill + Current Activity + Next Preview */}
      <div className="rounded-2xl bg-[#FAF6F0] border border-[#EFE7DB] p-3.5 space-y-2.5 min-w-0">
        {isToday ? (
          <>
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              {!isArchived && activeRoomId && activeLocationLabel ? (
                <Link
                  to={`/room/${encodeURIComponent(activeRoomId)}`}
                  data-testid="spotlight-location-link"
                  className={`inline-flex items-center gap-1 max-w-full px-2.5 py-1 rounded-full bg-[#E8F3EC] hover:bg-[#D9EBDF] border border-[#C6DEC9] text-[#2C553E] text-xs font-semibold motion-safe:transition-colors ${SAGE_FOCUS_RING}`}
                >
                  <MapPin className="w-3.5 h-3.5 shrink-0 text-[#4C7A60]" aria-hidden="true" />
                  <span className="truncate">{activeLocationLabel}</span>
                  <ArrowUpRight className="w-3 h-3 shrink-0 opacity-70" aria-hidden="true" />
                </Link>
              ) : activeLocationLabel ? (
                <span
                  className={`inline-flex items-center gap-1 max-w-full px-2.5 py-1 rounded-full border text-xs font-semibold ${
                    isArchived
                      ? 'bg-[#EFEAE2] border-[#DDD4C7] text-[#594F46]'
                      : 'bg-[#E8F3EC] border-[#C6DEC9] text-[#2C553E]'
                  }`}
                >
                  <MapPin
                    className={`w-3.5 h-3.5 shrink-0 ${
                      isArchived ? 'text-[#7A6E63]' : 'text-[#4C7A60]'
                    }`}
                    aria-hidden="true"
                  />
                  <span className="truncate">{activeLocationLabel}</span>
                </span>
              ) : null}

              {!isArchived && character.same_room_as_user && (
                <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F0CFC0] text-[#B35B3D] text-[10px] font-semibold">
                  与你同房
                </span>
              )}

              {currentSlotHasUserDate && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FEF3DF] border border-[#E8C589] text-[#9A5B14] text-[10px] font-bold">
                  <Star className="w-2.5 h-2.5 fill-current shrink-0" aria-hidden="true" />
                  <span>和{userBadgeName}约好了</span>
                </span>
              )}

              {currentSleepBadge === 'asleep' && (
                <span
                  data-testid="spotlight-sleep-badge"
                  data-sleep-badge="asleep"
                  title="此刻正在熟睡"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#E9EFF7] border border-[#C8D7EA] text-[#354E6E] text-[10px] font-semibold shrink-0"
                >
                  <Moon className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                  <span>熟睡</span>
                </span>
              )}

              {currentSleepBadge === 'drowsy' && (
                <span
                  data-testid="spotlight-sleep-badge"
                  data-sleep-badge="drowsy"
                  title="有些犯困或准备休息，发消息仍可正常聊天"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#F4EFF7] border border-[#DFD4E7] text-[#68537A] text-[10px] font-medium shrink-0"
                >
                  <span
                    aria-hidden="true"
                    className="w-1.5 h-1.5 rounded-full bg-[#927AA6] shrink-0"
                  />
                  <span>准备睡 / 犯困</span>
                </span>
              )}
            </div>

            <div className="space-y-1 min-w-0">
              <p className="text-sm sm:text-[15px] font-semibold text-[#2C2520] leading-snug break-words">
                {isArchived
                  ? currentSlot?.activity || '已停用封存 · 活动已暂停'
                  : currentSlot?.activity ||
                    character.activity_text?.trim() ||
                    '正在小镇里享受片刻时光'}
              </p>
              {currentSlot?.detail_note?.trim() ? (
                <p className="text-xs text-[#6E6259] leading-relaxed line-clamp-2 break-words">
                  {currentSlot.detail_note.trim()}
                </p>
              ) : slots.length === 0 ? (
                <p className="text-[11px] text-[#6E6259]">
                  {isArchived
                    ? '已停用封存 · 今日日程已暂停，重新启用后即可生成。'
                    : '今日 24 小时日程尚未生成，可在时间轴区一键生成。'}
                </p>
              ) : null}
            </div>
          </>
        ) : (
          <div className="space-y-1.5 min-w-0">
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-[#534A43]">
              <span className="font-semibold text-[#2C2520] tabular-nums">{selectedDate}</span>
              <span aria-hidden="true">·</span>
              {dayStats.total > 0 ? (
                <span className="tabular-nums">
                  共 {dayStats.total} 段日程
                  {dayStats.userDates > 0 ? ` · 已约 ${dayStats.userDates} 段` : ''}
                  {dayStats.locked > 0 ? ` · 已锁 ${dayStats.locked} 段` : ''}
                </span>
              ) : (
                <span className="text-[#8C7F74]">当日暂无日程安排</span>
              )}
            </div>
            {dayStats.highlightSlot && (
              <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                {!isArchived && activeRoomId && activeLocationLabel ? (
                  <Link
                    to={`/room/${encodeURIComponent(activeRoomId)}`}
                    className={`inline-flex items-center gap-1 max-w-full px-2 py-0.5 rounded-full bg-[#E8F3EC] hover:bg-[#D9EBDF] border border-[#C6DEC9] text-[#2C553E] text-[11px] font-semibold motion-safe:transition-colors ${SAGE_FOCUS_RING}`}
                  >
                    <MapPin className="w-3 h-3 shrink-0 text-[#4C7A60]" aria-hidden="true" />
                    <span className="truncate">{activeLocationLabel}</span>
                  </Link>
                ) : activeLocationLabel ? (
                  <span className="inline-flex items-center gap-1 max-w-full px-2 py-0.5 rounded-full bg-[#EFEAE2] border border-[#DDD4C7] text-[#594F46] text-[11px] font-semibold">
                    <MapPin className="w-3 h-3 shrink-0 text-[#7A6E63]" aria-hidden="true" />
                    <span className="truncate">{activeLocationLabel}</span>
                  </span>
                ) : null}
                <span className="text-xs text-[#5E5248] truncate min-w-0 flex-1">
                  {formatSlotTimeRange(dayStats.highlightSlot)} · {dayStats.highlightSlot.activity}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Next-up Preview Bar */}
        {nextSlot && (
          <div className="pt-2 border-t border-[#EBE1D3] min-w-0">
            {onJumpToHour ? (
              <button
                type="button"
                onClick={() => onJumpToHour(nextSlot.hour)}
                className={`w-full flex items-center gap-1.5 text-left text-xs text-[#5E5248] hover:text-[#B35B3D] motion-safe:transition-colors cursor-pointer rounded-lg py-0.5 min-w-0 ${FOCUS_RING}`}
              >
                <span className="shrink-0 px-1.5 py-0.5 rounded-md bg-white border border-[#E6DACB] text-[10px] font-semibold text-[#8C7B6B]">
                  接下来
                </span>
                <span className="shrink-0 font-semibold tabular-nums text-[#2C2520]">
                  {formatSlotTimeRange(nextSlot)}
                </span>
                <span className="truncate min-w-0 flex-1">
                  · {nextLocationLabel} · {nextSlot.activity}
                </span>
                <ArrowRight className="w-3 h-3 shrink-0 opacity-60" aria-hidden="true" />
              </button>
            ) : (
              <div className="flex items-center gap-1.5 text-xs text-[#5E5248] min-w-0">
                <span className="shrink-0 px-1.5 py-0.5 rounded-md bg-white border border-[#E6DACB] text-[10px] font-semibold text-[#8C7B6B]">
                  接下来
                </span>
                <span className="shrink-0 font-semibold tabular-nums text-[#2C2520]">
                  {formatSlotTimeRange(nextSlot)}
                </span>
                <span className="truncate min-w-0 flex-1">
                  · {nextLocationLabel} · {nextSlot.activity}
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Atmosphere & Outfit Compact Row */}
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        {editingWeather ? (
          <div className="w-full space-y-1">
            <div
              data-testid="schedule-weather-badge"
              className="flex flex-wrap items-center gap-1.5 max-w-full px-2.5 py-1.5 rounded-2xl bg-[#EEF5F7] border border-[#BFD9E3] text-xs text-[#2F5B6B]"
            >
              <CloudSun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <label htmlFor={weatherInputId} className="visually-hidden">
                编辑小镇天气（最多 24 字）
              </label>
              <input
                ref={weatherInputRef}
                id={weatherInputId}
                type="text"
                data-testid="schedule-weather-input"
                value={weatherDraft}
                maxLength={24}
                aria-invalid={Boolean(weatherError)}
                aria-describedby={weatherError ? weatherErrorId : undefined}
                onChange={(e) => {
                  setWeatherDraft(e.target.value);
                  if (weatherError) setWeatherError(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                    void handleSubmitWeather();
                  } else if (e.key === 'Escape') {
                    e.preventDefault();
                    handleCancelWeatherEdit();
                  }
                }}
                placeholder="如：晴朗微凉、小雨微湿"
                className={`flex-1 min-w-[120px] px-2 py-1 rounded-lg bg-white border border-[#C9DFE8] text-base sm:text-xs text-[#2C2520] ${WEATHER_FOCUS_RING}`}
              />
              <button
                type="button"
                data-testid="schedule-weather-save-btn"
                disabled={savingWeather}
                onClick={() => void handleSubmitWeather()}
                className={`inline-flex items-center gap-1 min-h-7 px-2.5 py-1 rounded-lg bg-[#3F5872] hover:bg-[#32475D] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer ${WEATHER_FOCUS_RING}`}
              >
                {savingWeather ? (
                  <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Check className="w-3 h-3" aria-hidden="true" />
                )}
                <span>保存</span>
              </button>
              <button
                type="button"
                data-testid="schedule-weather-cancel-btn"
                disabled={savingWeather}
                onClick={handleCancelWeatherEdit}
                aria-label="取消修改天气"
                className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1 rounded-lg text-[#5C7484] hover:bg-white/75 cursor-pointer ${WEATHER_FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
            {weatherError && (
              <p
                id={weatherErrorId}
                role="alert"
                className="text-[11px] text-[#B83A33] pl-2"
              >
                {weatherError}
              </p>
            )}
          </div>
        ) : (
          <button
            type="button"
            data-testid="schedule-weather-badge"
            onClick={handleStartWeatherEdit}
            title="点击编辑小镇天气（最多 24 字）"
            className={`inline-flex items-center gap-1.5 min-h-8 max-w-full px-3 py-1 rounded-full bg-[#EEF5F7] hover:bg-[#E2EFF3] border border-[#D3E5EC] text-xs font-medium text-[#2F5B6B] motion-safe:transition-colors cursor-pointer ${WEATHER_FOCUS_RING}`}
          >
            <CloudSun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span className="truncate max-w-[165px] sm:max-w-[200px]">{displayWeather}</span>
            <Edit3 className="w-3 h-3 opacity-60 shrink-0" aria-hidden="true" />
          </button>
        )}

        <button
          type="button"
          data-testid="schedule-outfit-badge"
          aria-expanded={outfitPopoverOpen}
          aria-haspopup="dialog"
          onClick={onOpenOutfitPopover}
          title={
            isOutfitLocked
              ? '今日穿搭已锁定，点击查看详情或换装'
              : '点击查看今日穿搭详情、锁定或快捷换装'
          }
          className={`inline-flex items-center gap-1.5 min-h-8 max-w-full px-3 py-1 rounded-full border text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
            outfitPopoverOpen
              ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#A45035] ring-1 ring-[#C86D4E]/20'
              : 'bg-[#FDF3EE] hover:bg-[#FAE7DE] border-[#F2D9CC] text-[#A45035]'
          }`}
        >
          <Shirt className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span className="truncate max-w-[165px] sm:max-w-[200px]">{displayOutfit}</span>
          {isOutfitLocked && (
            <>
              <Lock
                className="w-3 h-3 shrink-0 text-[#3F5872]"
                aria-hidden="true"
              />
              <span className="visually-hidden">（已锁定）</span>
            </>
          )}
          {outfitPopoverOpen ? (
            <ChevronUp className="w-3.5 h-3.5 shrink-0 opacity-70" aria-hidden="true" />
          ) : (
            <ChevronDown className="w-3.5 h-3.5 shrink-0 opacity-70" aria-hidden="true" />
          )}
        </button>
      </div>

      {/* One-handed Quick Action Pills (36px height, zero overflow at 390px) */}
      <div className="flex flex-wrap items-center gap-2">
        {!isArchived && quickRoomId && (
          <Link
            to={`/room/${encodeURIComponent(quickRoomId)}`}
            data-testid="spotlight-go-room-link"
            className={`min-h-9 flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#5E836D] hover:bg-[#4E705C] text-white text-xs font-semibold shadow-2xs motion-safe:transition-colors whitespace-nowrap ${SAGE_FOCUS_RING}`}
          >
            <MapPin className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>去房间找她</span>
          </Link>
        )}

        <Link
          to={`/phone/${encodeURIComponent(character.id)}`}
          data-testid="spotlight-message-link"
          className={`min-h-9 flex-1 sm:flex-initial inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-semibold motion-safe:transition-colors whitespace-nowrap ${FOCUS_RING} ${
            isArchived
              ? 'bg-[#F3EFE8] hover:bg-[#EAE3D8] border-[#DDD3C4] text-[#534A43]'
              : 'bg-white hover:bg-[#FAF6F0] border-[#E3D7C8] hover:border-[#C86D4E] text-[#3F3630] hover:text-[#B35B3D]'
          }`}
        >
          {isArchived ? (
            <History className="w-3.5 h-3.5 shrink-0 text-[#7A6E63]" aria-hidden="true" />
          ) : (
            <MessageCircle className="w-3.5 h-3.5 shrink-0 text-[#C86D4E]" aria-hidden="true" />
          )}
          <span>
            {isArchived
              ? CHARACTER_ARCHIVE_COPY.heroArchivedMessageLabel
              : CHARACTER_ARCHIVE_COPY.heroActiveMessageLabel}
          </span>
        </Link>

        {canInviteCurrent && currentSlot && (
          <button
            type="button"
            data-testid="spotlight-invite-now-btn"
            disabled={isInvitingCurrent}
            onClick={() => void onInviteSlot?.(currentSlot)}
            className={`min-h-9 inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#FFF4EE] hover:bg-[#C86D4E] border border-[#EBC6B5] hover:border-[#C86D4E] text-[#B35B3D] hover:text-white text-xs font-semibold motion-safe:transition-colors whitespace-nowrap cursor-pointer disabled:opacity-55 ${FOCUS_RING}`}
          >
            {isInvitingCurrent ? (
              <Loader2 className="w-3.5 h-3.5 shrink-0 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <CalendarHeart className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span>{isInvitingCurrent ? '锁定中…' : '约她一起'}</span>
          </button>
        )}
      </div>

      {/* Desktop-only 24h Mini Period Jump Strip */}
      {slots.length > 0 && (
        <div className="hidden lg:block pt-3 border-t border-[#EFE7DB] space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold text-[#6E6259]">24h 时段导航</span>
            {isToday && currentHour >= 0 && onJumpToNow && (
              <button
                type="button"
                data-testid="schedule-jump-now-btn"
                onClick={onJumpToNow}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FCEEE8] hover:bg-[#F7DFD4] border border-[#F0CFC0] text-[11px] font-semibold text-[#B35B3D] motion-safe:transition-colors cursor-pointer tabular-nums ${FOCUS_RING}`}
              >
                <Crosshair className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>定位此刻</span>
              </button>
            )}
          </div>

          {/* Period Quick-Jump Chips */}
          {periodAnchors.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              {periodAnchors.map((anchor) => (
                <button
                  key={anchor.key}
                  type="button"
                  onClick={() => onJumpToHour?.(anchor.targetHour)}
                  className={`min-h-7 inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border text-[11px] font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
                    anchor.hasNow
                      ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] font-semibold'
                      : 'bg-[#FAF6F0] hover:bg-[#F3ECE1] border-[#E6DDD0] text-[#5E5248]'
                  }`}
                >
                  <span>{anchor.label}</span>
                  {anchor.hasUserDate && (
                    <span
                      aria-hidden="true"
                      className="w-1.5 h-1.5 rounded-full bg-[#D9822B]"
                    />
                  )}
                </button>
              ))}
            </div>
          )}

          {/* 24-Hour Mini Grid (4×6 on lg, 3×8 on xl so every cell stays ≥29×24px with zero overflow) */}
          <div
            role="group"
            aria-label="24 小时快捷跳转刻度"
            className="grid grid-cols-6 xl:grid-cols-8 gap-1"
          >
            {hourCells.map((hour) => {
              const hourSlots = slotsByHour.get(hour) ?? [];
              const hasSlots = hourSlots.length > 0;
              const isHourNow =
                isToday && hourSlots.some((s) => isSlotNow(s, nowMinutes, isToday));
              const isHourPast =
                isToday &&
                hasSlots &&
                hourSlots.every((s) => isSlotPast(s, nowMinutes, isToday));
              const hasUserDate = hourSlots.some((s) =>
                s.companion_with.includes('user'),
              );
              const primaryMood = hasSlots
                ? classifySlotMood(
                    hourSlots[0].activity,
                    hourSlots[0].place_id,
                    hourSlots[0].sleep_state,
                  )
                : null;
              const primarySleepBadge = hasSlots ? resolveSlotSleepBadge(hourSlots[0]) : null;
              const primaryActivity = hourSlots[0]?.activity ?? '';

              let cellTone = 'bg-[#F5F0E8] border-[#E8E0D5] text-[#9A8E83]';
              if (isHourNow) {
                cellTone =
                  'bg-[#C86D4E] border-[#B35B3D] text-white font-bold shadow-2xs ring-2 ring-[#C86D4E]/30';
              } else if (hasUserDate) {
                cellTone =
                  'bg-[#FEF1D6] hover:bg-[#FDE4B4] border-[#E4B865] text-[#8E5612] font-semibold';
              } else if (primarySleepBadge === 'asleep') {
                cellTone =
                  'bg-[#E9EFF7] hover:bg-[#DCE6F3] border-[#C8D7EA] text-[#354E6E]';
              } else if (primarySleepBadge === 'drowsy') {
                cellTone =
                  'bg-[#F4EFF7] hover:bg-[#EAE1F1] border-[#DFD4E7] text-[#68537A]';
              } else if (primaryMood === 'outing') {
                cellTone =
                  'bg-[#EDF5EF] hover:bg-[#DCECE1] border-[#CBE0D1] text-[#355A44]';
              } else if (hasSlots) {
                cellTone =
                  'bg-[#FFFDFA] hover:bg-[#F7EFE4] border-[#E5DACB] text-[#5C5047]';
              }

              const ariaDescParts = [formatHourMinute(hour, 0)];
              if (primaryActivity) ariaDescParts.push(primaryActivity);
              if (primarySleepBadge === 'asleep') ariaDescParts.push('熟睡');
              else if (primarySleepBadge === 'drowsy') ariaDescParts.push('准备睡 / 犯困');
              if (isHourNow) ariaDescParts.push('此刻');
              if (hasUserDate) ariaDescParts.push(`和${userBadgeName}约好了`);

              return (
                <button
                  key={hour}
                  type="button"
                  disabled={!hasSlots || !onJumpToHour}
                  onClick={() => onJumpToHour?.(hour)}
                  aria-label={`跳至 ${ariaDescParts.join(' · ')}`}
                  title={ariaDescParts.join(' · ')}
                  className={`relative min-h-6 flex items-center justify-center rounded-md border text-[10px] tabular-nums motion-safe:transition-colors ${FOCUS_RING} ${cellTone} ${
                    isHourPast && !isHourNow ? 'opacity-55 hover:opacity-100' : ''
                  } ${hasSlots && onJumpToHour ? 'cursor-pointer' : 'cursor-default opacity-40'}`}
                >
                  <span>{String(hour).padStart(2, '0')}</span>
                  {hasUserDate && !isHourNow && (
                    <span
                      aria-hidden="true"
                      className="absolute -top-0.5 -right-0.5 w-1.5 h-1.5 rounded-full bg-[#C86D4E]"
                    />
                  )}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[10px] text-[#8C7F74]">
            <span className="inline-flex items-center gap-1">
              <span aria-hidden="true" className="w-2 h-2 rounded-xs bg-[#C86D4E]" />
              <span>此刻</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <span
                aria-hidden="true"
                className="w-2 h-2 rounded-xs bg-[#FEF1D6] border border-[#E4B865]"
              />
              <span>已约</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <span
                aria-hidden="true"
                className="w-2 h-2 rounded-xs bg-[#EDF5EF] border border-[#CBE0D1]"
              />
              <span>外出</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <span
                aria-hidden="true"
                className="w-2 h-2 rounded-xs bg-[#F4EFF7] border border-[#DFD4E7]"
              />
              <span>犯困</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <span
                aria-hidden="true"
                className="w-2 h-2 rounded-xs bg-[#E9EFF7] border border-[#C8D7EA]"
              />
              <span>熟睡</span>
            </span>
          </div>
        </div>
      )}
    </section>
  );
}

export default NowSpotlightCard;
