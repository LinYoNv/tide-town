import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  ArrowUpRight,
  CalendarClock,
  CalendarHeart,
  ChevronDown,
  ChevronUp,
  Clock,
  GitCompareArrows,
  History,
  Layers,
  Loader2,
  Lock,
  MapPin,
  MessageCircle,
  Moon,
  MoonStar,
  MoreHorizontal,
  Sparkles,
  Star,
  Sun,
  Sunrise,
  Sunset,
  Users,
  X,
} from 'lucide-react';
import type {
  ScheduleInviteResponse,
  ScheduleRevision,
  ScheduleSlot,
} from '../../lib/types';
import {
  classifySlotMood,
  formatHourMinute,
  formatSlotTimeRange,
  groupHoursByPeriod,
  isSlotFutureOrCurrent,
  isSlotNow,
  isSlotPast,
  resolveSlotSleepBadge,
  type SlotSleepBadgeKind,
  type TimePeriodKey,
} from './scheduleHelpers';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const SAGE_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4C6E5A]';

export interface ScheduleHourGroup {
  hour: number;
  slots: ScheduleSlot[];
  isSplit: boolean;
}

export interface ScheduleTimelineViewProps {
  characterId: string;
  characterName: string;
  characterRoomId?: string | null;
  selectedDate: string;
  todayStr: string;
  isToday: boolean;
  nowMinutes: number;
  slots: ScheduleSlot[];
  revisionsByHour: Map<number, ScheduleRevision[]>;
  loading?: boolean;
  generating?: boolean;
  userRoomId: string | null;
  userBadgeName: string;
  charNameMap: Map<string, string>;
  resolveLocationLabel: (
    roomId?: string | null,
    placeName?: string | null,
    roomName?: string | null,
  ) => string;
  invitingSlotId?: number | null;
  inviteReadyBySlotId: Record<number, ScheduleInviteResponse>;
  /** Controlled past-slots expansion state; omit for built-in uncontrolled toggle (defaults to collapsed) */
  showPast?: boolean;
  onToggleShowPast?: (next: boolean) => void;
  onGenerateSchedule: () => void | Promise<void>;
  onInviteSlot: (slot: ScheduleSlot) => void | Promise<void>;
  onManageSlot: (slot: ScheduleSlot, hourGroup: ScheduleHourGroup) => void;
  onOpenRevisionDiff: (hour: number) => void;
  onDismissInviteBanner?: (slotId: number) => void;
  registerHourRef?: (hour: number, el: HTMLDivElement | null) => void;
  registerSubSlotRef?: (slotId: number, el: HTMLElement | null) => void;
}

interface PeriodVisualStyle {
  icon: ReactNode;
  badgeCls: string;
  lineCls: string;
}

function getPeriodVisual(key: TimePeriodKey): PeriodVisualStyle {
  switch (key) {
    case 'dawn':
      return {
        icon: <Moon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />,
        badgeCls: 'bg-[#EEF1F7] border-[#D9E0EE] text-[#556684]',
        lineCls: 'from-[#D9E0EE] to-transparent',
      };
    case 'morning':
      return {
        icon: <Sunrise className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />,
        badgeCls: 'bg-[#FDF3E7] border-[#F0D8BC] text-[#B36B2C]',
        lineCls: 'from-[#F0D8BC] to-transparent',
      };
    case 'afternoon':
      return {
        icon: <Sun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />,
        badgeCls: 'bg-[#FDF7E4] border-[#ECE0B6] text-[#9A6A1C]',
        lineCls: 'from-[#ECE0B6] to-transparent',
      };
    case 'evening':
      return {
        icon: <Sunset className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />,
        badgeCls: 'bg-[#FCEEE8] border-[#F2CFC0] text-[#B35B3D]',
        lineCls: 'from-[#F2CFC0] to-transparent',
      };
    case 'night':
      return {
        icon: <MoonStar className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />,
        badgeCls: 'bg-[#EDF1F8] border-[#D5DFEE] text-[#4C6080]',
        lineCls: 'from-[#D5DFEE] to-transparent',
      };
  }
}

function slotOverlapsRevision(slot: ScheduleSlot, rev: ScheduleRevision): boolean {
  const revStart = rev.start_minute;
  const revEnd = Math.min(60, rev.start_minute + rev.duration_minutes);
  return revStart < slot.end_minute && slot.start_minute < revEnd;
}

interface InviteReadyBannerProps {
  slot: ScheduleSlot;
  inviteRes: ScheduleInviteResponse;
  characterId: string;
  characterName: string;
  characterRoomId?: string | null;
  userRoomId: string | null;
  isSubSlot: boolean;
  onDismiss?: (slotId: number) => void;
}

function InviteReadyBanner({
  slot,
  inviteRes,
  characterId,
  characterName,
  characterRoomId,
  userRoomId,
  isSubSlot,
  onDismiss,
}: InviteReadyBannerProps) {
  const timeRange = formatSlotTimeRange(slot);
  const preferInPerson =
    inviteRes.invite_context.recommended_channel === 'in_person' && Boolean(userRoomId);
  const primaryHref =
    preferInPerson && userRoomId
      ? `/room/${encodeURIComponent(userRoomId)}?draft=${encodeURIComponent(inviteRes.suggested_opener)}`
      : `/phone/${encodeURIComponent(characterId)}?draft=${encodeURIComponent(inviteRes.suggested_opener)}`;
  const fallbackRoomId = characterRoomId || slot.room_id || null;

  const testIdReady = isSubSlot
    ? `schedule-subslot-invite-ready-${slot.hour}-${slot.start_minute}`
    : `schedule-invite-ready-${slot.hour}`;
  const testIdJump = isSubSlot
    ? `schedule-subslot-invite-jump-chat-${slot.hour}-${slot.start_minute}`
    : `schedule-invite-jump-chat-${slot.hour}`;

  return (
    <div
      data-testid={testIdReady}
      className="mt-2.5 rounded-2xl bg-[#FFF3EC] border border-[#EFCBB9] px-3 py-2.5 space-y-2 min-w-0"
    >
      <div className="flex items-start justify-between gap-2">
        <p className="text-xs text-[#5E3022] leading-relaxed break-words min-w-0 flex-1">
          已锁定 {timeRange}，带上这句话发给{characterName}吧：
          <span className="font-semibold">「{inviteRes.suggested_opener}」</span>
        </p>
        {onDismiss && (
          <button
            type="button"
            onClick={() => onDismiss(slot.id)}
            aria-label="收起邀约提示"
            className={`min-w-6 min-h-6 inline-flex items-center justify-center rounded-lg text-[#9E6B5A] hover:bg-white/70 shrink-0 cursor-pointer ${FOCUS_RING}`}
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Link
          to={primaryHref}
          data-testid={testIdJump}
          className={`min-h-8 inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold motion-safe:transition-colors ${FOCUS_RING}`}
        >
          <MessageCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span>{preferInPerson ? '去当面聊' : '发手机消息'}</span>
          <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        </Link>

        {preferInPerson ? (
          <Link
            to={`/phone/${encodeURIComponent(characterId)}?draft=${encodeURIComponent(inviteRes.suggested_opener)}`}
            className={`min-h-8 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-white hover:bg-[#FAF7F2] border border-[#E6D6C7] text-xs font-medium text-[#6E6259] motion-safe:transition-colors ${FOCUS_RING}`}
          >
            <span>发手机消息</span>
          </Link>
        ) : fallbackRoomId ? (
          <Link
            to={`/room/${encodeURIComponent(fallbackRoomId)}?draft=${encodeURIComponent(inviteRes.suggested_opener)}`}
            className={`min-h-8 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-white hover:bg-[#FAF7F2] border border-[#E6D6C7] text-xs font-medium text-[#6E6259] motion-safe:transition-colors ${FOCUS_RING}`}
          >
            <span>去当面聊</span>
          </Link>
        ) : null}
      </div>
    </div>
  );
}

interface SlotRowContentProps {
  slot: ScheduleSlot;
  hourGroup: ScheduleHourGroup;
  isSubSlot: boolean;
  isNow: boolean;
  isPast: boolean;
  canInvite: boolean;
  isRevised: boolean;
  isSleep: boolean;
  sleepBadge: SlotSleepBadgeKind;
  characterId: string;
  characterName: string;
  characterRoomId?: string | null;
  userRoomId: string | null;
  userBadgeName: string;
  charNameMap: Map<string, string>;
  resolveLocationLabel: ScheduleTimelineViewProps['resolveLocationLabel'];
  isInviting: boolean;
  inviteRes?: ScheduleInviteResponse;
  onInviteSlot: (slot: ScheduleSlot) => void | Promise<void>;
  onManageSlot: (slot: ScheduleSlot, hourGroup: ScheduleHourGroup) => void;
  onOpenRevisionDiff: (hour: number) => void;
  onDismissInviteBanner?: (slotId: number) => void;
}

/** Unified slot body shared by full-hour cards and 15-minute sub-slot tracks (zero JSX duplication). */
function SlotRowContent({
  slot,
  hourGroup,
  isSubSlot,
  isNow,
  isPast,
  canInvite,
  isRevised,
  isSleep,
  sleepBadge,
  characterId,
  characterName,
  characterRoomId,
  userRoomId,
  userBadgeName,
  charNameMap,
  resolveLocationLabel,
  isInviting,
  inviteRes,
  onInviteSlot,
  onManageSlot,
  onOpenRevisionDiff,
  onDismissInviteBanner,
}: SlotRowContentProps) {
  const timeRange = formatSlotTimeRange(slot);
  const locLabel = resolveLocationLabel(slot.room_id, slot.place_name, slot.room_name);
  const hasUserDate = slot.companion_with.includes('user');
  const otherCompanions = slot.companion_with.filter((cid) => cid !== 'user');
  const showInviteBtn = canInvite && !hasUserDate;

  const coord = isSubSlot ? `${slot.hour}-${slot.start_minute}` : `${slot.hour}`;
  const inviteTestId = `invite-slot-btn-${coord}`;
  const manageTestId = `slot-manage-btn-${coord}`;
  const userDateBadgeTestId = isSubSlot
    ? `schedule-subslot-user-date-badge-${coord}`
    : `schedule-user-date-badge-${slot.hour}`;
  const revisedBadgeTestId = isSubSlot
    ? `schedule-subslot-revised-badge-${coord}`
    : `schedule-revised-badge-${slot.hour}`;
  const sleepBadgeTestId = isSubSlot
    ? `schedule-subslot-sleep-badge-${coord}`
    : `schedule-sleep-badge-${slot.hour}`;

  return (
    <div className="min-w-0 flex-1">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-2 min-w-0">
        {/* Main Metadata + Activity */}
        <div className="min-w-0 flex-1 space-y-1.5">
          {/* Meta Pills Line */}
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            {isSubSlot && (
              <span
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-lg text-[11px] font-bold tabular-nums whitespace-nowrap ${
                  isNow
                    ? 'bg-[#C86D4E] text-white'
                    : 'bg-[#F3ECE2] text-[#3F3630]'
                }`}
              >
                <Clock className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>{timeRange}</span>
              </span>
            )}

            {isNow && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#C86D4E] text-white text-[10px] font-bold">
                <span>此刻</span>
              </span>
            )}

            {/* Clickable Location Capsule -> /room/:roomId */}
            {slot.room_id ? (
              <Link
                to={`/room/${encodeURIComponent(slot.room_id)}`}
                aria-label={`前往 ${locLabel}`}
                className={`inline-flex items-center gap-1 max-w-full px-2.5 py-0.5 rounded-full text-xs font-semibold motion-safe:transition-colors ${SAGE_FOCUS_RING} ${
                  isSleep
                    ? 'bg-[#E6ECF6] hover:bg-[#DAE4F2] text-[#455A79]'
                    : 'bg-[#ECF4EE] hover:bg-[#DDECE2] text-[#325943]'
                }`}
              >
                <MapPin className="w-3 h-3 shrink-0 opacity-80" aria-hidden="true" />
                <span className="truncate">{locLabel}</span>
                <ArrowUpRight className="w-2.5 h-2.5 shrink-0 opacity-60" aria-hidden="true" />
              </Link>
            ) : (
              <span
                className={`inline-flex items-center gap-1 max-w-full px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                  isSleep
                    ? 'bg-[#E6ECF6] text-[#455A79]'
                    : 'bg-[#ECF4EE] text-[#325943]'
                }`}
              >
                <MapPin className="w-3 h-3 shrink-0 opacity-80" aria-hidden="true" />
                <span className="truncate">{locLabel}</span>
              </span>
            )}

            {hasUserDate && (
              <span
                data-testid={userDateBadgeTestId}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FEF3DF] border border-[#E8C589] text-[#9A5B14] text-[11px] font-bold"
              >
                <Star className="w-3 h-3 fill-current shrink-0" aria-hidden="true" />
                <span>和{userBadgeName}约好了</span>
              </span>
            )}

            {sleepBadge === 'asleep' && (
              <span
                data-testid={sleepBadgeTestId}
                data-sleep-badge="asleep"
                title="当前时段正在熟睡"
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#E9EFF7] border border-[#C8D7EA] text-[#354E6E] text-[10px] font-semibold shrink-0"
              >
                <Moon className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                <span>熟睡</span>
              </span>
            )}

            {sleepBadge === 'drowsy' && (
              <span
                data-testid={sleepBadgeTestId}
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

            {slot.status === 'skipped' && (
              <span className="px-2 py-0.5 rounded-full bg-[#EFECE7] text-[#85786E] text-[10px] font-medium">
                已跳过
              </span>
            )}

            {/* Minimal Icon Indicators: Revised (clickable Diff) & Locked */}
            {isRevised && (
              <button
                type="button"
                data-testid={revisedBadgeTestId}
                onClick={() => onOpenRevisionDiff(slot.hour)}
                aria-label={`已改写 · 查看 ${timeRange} 修订对比`}
                title="查看该时段改写对比"
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FDF3E3] hover:bg-[#FAE6C5] border border-[#ECCF9B] text-[#9A5E14] text-[10px] font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <GitCompareArrows className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>已改写</span>
              </button>
            )}

            {slot.locked_by_user && (
              <span
                title="已锁定，重生成日程不会覆盖"
                className="inline-flex items-center justify-center w-5 h-5 rounded-full bg-[#ECF0F5] text-[#4C627A]"
              >
                <Lock className="w-2.5 h-2.5" aria-hidden="true" />
                <span className="visually-hidden">已锁定</span>
              </span>
            )}
          </div>

          {/* Activity Title */}
          <p
            className={`leading-snug break-words ${
              isSleep && !isNow
                ? 'text-xs sm:text-[13px] font-medium text-[#4A586E]'
                : isPast && !isNow
                  ? 'text-[13px] sm:text-sm font-medium text-[#4F463F]'
                  : 'text-sm font-semibold text-[#2C2520]'
            }`}
          >
            {slot.activity}
          </p>

          {/* Optional Detail Note */}
          {slot.detail_note && (
            <p
              className={`text-xs leading-relaxed break-words ${
                isSleep && !isNow ? 'text-[#677891]' : 'text-[#6E6259]'
              }`}
            >
              {slot.detail_note}
            </p>
          )}

          {/* Other Companions (non-user; user date already has warm amber star badge) */}
          {otherCompanions.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5 text-[11px] text-[#7A6B5D]">
              <Users className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>同行：</span>
              {otherCompanions.map((cid) => (
                <span
                  key={cid}
                  className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#EAE1D3] text-[#5C5047]"
                >
                  {charNameMap.get(cid) ?? cid}
                </span>
              ))}
            </div>
          )}

          {/* Execution Receipt */}
          {slot.execution_receipt && (
            <div className="text-[11px] text-[#4B705A] bg-[#F3F8F4] border border-[#DCECE0] rounded-xl px-2.5 py-1.5 break-words">
              执行回执：{slot.execution_receipt}
            </div>
          )}

          {/* Invite Ready Banner */}
          {inviteRes && (
            <InviteReadyBanner
              slot={slot}
              inviteRes={inviteRes}
              characterId={characterId}
              characterName={characterName}
              characterRoomId={characterRoomId}
              userRoomId={userRoomId}
              isSubSlot={isSubSlot}
              onDismiss={onDismissInviteBanner}
            />
          )}
        </div>

        {/* Right Compact Actions: Max 2 lightweight buttons ("约她一起" + "编辑 / ⋯") */}
        <div className="flex items-center justify-end gap-1.5 shrink-0 pt-0.5 sm:pt-0">
          {showInviteBtn && (
            <button
              type="button"
              data-testid={inviteTestId}
              aria-label={`约她一起 ${timeRange}`}
              disabled={isInviting}
              onClick={() => void onInviteSlot(slot)}
              className={`min-h-8 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FFF5EF] hover:bg-[#C86D4E] border border-[#ECC8B8] hover:border-[#C86D4E] text-[#B35B3D] hover:text-white text-xs font-semibold motion-safe:transition-colors whitespace-nowrap cursor-pointer disabled:opacity-55 ${FOCUS_RING}`}
            >
              {isInviting ? (
                <Loader2 className="w-3.5 h-3.5 shrink-0 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <CalendarHeart className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{isInviting ? '锁定中…' : '约她一起'}</span>
            </button>
          )}

          <button
            type="button"
            data-testid={manageTestId}
            aria-label={`编辑 ${timeRange}`}
            onClick={() => onManageSlot(slot, hourGroup)}
            className={`min-h-8 inline-flex items-center gap-1 px-2.5 py-1 rounded-full border text-xs font-medium motion-safe:transition-colors whitespace-nowrap cursor-pointer ${FOCUS_RING} ${
              isSleep && !isNow
                ? 'bg-white/75 hover:bg-white border-[#D6DFEC] text-[#566985] hover:text-[#2C2520]'
                : 'bg-[#FAF7F2] hover:bg-[#FCEEE8] border-[#E8E0D5] hover:border-[#E5BEAC] text-[#6E6259] hover:text-[#B35B3D]'
            }`}
          >
            <span>编辑</span>
            <MoreHorizontal className="w-3.5 h-3.5 opacity-75 shrink-0" aria-hidden="true" />
          </button>
        </div>
      </div>
    </div>
  );
}

export function ScheduleTimelineView({
  characterId,
  characterName,
  characterRoomId,
  selectedDate,
  todayStr,
  isToday,
  nowMinutes,
  slots,
  revisionsByHour,
  loading = false,
  generating = false,
  userRoomId,
  userBadgeName,
  charNameMap,
  resolveLocationLabel,
  invitingSlotId = null,
  inviteReadyBySlotId,
  showPast,
  onToggleShowPast,
  onGenerateSchedule,
  onInviteSlot,
  onManageSlot,
  onOpenRevisionDiff,
  onDismissInviteBanner,
  registerHourRef,
  registerSubSlotRef,
}: ScheduleTimelineViewProps) {
  const [internalShowPast, setInternalShowPast] = useState(false);

  // Reset uncontrolled past fold when switching character or date
  useEffect(() => {
    setInternalShowPast(false);
  }, [characterId, selectedDate]);

  const isPastExpanded = showPast !== undefined ? showPast : internalShowPast;
  const handleTogglePast = () => {
    const next = !isPastExpanded;
    if (showPast === undefined) {
      setInternalShowPast(next);
    }
    onToggleShowPast?.(next);
  };

  // Group raw slots into sorted hour buckets
  const hourGroups = useMemo<ScheduleHourGroup[]>(() => {
    if (slots.length === 0) return [];
    const byHour = new Map<number, ScheduleSlot[]>();
    for (const slot of slots) {
      const list = byHour.get(slot.hour) ?? [];
      list.push(slot);
      byHour.set(slot.hour, list);
    }
    return Array.from(byHour.entries())
      .toSorted(([ha], [hb]) => ha - hb)
      .map(([hour, list]) => {
        const ordered = list.toSorted(
          (a, b) => a.start_minute - b.start_minute || a.id - b.id,
        );
        const isSplit =
          ordered.length > 1 ||
          (ordered.length === 1 &&
            (ordered[0].start_minute !== 0 || ordered[0].duration_minutes !== 60));
        return { hour, slots: ordered, isSplit };
      });
  }, [slots]);

  // Split past vs current/upcoming hours for today's default fold
  const { pastGroups, activeGroups, pastSummary } = useMemo(() => {
    if (!isToday) {
      return { pastGroups: [] as ScheduleHourGroup[], activeGroups: hourGroups, pastSummary: null };
    }
    const past: ScheduleHourGroup[] = [];
    const active: ScheduleHourGroup[] = [];
    let pastRevisionCount = 0;
    let pastUserDateCount = 0;

    for (const group of hourGroups) {
      const allPast =
        group.slots.length > 0 &&
        group.slots.every((s) => isSlotPast(s, nowMinutes, isToday));
      if (allPast) {
        past.push(group);
        pastRevisionCount += (revisionsByHour.get(group.hour) ?? []).length;
        if (group.slots.some((s) => s.companion_with.includes('user'))) {
          pastUserDateCount += 1;
        }
      } else {
        active.push(group);
      }
    }

    if (past.length === 0) {
      return { pastGroups: past, activeGroups: active, pastSummary: null };
    }

    const firstHour = past[0].hour;
    const lastHour = past[past.length - 1].hour;
    const startText = formatHourMinute(firstHour, 0);
    const endText =
      lastHour + 1 <= 23 ? formatHourMinute(lastHour + 1, 0) : '24:00';

    return {
      pastGroups: past,
      activeGroups: active,
      pastSummary: {
        count: past.length,
        rangeText: `${startText} – ${endText}`,
        revisionCount: pastRevisionCount,
        userDateCount: pastUserDateCount,
      },
    };
  }, [hourGroups, isToday, nowMinutes, revisionsByHour]);

  // When past is expanded, group all hours together so a single period isn't duplicated
  const visibleGroups = useMemo(() => {
    if (!isToday || pastGroups.length === 0 || isPastExpanded) {
      return hourGroups;
    }
    return activeGroups;
  }, [isToday, pastGroups.length, isPastExpanded, hourGroups, activeGroups]);

  const periodGroups = useMemo(
    () => groupHoursByPeriod(visibleGroups),
    [visibleGroups],
  );

  // Loading skeleton
  if (loading && slots.length === 0) {
    return (
      <div className="space-y-3" aria-busy="true" aria-label="正在加载日程时间轴">
        {[1, 2, 3, 4].map((n) => (
          <div
            key={n}
            className="h-20 rounded-2xl bg-[#FFFDFA] border border-[#EAE1D3] motion-safe:animate-pulse"
          />
        ))}
      </div>
    );
  }

  // Empty state with warm storybook CTA
  if (slots.length === 0) {
    return (
      <div
        data-testid="schedule-empty-state"
        className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-8 sm:p-10 text-center space-y-3.5 shadow-[0_4px_18px_rgba(44,37,32,0.03)]"
      >
        <div className="w-12 h-12 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] mx-auto flex items-center justify-center">
          <CalendarClock className="w-6 h-6" aria-hidden="true" />
        </div>
        <div className="space-y-1.5">
          <h3 className="text-base font-bold text-[#2C2520]">
            {characterName}在 {selectedDate} 还没有日程手账
          </h3>
          <p className="text-xs text-[#6E6259] max-w-md mx-auto leading-relaxed">
            系统会结合她的人设作息、{isToday ? '今日' : '当日'}小镇天气与已有约定，为你铺开完整的 24 小时行踪。
          </p>
        </div>
        <button
          type="button"
          data-testid="schedule-empty-generate-btn"
          disabled={generating}
          onClick={() => void onGenerateSchedule()}
          className={`min-h-10 inline-flex items-center justify-center gap-1.5 px-5 py-2 rounded-full bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
        >
          {generating ? (
            <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
          ) : (
            <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
          )}
          <span>{generating ? '正在生成日程…' : isToday ? '生成今日日程' : '生成当日日程'}</span>
        </button>
      </div>
    );
  }

  return (
    <div data-testid="schedule-timeline" className="space-y-4 min-w-0">
      {/* Default Collapsed Past-Slots Summary Bar */}
      {isToday && pastSummary && (
        <button
          type="button"
          data-testid="schedule-past-toggle"
          aria-expanded={isPastExpanded}
          onClick={handleTogglePast}
          className={`w-full flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 rounded-2xl bg-[#F6F1E9]/90 hover:bg-[#EFE8DC] border border-[#E6DDD0] text-xs text-[#5E5248] motion-safe:transition-colors cursor-pointer min-w-0 ${FOCUS_RING}`}
        >
          <span className="flex flex-wrap items-center gap-1.5 min-w-0 text-left">
            <History className="w-3.5 h-3.5 text-[#8C7B6B] shrink-0" aria-hidden="true" />
            <span className="font-medium tabular-nums">
              已度过 {pastSummary.count} 个时段（{pastSummary.rangeText}）
            </span>
            {pastSummary.userDateCount > 0 && (
              <span className="px-1.5 py-0.5 rounded-full bg-[#FEF3DF] border border-[#E8C589] text-[10px] font-semibold text-[#9A5B14]">
                含 {pastSummary.userDateCount} 段约定
              </span>
            )}
            {pastSummary.revisionCount > 0 && (
              <span className="px-1.5 py-0.5 rounded-full bg-[#FDF3E3] border border-[#ECCF9B] text-[10px] font-semibold text-[#9A5E14]">
                {pastSummary.revisionCount} 次变动
              </span>
            )}
          </span>
          <span className="inline-flex items-center gap-1 font-semibold text-[#B35B3D] shrink-0">
            <span>{isPastExpanded ? '收起回顾' : '展开回顾'}</span>
            {isPastExpanded ? (
              <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
            )}
          </span>
        </button>
      )}

      {/* Period Chapters (凌晨 / 晨间 / 午后 / 傍晚 / 夜间) */}
      <div className="space-y-5 min-w-0">
        {periodGroups.map((period) => {
          const visual = getPeriodVisual(period.meta.key);
          return (
            <section
              key={period.meta.key}
              className="space-y-2.5 min-w-0"
            >
              {/* Storybook Watercolor Chapter Divider */}
              <div className="flex items-center gap-2.5 min-w-0 pt-0.5">
                <h3
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-bold shrink-0 ${visual.badgeCls}`}
                >
                  {visual.icon}
                  <span>{period.meta.label}</span>
                  <span className="text-[10px] font-medium opacity-75 tabular-nums">
                    {period.meta.rangeLabel}
                  </span>
                </h3>
                <div
                  aria-hidden="true"
                  className={`h-px flex-1 bg-gradient-to-r ${visual.lineCls}`}
                />
              </div>

              {/* Hour Cards in this Period */}
              <div className="space-y-2 min-w-0">
                {period.items.map((group) => {
                  const hour = group.hour;
                  const hourRevs = revisionsByHour.get(hour) ?? [];
                  const hasActiveNow = group.slots.some((s) =>
                    isSlotNow(s, nowMinutes, isToday),
                  );
                  const isHourPast =
                    isToday &&
                    group.slots.every((s) => isSlotPast(s, nowMinutes, isToday));
                  const useContentVisibility = !hasActiveNow;

                  // Single Full-Hour Slot Card
                  if (!group.isSplit && group.slots.length === 1) {
                    const slot = group.slots[0];
                    const isNow = isSlotNow(slot, nowMinutes, isToday);
                    const isPast = isSlotPast(slot, nowMinutes, isToday);
                    const mood = classifySlotMood(slot.activity, slot.place_id, slot.sleep_state);
                    const sleepBadge = resolveSlotSleepBadge(slot);
                    const isSleep = sleepBadge === 'asleep';
                    const hasUserDate = slot.companion_with.includes('user');
                    const canInvite = isSlotFutureOrCurrent(
                      slot,
                      nowMinutes,
                      isToday,
                      selectedDate,
                      todayStr,
                    );
                    const isRevised =
                      hourRevs.length > 0 ||
                      slot.source === 'user_interaction' ||
                      slot.source === 'peer_interaction' ||
                      slot.status === 'modified';
                    const timeLabel = formatSlotTimeRange(slot);

                    let cardCls =
                      'bg-[#FFFDFA] border-[#E8E0D5] hover:border-[#D8CBB8]';
                    if (isNow) {
                      cardCls =
                        'bg-[#FFF9F5] border-[#C86D4E] ring-1 ring-[#C86D4E]/25 shadow-[0_6px_20px_rgba(200,109,78,0.1)]';
                    } else if (hasUserDate) {
                      cardCls =
                        'bg-[#FFFBF6] border-[#E8C589] hover:border-[#D6A655]';
                    } else if (isSleep) {
                      cardCls =
                        'bg-[#F4F6FB]/90 border-[#DDE4F0] hover:border-[#C8D4E6]';
                    } else if (sleepBadge === 'drowsy') {
                      cardCls =
                        'bg-[#FCF9FE] border-[#E5DCEC] hover:border-[#D4C5DF]';
                    } else if (mood === 'outing') {
                      cardCls =
                        'bg-white border-[#E4DDD1] hover:border-[#C7D8CD]';
                    }

                    return (
                      <div
                        key={hour}
                        ref={(el) => registerHourRef?.(hour, el)}
                        data-testid={`schedule-slot-${hour}`}
                        className={`${useContentVisibility ? 'tide-cv-item' : ''} relative rounded-2xl border motion-safe:transition-[border-color,box-shadow,opacity] min-w-0 ${
                          isSleep && !isNow ? 'px-3.5 py-2.5 sm:px-4 sm:py-3' : 'p-3.5 sm:p-4'
                        } ${cardCls} ${
                          isPast && !isNow ? 'opacity-75 hover:opacity-100' : ''
                        }`}
                      >
                        <div className="flex items-start gap-3 min-w-0">
                          {/* Left Time Column + Optional Pulsing Now Indicator */}
                          <div className="shrink-0 w-13 sm:w-14 pt-0.5 flex items-center gap-1.5">
                            {isNow && (
                              <span
                                className="relative inline-flex w-2 h-2 shrink-0"
                                aria-hidden="true"
                              >
                                <span className="motion-safe:animate-ping absolute inline-flex h-full w-full rounded-full bg-[#C86D4E]/60" />
                                <span className="relative inline-flex rounded-full w-2 h-2 bg-[#C86D4E]" />
                              </span>
                            )}
                            <span
                              className={`text-xs sm:text-sm font-bold tabular-nums ${
                                isNow
                                  ? 'text-[#C86D4E]'
                                  : isSleep
                                    ? 'text-[#5C6F8C]'
                                    : 'text-[#3A312B]'
                              }`}
                            >
                              {timeLabel}
                            </span>
                          </div>

                          <SlotRowContent
                            slot={slot}
                            hourGroup={group}
                            isSubSlot={false}
                            isNow={isNow}
                            isPast={isPast}
                            canInvite={canInvite}
                            isRevised={isRevised}
                            isSleep={isSleep}
                            sleepBadge={sleepBadge}
                            characterId={characterId}
                            characterName={characterName}
                            characterRoomId={characterRoomId}
                            userRoomId={userRoomId}
                            userBadgeName={userBadgeName}
                            charNameMap={charNameMap}
                            resolveLocationLabel={resolveLocationLabel}
                            isInviting={invitingSlotId === slot.id}
                            inviteRes={inviteReadyBySlotId[slot.id]}
                            onInviteSlot={onInviteSlot}
                            onManageSlot={onManageSlot}
                            onOpenRevisionDiff={onOpenRevisionDiff}
                            onDismissInviteBanner={onDismissInviteBanner}
                          />
                        </div>
                      </div>
                    );
                  }

                  // Split Hour (15m / 30m / 45m sub-slots): Single Flat Card + Slender Left Time Track
                  const hasAnyUserDate = group.slots.some((s) =>
                    s.companion_with.includes('user'),
                  );
                  const allSleep = group.slots.every(
                    (s) => resolveSlotSleepBadge(s) === 'asleep',
                  );

                  let containerCls = 'bg-[#FFFDFA] border-[#E8E0D5]';
                  if (hasActiveNow) {
                    containerCls =
                      'bg-[#FFF9F5] border-[#C86D4E] ring-1 ring-[#C86D4E]/20 shadow-[0_6px_20px_rgba(200,109,78,0.1)]';
                  } else if (hasAnyUserDate) {
                    containerCls = 'bg-[#FFFBF6] border-[#E8C589]';
                  } else if (allSleep) {
                    containerCls = 'bg-[#F4F6FB]/90 border-[#DDE4F0]';
                  }

                  return (
                    <div
                      key={hour}
                      ref={(el) => registerHourRef?.(hour, el)}
                      data-testid={`schedule-slot-${hour}`}
                      className={`${useContentVisibility ? 'tide-cv-item' : ''} rounded-2xl border p-3.5 sm:p-4 motion-safe:transition-[border-color,box-shadow,opacity] min-w-0 ${containerCls} ${
                        isHourPast && !hasActiveNow ? 'opacity-75 hover:opacity-100' : ''
                      }`}
                    >
                      {/* Flat Split-Hour Header */}
                      <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#EFE7DB]">
                        <div className="flex flex-wrap items-center gap-2 min-w-0">
                          <span
                            className={`text-sm font-bold tabular-nums ${
                              hasActiveNow ? 'text-[#C86D4E]' : 'text-[#2C2520]'
                            }`}
                          >
                            {formatHourMinute(hour, 0)}
                          </span>
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FDF3EE] border border-[#F2D9CC] text-[#A45035] text-[10px] font-semibold">
                            <Layers className="w-3 h-3 shrink-0" aria-hidden="true" />
                            <span>细化 · {group.slots.length} 段</span>
                          </span>
                          {hourRevs.length > 0 && (
                            <button
                              type="button"
                              data-testid={`schedule-revised-badge-${hour}`}
                              onClick={() => onOpenRevisionDiff(hour)}
                              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FDF3E3] hover:bg-[#FAE6C5] border border-[#ECCF9B] text-[#9A5E14] text-[10px] font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                            >
                              <GitCompareArrows className="w-3 h-3 shrink-0" aria-hidden="true" />
                              <span>变动 ({hourRevs.length})</span>
                            </button>
                          )}
                        </div>
                      </div>

                      {/* Slender Left Time Track (no nested thick boxes!) */}
                      <ol
                        role="list"
                        aria-label={`${formatHourMinute(hour, 0)} 细化子时段`}
                        className="mt-2.5 ml-1.5 pl-4 border-l-2 border-[#E6DACB] divide-y divide-[#EFE8DC]"
                      >
                        {group.slots.map((slot) => {
                          const isNow = isSlotNow(slot, nowMinutes, isToday);
                          const isPast = isSlotPast(slot, nowMinutes, isToday);
                          const mood = classifySlotMood(
                            slot.activity,
                            slot.place_id,
                            slot.sleep_state,
                          );
                          const sleepBadge = resolveSlotSleepBadge(slot);
                          const isSleep = sleepBadge === 'asleep';
                          const hasUserDate = slot.companion_with.includes('user');
                          const canInvite = isSlotFutureOrCurrent(
                            slot,
                            nowMinutes,
                            isToday,
                            selectedDate,
                            todayStr,
                          );
                          const subSlotDirectRevs = hourRevs.filter(
                            (r) =>
                              !(r.start_minute === 0 && r.duration_minutes === 60) &&
                              slotOverlapsRevision(slot, r),
                          );
                          const isSubSlotRevised =
                            subSlotDirectRevs.length > 0 ||
                            slot.source === 'user_interaction' ||
                            slot.source === 'peer_interaction' ||
                            slot.status === 'modified';

                          return (
                            <li
                              key={slot.id}
                              ref={(el) => registerSubSlotRef?.(slot.id, el)}
                              data-testid={`schedule-subslot-${hour}-${slot.start_minute}`}
                              className={`relative py-2.5 first:pt-1 last:pb-0.5 min-w-0 ${
                                isPast && !isNow ? 'opacity-75 hover:opacity-100 motion-safe:transition-opacity' : ''
                              }`}
                            >
                              {/* Track Dot aligned precisely to the 2px left border */}
                              <span
                                aria-hidden="true"
                                className={`absolute -left-[22px] top-3.5 w-2.5 h-2.5 rounded-full border-2 ${
                                  isNow
                                    ? 'bg-[#C86D4E] border-[#FCEEE8] ring-2 ring-[#C86D4E]/35'
                                    : hasUserDate
                                      ? 'bg-[#D9912E] border-[#FFFBF6]'
                                      : isSleep
                                        ? 'bg-[#9CB0CD] border-[#F4F6FB]'
                                        : sleepBadge === 'drowsy'
                                          ? 'bg-[#B09BC2] border-[#FCF9FE]'
                                          : mood === 'outing'
                                            ? 'bg-[#6C987C] border-[#FFFDFA]'
                                            : 'bg-[#D6C7B5] border-[#FFFDFA]'
                                }`}
                              />

                              <div
                                className={`min-w-0 ${
                                  isNow
                                    ? 'rounded-xl bg-[#FFF3EB]/90 px-2.5 py-2 border border-[#F0C8B6]'
                                    : ''
                                }`}
                              >
                                <SlotRowContent
                                  slot={slot}
                                  hourGroup={group}
                                  isSubSlot
                                  isNow={isNow}
                                  isPast={isPast}
                                  canInvite={canInvite}
                                  isRevised={isSubSlotRevised}
                                  isSleep={isSleep}
                                  sleepBadge={sleepBadge}
                                  characterId={characterId}
                                  characterName={characterName}
                                  characterRoomId={characterRoomId}
                                  userRoomId={userRoomId}
                                  userBadgeName={userBadgeName}
                                  charNameMap={charNameMap}
                                  resolveLocationLabel={resolveLocationLabel}
                                  isInviting={invitingSlotId === slot.id}
                                  inviteRes={inviteReadyBySlotId[slot.id]}
                                  onInviteSlot={onInviteSlot}
                                  onManageSlot={onManageSlot}
                                  onOpenRevisionDiff={onOpenRevisionDiff}
                                  onDismissInviteBanner={onDismissInviteBanner}
                                />
                              </div>
                            </li>
                          );
                        })}
                      </ol>
                    </div>
                  );
                })}
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}

export default ScheduleTimelineView;
