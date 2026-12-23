import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Eye,
  GitCompareArrows,
  Layers,
  Loader2,
  MapPin,
  MessageCircle,
  Quote,
  Scissors,
  X,
} from 'lucide-react';
import { formatScheduleTimeLabel } from '../../lib/api';
import type {
  MemoryItem,
  ScheduleRevision,
  ScheduleRevisionSnapshot,
  ScheduleSlot,
  TimelineMessage,
  TownPlace,
} from '../../lib/types';
import { findRoomMeta } from '../../stores/appStore';
import {
  formatHourMinute,
  formatSlotTimeRange,
  formatSnapshotSegmentsBadge,
  getRevisionSnapshotSegments,
  resolveSnapshotTimeLabel,
} from './scheduleHelpers';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

function attachClosedBySafariFallback(
  dialog: HTMLDialogElement,
  canDismiss?: () => boolean,
): () => void {
  if (typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) {
    return () => {};
  }
  const isOutside = (e: PointerEvent) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  const onDown = (e: PointerEvent) => {
    pressedOutside = dialog.open && (canDismiss ? canDismiss() : true) && isOutside(e);
  };
  const onUp = (e: PointerEvent) => {
    if (dialog.open && (canDismiss ? canDismiss() : true) && pressedOutside && isOutside(e)) {
      dialog.close('');
    }
    pressedOutside = false;
  };
  dialog.addEventListener('pointerdown', onDown);
  dialog.addEventListener('pointerup', onUp);
  return () => {
    dialog.removeEventListener('pointerdown', onDown);
    dialog.removeEventListener('pointerup', onUp);
  };
}

function useNativeSheetDialog(
  open: boolean,
  onClose: () => void,
  busy = false,
) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const closingByPropRef = useRef(false);
  const busyRef = useRef(busy);
  const onCloseRef = useRef(onClose);
  busyRef.current = busy;
  onCloseRef.current = onClose;

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      if (!dialog.open) {
        dialog.showModal();
        closeBtnRef.current?.focus();
      }
    } else if (dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    return attachClosedBySafariFallback(dialog, () => !busyRef.current);
  }, []);

  const handleClose = () => {
    if (dialogRef.current) dialogRef.current.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const handleCancel = (e: React.SyntheticEvent<HTMLDialogElement>) => {
    if (busyRef.current) e.preventDefault();
  };

  return { dialogRef, closeBtnRef, handleClose, handleCancel };
}

function resolveLocationLabel(
  places: TownPlace[],
  roomId?: string | null,
  placeName?: string | null,
  roomName?: string | null,
): string {
  if (placeName && roomName) return `${placeName} · ${roomName}`;
  if (roomId) {
    const meta = findRoomMeta(places, roomId);
    if (meta) return `${meta.place.name} · ${meta.room.name}`;
  }
  if (roomName) return roomName;
  if (placeName) return placeName;
  return roomId || '未指定地点';
}

function formatTimeStamp(iso: string): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function resolveMessageJumpPath(msg: TimelineMessage): string | null {
  const query = `?highlight_msg=${encodeURIComponent(String(msg.id))}`;
  const rk = msg.room_key || '';
  if (rk === 'phone:group') return `/phone/group${query}`;
  if (rk.startsWith('phone:dm:')) {
    const cid = rk.slice('phone:dm:'.length);
    return cid ? `/phone/${encodeURIComponent(cid)}${query}` : null;
  }
  if (rk.startsWith('room:')) {
    const rid = msg.room_id || rk.slice('room:'.length);
    return rid ? `/room/${encodeURIComponent(rid)}${query}` : null;
  }
  if (msg.room_id && msg.channel === 'in_person') {
    return `/room/${encodeURIComponent(msg.room_id)}${query}`;
  }
  return null;
}

function getRevisionTriggerBadge(triggerType: string): { text: string; tone: string } {
  switch (triggerType) {
    case 'user_interaction':
      return { text: '与你互动约定', tone: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D5C8]' };
    case 'peer_interaction':
      return { text: '同伴互动调整', tone: 'bg-[#F5EEF8] text-[#7A4C8F] border-[#E4D4EC]' };
    case 'manual':
    case 'manual_override':
      return { text: '手动微调', tone: 'bg-[#EEF4F0] text-[#3B6952] border-[#CFE3D6]' };
    case 'split_hour':
      return { text: '细化时段', tone: 'bg-[#ECF4F8] text-[#2F5B6B] border-[#C6DCE6]' };
    case 'merge_hour':
      return { text: '合并整点', tone: 'bg-[#FDF4E3] text-[#9A5E14] border-[#EED3A1]' };
    case 'daily_regen':
      return { text: '每日日程生成', tone: 'bg-[#EEF2F7] text-[#455F7A] border-[#D3DFEC]' };
    default:
      return {
        text: triggerType || '日程变更',
        tone: 'bg-[#F4EFE6] text-[#6E6259] border-[#E6DDD0]',
      };
  }
}

/* ============================================================================
 * 1. SplitHourDialog — 15 / 30 / 45 min or 4×15 min hour splitter
 * ========================================================================== */

export interface ScheduleDialogFeedback {
  kind: 'error' | 'success';
  text: string;
}

export interface SplitHourSubmitOptions {
  mode: 'split_at' | 'quarters';
  splitAtMinute?: 15 | 30 | 45;
  secondRoomId?: string;
  secondActivity?: string;
}

export interface SplitHourDialogProps {
  /** Target hour (`0..23`) to split; `null` closes the dialog. */
  hour: number | null;
  /** Existing slots within this hour (used to disable existing cut points and preview sub-ranges). */
  hourSlots: ScheduleSlot[];
  /** Places & rooms catalog for optional second-half room preset. */
  places: TownPlace[];
  /** Currently running split action key (`'split_15' | 'split_30' | 'split_45' | 'quarters'`), or `null`. */
  splittingActionKey: string | null;
  /** Inline feedback banner rendered inside the top-layer dialog (e.g. API error / status). */
  actionFeedback?: ScheduleDialogFeedback | null;
  /** Invoked when the user clicks a split option. */
  onSplit: (hour: number, options: SplitHourSubmitOptions) => void | Promise<void>;
  /** Dismiss handler. */
  onClose: () => void;
}

export function SplitHourDialog({
  hour,
  hourSlots,
  places,
  splittingActionKey,
  actionFeedback = null,
  onSplit,
  onClose,
}: SplitHourDialogProps) {
  const isBusy = splittingActionKey !== null;
  const { dialogRef, closeBtnRef, handleClose, handleCancel } = useNativeSheetDialog(
    hour !== null,
    onClose,
    isBusy,
  );

  const titleId = useId();
  const roomSelectId = useId();
  const activityInputId = useId();

  const [secondRoomId, setSecondRoomId] = useState<string>('');
  const [secondActivity, setSecondActivity] = useState<string>('');

  // Reset optional second-half presets whenever a new hour is opened
  useEffect(() => {
    if (hour !== null) {
      setSecondRoomId('');
      setSecondActivity('');
    }
  }, [hour]);

  const existingSplitBoundaries = useMemo(() => {
    const set = new Set<number>();
    for (const s of hourSlots) {
      if (s.start_minute > 0) set.add(s.start_minute);
    }
    return set;
  }, [hourSlots]);

  const triggerSplit = (mode: 'split_at' | 'quarters', splitAtMinute?: 15 | 30 | 45) => {
    if (hour === null || isBusy) return;
    const trimmedActivity = secondActivity.trim();
    void onSplit(hour, {
      mode,
      splitAtMinute,
      secondRoomId: mode === 'split_at' && secondRoomId ? secondRoomId : undefined,
      secondActivity: mode === 'split_at' && trimmedActivity ? trimmedActivity : undefined,
    });
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={hour !== null ? 'schedule-split-dialog' : undefined}
      aria-labelledby={titleId}
      onCancel={handleCancel}
      onClose={handleClose}
      {...({ closedby: isBusy ? 'none' : 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{ width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 30rem)' }}
    >
      {hour !== null && (
        <>
          <header className="px-5 py-4 border-b border-[#EFE8DC] flex items-center justify-between gap-3 shrink-0">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <Scissors className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <h2 id={titleId} className="text-base font-bold text-[#2C2520] truncate">
                  细化 {formatHourMinute(hour, 0)} 时段
                </h2>
              </div>
              <p className="text-xs text-[#6E6259] mt-0.5">
                按 15 分钟刻度拆开该小时，精确安排前后不同去向
              </p>
            </div>
            <button
              ref={closeBtnRef}
              type="button"
              autoFocus
              disabled={isBusy}
              onClick={() => dialogRef.current?.close('close')}
              aria-label="关闭细化时段弹窗"
              className={`min-w-9 min-h-9 inline-flex items-center justify-center rounded-xl hover:bg-[#FAF7F2] text-[#6E6259] disabled:opacity-50 shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </header>

          <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-4 tide-thin-scrollbar">
            {/* Inline Action Feedback Banner (visible above top-layer backdrop) */}
            {actionFeedback?.text && (
              <div
                data-testid="split-action-feedback"
                role={actionFeedback.kind === 'error' ? 'alert' : 'status'}
                className={`flex items-start gap-2 rounded-xl border px-3 py-2.5 text-xs leading-relaxed break-words min-w-0 ${
                  actionFeedback.kind === 'error'
                    ? 'bg-[#FDF2F2] border-[#F0C8C5] text-[#A4342F]'
                    : 'bg-[#F0F7F2] border-[#C5DFCD] text-[#2F6347]'
                }`}
              >
                {actionFeedback.kind === 'error' ? (
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                )}
                <span className="min-w-0 flex-1">{actionFeedback.text}</span>
              </div>
            )}

            {/* Optional second-half customization for split_at */}
            <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3.5 space-y-3">
              <p className="text-[11px] font-semibold text-[#534A43]">
                可选：为切开后的后半段预设新地点与活动（留空则延续原安排）
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div className="space-y-1 min-w-0">
                  <label
                    htmlFor={roomSelectId}
                    className="block text-[11px] font-medium text-[#6E6259]"
                  >
                    后半段地点
                  </label>
                  <select
                    id={roomSelectId}
                    name="second_room_id"
                    data-testid="schedule-split-second-room"
                    disabled={isBusy}
                    value={secondRoomId}
                    onChange={(e) => setSecondRoomId(e.target.value)}
                    className={`w-full min-w-0 max-w-full min-h-9 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] ${FOCUS_RING}`}
                  >
                    <option value="">（延续当前地点）</option>
                    {places.map((p) => (
                      <optgroup key={p.id} label={p.name}>
                        {p.rooms.map((r) => (
                          <option key={r.id} value={r.id}>
                            {p.name} · {r.name}
                          </option>
                        ))}
                      </optgroup>
                    ))}
                  </select>
                </div>

                <div className="space-y-1 min-w-0">
                  <label
                    htmlFor={activityInputId}
                    className="block text-[11px] font-medium text-[#6E6259]"
                  >
                    后半段活动
                  </label>
                  <input
                    id={activityInputId}
                    name="second_activity"
                    data-testid="schedule-split-second-activity"
                    type="text"
                    disabled={isBusy}
                    value={secondActivity}
                    onChange={(e) => setSecondActivity(e.target.value)}
                    placeholder="留空则延续当前活动"
                    className={`w-full min-w-0 min-h-9 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] ${FOCUS_RING}`}
                  />
                </div>
              </div>
            </div>

            {/* One-click Split Actions */}
            <div className="space-y-2">
              <div className="text-xs font-semibold text-[#2C2520]">一键选择切分方式</div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {([15, 30, 45] as const).map((minute) => {
                  const alreadyBoundary = existingSplitBoundaries.has(minute);
                  const isThisBusy = splittingActionKey === `split_${minute}`;
                  const cutLabel = formatHourMinute(hour, minute);
                  const coveringSeg = hourSlots.find(
                    (s) => s.start_minute < minute && minute < s.end_minute,
                  );
                  const leftLabel = coveringSeg
                    ? formatSlotTimeRange({
                        hour,
                        start_minute: coveringSeg.start_minute,
                        end_minute: minute,
                      })
                    : formatSlotTimeRange({ hour, start_minute: 0, end_minute: minute });
                  const rightLabel = coveringSeg
                    ? formatSlotTimeRange({
                        hour,
                        start_minute: minute,
                        end_minute: coveringSeg.end_minute,
                      })
                    : formatSlotTimeRange({ hour, start_minute: minute, end_minute: 60 });

                  return (
                    <button
                      key={minute}
                      type="button"
                      data-testid={`schedule-split-option-${minute}`}
                      disabled={alreadyBoundary || isBusy}
                      onClick={() => triggerSplit('split_at', minute)}
                      className={`min-h-12 flex flex-col items-start gap-0.5 px-3.5 py-2.5 rounded-xl border text-left motion-safe:transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${FOCUS_RING} ${
                        alreadyBoundary
                          ? 'bg-[#F4EFE6] border-[#E6DDD0] text-[#8C7F74]'
                          : 'bg-white hover:bg-[#FFF7F3] border-[#E8E0D5] hover:border-[#C86D4E] text-[#2C2520]'
                      }`}
                    >
                      <div className="flex items-center gap-1.5 text-xs font-bold tabular-nums">
                        {isThisBusy ? (
                          <Loader2
                            className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]"
                            aria-hidden="true"
                          />
                        ) : (
                          <Scissors className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                        )}
                        <span>
                          {alreadyBoundary ? `已有 ${cutLabel} 切点` : `按 ${cutLabel} 切开`}
                        </span>
                      </div>
                      <span className="text-[11px] text-[#6E6259] tabular-nums">
                        {leftLabel} / {rightLabel}
                      </span>
                    </button>
                  );
                })}

                <button
                  type="button"
                  data-testid="schedule-split-option-quarters"
                  disabled={hourSlots.length >= 4 || isBusy}
                  onClick={() => triggerSplit('quarters')}
                  className={`min-h-12 flex flex-col items-start gap-0.5 px-3.5 py-2.5 rounded-xl border text-left motion-safe:transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${FOCUS_RING} bg-[#FFF9F5] hover:bg-[#FCEEE8] border-[#ECC8B8] hover:border-[#C86D4E] text-[#2C2520]`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-bold">
                    {splittingActionKey === 'quarters' ? (
                      <Loader2
                        className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]"
                        aria-hidden="true"
                      />
                    ) : (
                      <Layers className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                    )}
                    <span>拆为 4×15 分钟</span>
                  </div>
                  <span className="text-[11px] text-[#6E6259] tabular-nums">
                    :00 / :15 / :30 / :45 四段完整时间轴
                  </span>
                </button>
              </div>
            </div>

            <div className="flex justify-end pt-1">
              <button
                type="button"
                disabled={isBusy}
                onClick={() => dialogRef.current?.close('cancel')}
                className={`min-h-9 px-3.5 py-2 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] disabled:opacity-50 cursor-pointer ${FOCUS_RING}`}
              >
                取消
              </button>
            </div>
          </div>
        </>
      )}
    </dialog>
  );
}

/* ============================================================================
 * 2. RevisionDiffDialog — Descending audit log + Before/After snapshot diff
 * ========================================================================== */

export interface RevisionDiffDialogProps {
  /** Whether the modal is open. */
  open: boolean;
  /** Target hour (`0..23`) for single-hour diff, or `null` for whole-day diff overview. */
  hour: number | null;
  /** Selected schedule date (`YYYY-MM-DD`). */
  date: string;
  /** Selected character display name. */
  characterName?: string;
  /** Revisions to display (defensively sorted newest-first inside the dialog). */
  revisions: ScheduleRevision[];
  /** Current slots for the target hour (shown as fallback context when no snapshot exists). */
  currentSlots?: ScheduleSlot[];
  /** Places catalog used to resolve `room_id` to `place · room`. */
  places: TownPlace[];
  /** Dismiss handler. */
  onClose: () => void;
  /** Optional custom navigation handler for `trace_id`; defaults to `/prompt?traceId=...`. */
  onNavigateTrace?: (traceId: string) => void;
}

function SnapshotCard({
  title,
  snap,
  variant,
  places,
  fallbackHour,
}: {
  title: string;
  snap: ScheduleRevisionSnapshot;
  variant: 'before' | 'after';
  places: TownPlace[];
  fallbackHour?: number;
}) {
  const isBefore = variant === 'before';
  const segments = getRevisionSnapshotSegments(snap);
  const isMultiSegment = segments.length > 1;
  const headerBadge = isMultiSegment
    ? formatSnapshotSegmentsBadge(segments, fallbackHour)
    : resolveSnapshotTimeLabel(snap, fallbackHour, formatScheduleTimeLabel);

  return (
    <div
      className={`rounded-2xl p-3.5 border space-y-2 min-w-0 ${
        isBefore
          ? 'bg-[#FDF6F5] border-[#F0D4D0]'
          : 'bg-[#F1F8F3] border-[#C9E2D1]'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
        <div
          className={`text-[11px] font-bold uppercase tracking-wide ${
            isBefore ? 'text-[#A0453D]' : 'text-[#2E6B4B]'
          }`}
        >
          {title}
        </div>
        {headerBadge && (
          <span className="text-[10px] font-semibold tabular-nums text-[#6E6259] bg-white/80 px-1.5 py-0.5 rounded-md border border-[#E8E0D5] shrink-0">
            {headerBadge}
          </span>
        )}
      </div>
      {isMultiSegment ? (
        <ol role="list" className="space-y-1.5 text-xs">
          {segments.map((seg, idx) => {
            const segTimeLabel = resolveSnapshotTimeLabel(
              seg,
              fallbackHour,
              formatScheduleTimeLabel,
            );
            const segLoc = resolveLocationLabel(
              places,
              seg.room_id,
              seg.place_name,
              seg.room_name,
            );
            const segActivity =
              typeof seg.activity === 'string' && seg.activity.trim()
                ? seg.activity
                : '（无活动描述）';
            const segNote =
              typeof seg.detail_note === 'string' && seg.detail_note.trim()
                ? seg.detail_note
                : '';

            return (
              <li
                key={`${seg.start_minute ?? 'seg'}-${seg.duration_minutes ?? 'dur'}-${idx}`}
                className={`rounded-xl px-2.5 py-2 bg-white/75 border space-y-1 min-w-0 ${
                  isBefore ? 'border-[#F0D4D0]/80' : 'border-[#C9E2D1]/80'
                }`}
              >
                <div className="flex flex-wrap items-start gap-x-1.5 gap-y-1 min-w-0">
                  {segTimeLabel && (
                    <span
                      className={`inline-flex items-center px-1.5 py-0.5 rounded-md border text-[10px] font-bold tabular-nums shrink-0 ${
                        isBefore
                          ? 'bg-[#FDF6F5] text-[#8E3C35] border-[#EED0CB]'
                          : 'bg-[#F1F8F3] text-[#285E42] border-[#C9E2D1]'
                      }`}
                    >
                      {segTimeLabel}
                    </span>
                  )}
                  <span
                    className={`inline-flex items-start gap-1 font-semibold text-[#2C2520] min-w-0 max-w-full ${
                      segTimeLabel ? 'pt-0.5' : ''
                    }`}
                  >
                    <MapPin className="w-3 h-3 shrink-0 mt-0.5 opacity-70" aria-hidden="true" />
                    <span className="break-words min-w-0">{segLoc}</span>
                  </span>
                </div>
                <div className="text-[#2C2520] leading-relaxed break-words">
                  {segActivity}
                </div>
                {segNote && (
                  <div className="text-[11px] text-[#6E6259] leading-relaxed break-words">
                    备注：{segNote}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      ) : (
        <div className="space-y-1 text-xs">
          <div className="flex items-center gap-1.5 font-semibold text-[#2C2520] min-w-0">
            <MapPin className="w-3.5 h-3.5 shrink-0 opacity-70" aria-hidden="true" />
            <span className="break-words min-w-0">
              {resolveLocationLabel(places, snap.room_id, snap.place_name, snap.room_name)}
            </span>
          </div>
          <div className="text-[#2C2520] leading-relaxed break-words">
            {snap.activity || '（无活动描述）'}
          </div>
          {snap.detail_note && (
            <div className="text-[11px] text-[#6E6259] leading-relaxed break-words">
              备注：{snap.detail_note}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function RevisionDiffDialog({
  open,
  hour,
  date,
  characterName,
  revisions,
  currentSlots = [],
  places,
  onClose,
  onNavigateTrace,
}: RevisionDiffDialogProps) {
  const navigate = useNavigate();
  const { dialogRef, closeBtnRef, handleClose } = useNativeSheetDialog(open, onClose);
  const titleId = useId();

  const sortedRevisions = useMemo(
    () =>
      revisions.toSorted(
        (a, b) => (b.created_at || '').localeCompare(a.created_at || '') || b.id - a.id,
      ),
    [revisions],
  );

  const headingText = useMemo(() => {
    const prefix = characterName ? `${characterName} · ` : '';
    return hour !== null
      ? `${prefix}${date} ${formatHourMinute(hour, 0)} 改写对比`
      : `${prefix}${date} 全部改写对比`;
  }, [characterName, date, hour]);

  const handleTraceJump = (traceId: string) => {
    dialogRef.current?.close('navigate');
    if (onNavigateTrace) {
      onNavigateTrace(traceId);
    } else {
      navigate(`/prompt?traceId=${encodeURIComponent(traceId)}`);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={open ? 'schedule-diff-modal' : undefined}
      aria-labelledby={titleId}
      onClose={handleClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
    >
      {open && (
        <>
          <header className="px-5 py-4 border-b border-[#EFE8DC] flex items-center justify-between gap-3 shrink-0">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <GitCompareArrows className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <h2 id={titleId} className="text-base font-bold text-[#2C2520] truncate">
                  {headingText}
                </h2>
              </div>
              <p className="text-xs text-[#6E6259] mt-0.5">
                共 {sortedRevisions.length} 条修订审计记录
                {hour !== null && currentSlots.length > 1
                  ? ` · 当前已细化为 ${currentSlots.length} 段`
                  : ''}
              </p>
            </div>
            <button
              ref={closeBtnRef}
              type="button"
              autoFocus
              onClick={() => dialogRef.current?.close('close')}
              aria-label="关闭改写对比弹窗"
              className={`min-w-9 min-h-9 inline-flex items-center justify-center rounded-xl hover:bg-[#FAF7F2] text-[#6E6259] shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </header>

          <div className="flex-1 min-h-0 overflow-y-auto p-4 sm:p-5 space-y-4 tide-thin-scrollbar">
            {sortedRevisions.length === 0 ? (
              <div className="rounded-2xl p-4 bg-[#FAF7F2] border border-[#EAE1D3] text-xs text-[#6E6259] space-y-2.5">
                <p>该时段已标记为调整，当前暂未拉取到更早的快照对比。</p>
                {currentSlots.length > 0 && (
                  <ul role="list" className="space-y-1.5">
                    {currentSlots.map((slot) => (
                      <li
                        key={slot.id}
                        className="rounded-xl bg-white border border-[#EAE1D3] px-3 py-2 font-medium text-[#2C2520] break-words"
                      >
                        <span className="inline-block mr-2 px-1.5 py-0.5 rounded-md bg-[#F4EFE6] text-[11px] font-bold tabular-nums text-[#534A43]">
                          {slot.time_label}
                        </span>
                        <span>
                          {resolveLocationLabel(places, slot.room_id, slot.place_name, slot.room_name)}{' '}
                          — {slot.activity}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ) : (
              sortedRevisions.map((rev) => {
                const trig = getRevisionTriggerBadge(rev.trigger_type);
                const revTimeLabel = formatScheduleTimeLabel(
                  rev.hour,
                  rev.start_minute,
                  rev.duration_minutes,
                );
                return (
                  <article
                    key={rev.id}
                    className="rounded-2xl border border-[#EAE1D3] bg-[#FCFBF8] p-3.5 sm:p-4 space-y-3 min-w-0"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 flex-wrap min-w-0">
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#F4EFE6] border border-[#E6DDD0] text-[11px] font-semibold text-[#534A43] tabular-nums">
                          <Clock className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                          <span>{revTimeLabel}</span>
                        </span>
                        <span
                          className={`px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${trig.tone}`}
                        >
                          {trig.text}
                        </span>
                        <span className="text-[11px] text-[#8C7F74] tabular-nums">
                          {formatTimeStamp(rev.created_at)}
                        </span>
                      </div>

                      {rev.trace_id && (
                        <button
                          type="button"
                          onClick={() => handleTraceJump(rev.trace_id!)}
                          className={`inline-flex items-center gap-1 px-1.5 py-0.5 text-[11px] font-medium text-[#C86D4E] hover:underline cursor-pointer rounded ${FOCUS_RING}`}
                        >
                          <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>查看改写 Trace</span>
                        </button>
                      )}
                    </div>

                    <div className="px-3 py-2 rounded-xl bg-white border border-[#EFE8DC] text-xs text-[#2C2520] break-words">
                      <span className="font-semibold text-[#8A5D1F]">调整原因：</span>
                      <span>{rev.reason || '根据实时互动更新安排'}</span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <SnapshotCard
                        title="改写前 (Before)"
                        snap={rev.before}
                        variant="before"
                        places={places}
                        fallbackHour={rev.hour}
                      />
                      <SnapshotCard
                        title="改写后 (After)"
                        snap={rev.after}
                        variant="after"
                        places={places}
                        fallbackHour={rev.hour}
                      />
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </>
      )}
    </dialog>
  );
}

/* ============================================================================
 * 3. DiarySourceDialog — Provenance loading, excerpt & original message preview
 * ========================================================================== */

export interface DiarySourceModalData {
  msgId: number;
  diary: MemoryItem;
  loading: boolean;
  message: TimelineMessage | null;
  notFound: boolean;
}

export interface DiarySourceDialogProps {
  /** Active diary provenance preview state; `null` closes the dialog. */
  source: DiarySourceModalData | null;
  /** Currently selected character ID (fallback DM jump target when message isn't found). */
  selectedCharId?: string;
  /** Protagonist display name (`'user'`). */
  userBadgeName: string;
  /** Character ID → display name lookup map. */
  charNameMap: ReadonlyMap<string, string>;
  /** Places catalog used to resolve in-person room labels. */
  places: TownPlace[];
  /** Dismiss handler. */
  onClose: () => void;
}

export function DiarySourceDialog({
  source,
  selectedCharId,
  userBadgeName,
  charNameMap,
  places,
  onClose,
}: DiarySourceDialogProps) {
  const { dialogRef, closeBtnRef, handleClose } = useNativeSheetDialog(source !== null, onClose);
  const titleId = useId();

  const sourceJumpHref = useMemo(
    () => (source?.message ? resolveMessageJumpPath(source.message) : null),
    [source?.message],
  );

  const fallbackCharId = source?.diary.character_id || selectedCharId || '';

  return (
    <dialog
      ref={dialogRef}
      data-testid={source !== null ? 'diary-source-dialog' : undefined}
      aria-labelledby={titleId}
      onClose={handleClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{ width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 34rem)' }}
    >
      {source && (
        <>
          <header className="px-5 py-4 border-b border-[#EFE8DC] flex items-center justify-between gap-3 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <Quote className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <h2 id={titleId} className="text-base font-bold text-[#2C2520] truncate">
                日记溯源 · 原消息 #{source.msgId}
              </h2>
            </div>
            <button
              ref={closeBtnRef}
              type="button"
              autoFocus
              onClick={() => dialogRef.current?.close('close')}
              aria-label="关闭溯源原消息弹窗"
              className={`min-w-9 min-h-9 inline-flex items-center justify-center rounded-xl hover:bg-[#FAF7F2] text-[#6E6259] shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </header>

          <div className="flex-1 min-h-0 p-5 space-y-4 overflow-y-auto tide-thin-scrollbar">
            {source.loading ? (
              <div
                aria-busy="true"
                className="py-6 flex items-center justify-center gap-2 text-xs text-[#6E6259]"
              >
                <Loader2
                  className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]"
                  aria-hidden="true"
                />
                <span>正在查找原始对话片段…</span>
              </div>
            ) : source.message ? (
              <div className="space-y-3">
                {source.diary.evidence_excerpt && (
                  <blockquote className="rounded-xl bg-[#FAF7F2] border border-[#EAE1D3] px-3.5 py-2.5 text-xs text-[#6E6259] italic leading-relaxed whitespace-pre-wrap break-words">
                    日记摘录：“{source.diary.evidence_excerpt}”
                  </blockquote>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#6E6259]">
                  <div className="flex items-center gap-1.5 flex-wrap min-w-0">
                    <span className="font-semibold text-[#2C2520]">
                      {source.message.sender_type === 'user'
                        ? userBadgeName
                        : charNameMap.get(source.message.sender_id) ?? source.message.sender_id}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-[#F4EFE6] text-[11px]">
                      {source.message.channel === 'backstage'
                        ? '幕后小剧场'
                        : source.message.channel === 'phone'
                          ? source.message.room_key === 'phone:group'
                            ? '小镇群聊'
                            : '手机私聊'
                          : resolveLocationLabel(places, source.message.room_id)}
                    </span>
                  </div>
                  {source.message.created_at && (
                    <span className="text-[11px] text-[#9C8F84] tabular-nums">
                      {formatTimeStamp(source.message.created_at)}
                    </span>
                  )}
                </div>

                <div className="rounded-2xl bg-[#FCFBF8] border border-[#EAE1D3] p-4 text-sm text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                  {source.message.content}
                </div>

                {sourceJumpHref && (
                  <div className="flex justify-end">
                    <Link
                      to={sourceJumpHref}
                      onClick={() => dialogRef.current?.close('navigate')}
                      className={`min-h-9 inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold motion-safe:transition-colors ${FOCUS_RING}`}
                    >
                      <MessageCircle className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>前往原对话定位高亮</span>
                      <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                    </Link>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                <p className="text-xs text-[#6E6259] leading-relaxed">
                  未能定位到原消息 #{source.msgId}（可能已撤回或超出最近记录窗口）。
                </p>
                {source.diary.evidence_excerpt && (
                  <blockquote className="rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] p-3.5 text-xs text-[#433A33] italic leading-relaxed whitespace-pre-wrap break-words">
                    日记摘录：“{source.diary.evidence_excerpt}”
                  </blockquote>
                )}
                {fallbackCharId && (
                  <div className="flex justify-end">
                    <Link
                      to={`/phone/${encodeURIComponent(fallbackCharId)}?highlight_msg=${encodeURIComponent(String(source.msgId))}`}
                      onClick={() => dialogRef.current?.close('navigate')}
                      className={`min-h-9 inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E6DDD0] text-xs font-semibold text-[#B35B3D] ${FOCUS_RING}`}
                    >
                      <span>前往私聊尝试定位</span>
                      <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                    </Link>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}
    </dialog>
  );
}
