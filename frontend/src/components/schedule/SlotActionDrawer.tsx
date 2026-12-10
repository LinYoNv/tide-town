import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import {
  AlertCircle,
  CalendarHeart,
  Check,
  CheckCircle2,
  Clock,
  GitCompareArrows,
  Heart,
  Layers,
  Loader2,
  Lock,
  MapPin,
  Merge,
  Scissors,
  Unlock,
  Users,
  X,
} from 'lucide-react';
import type { Character, ScheduleSlot, TownPlace } from '../../lib/types';
import { findRoomMeta } from '../../stores/appStore';
import { formatSlotTimeRange } from './scheduleHelpers';

export interface SlotEditSubmitPayload {
  room_id: string | null;
  activity: string;
  detail_note: string;
  companion_with: string[];
  locked_by_user: boolean;
}

export interface SlotActionFeedback {
  kind: 'error' | 'success';
  text: string;
}

export interface SlotActionDrawerProps {
  /** Currently selected slot; `null` closes the drawer. */
  slot: ScheduleSlot | null;
  /** Optional character display name shown in the drawer subtitle. */
  characterName?: string;
  /** Places & rooms catalog grouped into `<optgroup>` elements. */
  places: TownPlace[];
  /** Other enabled characters eligible as companions (excluding the slot owner). */
  otherCharacters: Array<Pick<Character, 'id' | 'name'>>;
  /** Display name for the protagonist (`'user'`), e.g. `'你'`. */
  userBadgeName: string;
  /** Optional pre-resolved location label; falls back to `slot` / `places` lookup. */
  locationLabel?: string;
  /** Whether the slot is current or future and eligible for "约她一起". */
  canInvite: boolean;
  /** Whether this slot belongs to an already-split hour (shows "合并整点"). */
  isSplitHour: boolean;
  /** Whether this hour can still be split further (e.g. `< 4` sub-slots). Defaults to `true`. */
  canSplit?: boolean;
  /** Number of revision audit records for this hour. */
  revisionCount?: number;
  /** Optional flag to show "修订记录" even if `revisionCount` is 0 (e.g. modified status). */
  hasRevisions?: boolean;
  /** Async busy flags. */
  saving?: boolean;
  locking?: boolean;
  inviting?: boolean;
  merging?: boolean;
  /** Inline feedback banner rendered inside the top-layer drawer (e.g. API error / status). */
  actionFeedback?: SlotActionFeedback | null;
  /** Dismiss handler (backdrop click, Esc, close or cancel button). */
  onClose: () => void;
  /** Submit edited slot values. */
  onSave: (slot: ScheduleSlot, payload: SlotEditSubmitPayload) => void | Promise<void>;
  /** Immediately toggle `locked_by_user`. */
  onToggleLock: (slot: ScheduleSlot) => void | Promise<void>;
  /** Immediately trigger "约她一起" for this slot. */
  onInvite: (slot: ScheduleSlot) => void | Promise<void>;
  /** Open the 15-minute split dialog for `slot.hour`. */
  onOpenSplit: (hour: number) => void;
  /** Request merge-hour confirmation for `slot.hour`. */
  onRequestMerge: (hour: number) => void;
  /** Open revision diff dialog for `slot.hour`. */
  onOpenRevisions: (hour: number) => void;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

function resolveSlotLocation(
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

function attachClosedBySafariFallback(
  dialog: HTMLDialogElement,
  canDismiss: () => boolean,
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
    pressedOutside = dialog.open && canDismiss() && isOutside(e);
  };
  const onUp = (e: PointerEvent) => {
    if (dialog.open && canDismiss() && pressedOutside && isOutside(e)) {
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

/**
 * Native modal `<dialog className="tide-sheet-dialog">` drawer consolidating all
 * per-slot quick actions (lock, invite, split, merge, revisions) and detail editing.
 */
export function SlotActionDrawer({
  slot,
  characterName,
  places,
  otherCharacters,
  userBadgeName,
  locationLabel,
  canInvite,
  isSplitHour,
  canSplit = true,
  revisionCount = 0,
  hasRevisions,
  saving = false,
  locking = false,
  inviting = false,
  merging = false,
  actionFeedback = null,
  onClose,
  onSave,
  onToggleLock,
  onInvite,
  onOpenSplit,
  onRequestMerge,
  onOpenRevisions,
}: SlotActionDrawerProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);
  const activityInputRef = useRef<HTMLInputElement | null>(null);
  const closingByPropRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const isBusy = saving || locking || inviting || merging;
  const isBusyRef = useRef(isBusy);
  isBusyRef.current = isBusy;

  const titleId = useId();
  const fieldPrefix = useId();
  const roomFieldId = `${fieldPrefix}-room`;
  const activityFieldId = `${fieldPrefix}-activity`;
  const activityErrorId = `${fieldPrefix}-activity-error`;
  const noteFieldId = `${fieldPrefix}-note`;
  const lockOnSaveId = `${fieldPrefix}-lock-on-save`;

  const [roomId, setRoomId] = useState<string>('');
  const [activity, setActivity] = useState<string>('');
  const [detailNote, setDetailNote] = useState<string>('');
  const [companions, setCompanions] = useState<string[]>([]);
  const [lockedOnSave, setLockedOnSave] = useState<boolean>(false);
  const [activityTouched, setActivityTouched] = useState<boolean>(false);
  const [activityError, setActivityError] = useState<string | null>(null);

  const syncedSlotRef = useRef<{
    id: number;
    locked: boolean;
    hasUser: boolean;
  } | null>(null);

  // Initialize form state when opening a slot; preserve draft text if only lock/invite updated
  useEffect(() => {
    if (!slot) {
      syncedSlotRef.current = null;
      return;
    }
    const hasUser = slot.companion_with.includes('user');
    const prev = syncedSlotRef.current;
    if (!prev || prev.id !== slot.id) {
      setRoomId(slot.room_id ?? '');
      setActivity(slot.activity ?? '');
      setDetailNote(slot.detail_note ?? '');
      setCompanions([...slot.companion_with]);
      setLockedOnSave(slot.locked_by_user);
      setActivityTouched(false);
      setActivityError(null);
    } else {
      if (prev.locked !== slot.locked_by_user) {
        setLockedOnSave(slot.locked_by_user);
      }
      if (!prev.hasUser && hasUser) {
        setCompanions((curr) => (curr.includes('user') ? curr : ['user', ...curr]));
      }
    }
    syncedSlotRef.current = {
      id: slot.id,
      locked: slot.locked_by_user,
      hasUser,
    };
  }, [slot]);

  // Sync native modal <dialog> open/close state
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (slot !== null) {
      if (!dialog.open) {
        dialog.showModal();
        closeBtnRef.current?.focus();
      }
    } else if (dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [slot]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    return attachClosedBySafariFallback(dialog, () => !isBusyRef.current);
  }, []);

  const roomExistsInPlaces = useMemo(() => {
    if (!roomId) return true;
    return places.some((place) => place.rooms.some((r) => r.id === roomId));
  }, [places, roomId]);

  const resolvedLocation = useMemo(() => {
    if (!slot) return '';
    if (locationLabel && locationLabel.trim()) return locationLabel.trim();
    return resolveSlotLocation(places, slot.room_id, slot.place_name, slot.room_name);
  }, [locationLabel, places, slot]);

  const timeRangeLabel = slot ? slot.time_label?.trim() || formatSlotTimeRange(slot) : '';
  const hasUserDate = Boolean(slot?.companion_with.includes('user'));
  const showInviteBtn = Boolean(slot && canInvite && !hasUserDate);
  const showRevisionBtn = Boolean(
    slot &&
      (hasRevisions ??
        (revisionCount > 0 ||
          slot.source === 'user_interaction' ||
          slot.source === 'peer_interaction' ||
          slot.status === 'modified')),
  );

  const toggleCompanion = (companionId: string) => {
    setCompanions((prev) =>
      prev.includes(companionId)
        ? prev.filter((id) => id !== companionId)
        : [...prev, companionId],
    );
  };

  const validateActivityValue = (value: string): string | null => {
    if (!value.trim()) {
      return '请填写该时段的活动内容';
    }
    return null;
  };

  const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!slot || isBusy) return;
    const error = validateActivityValue(activity);
    if (error) {
      setActivityTouched(true);
      setActivityError(error);
      activityInputRef.current?.focus();
      return;
    }
    setActivityError(null);
    void onSave(slot, {
      room_id: roomId || null,
      activity: activity.trim(),
      detail_note: detailNote,
      companion_with: companions,
      locked_by_user: lockedOnSave,
    });
  };

  const handleActivityKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      if (e.nativeEvent.isComposing) return;
      if (e.keyCode === 229) {
        e.preventDefault();
        return;
      }
      e.preventDefault();
      if (isBusy) return;
      formRef.current?.requestSubmit();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={slot !== null ? 'slot-action-drawer' : undefined}
      aria-labelledby={titleId}
      onCancel={(e) => {
        if (isBusyRef.current) e.preventDefault();
      }}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        if (closingByPropRef.current) {
          closingByPropRef.current = false;
          return;
        }
        onCloseRef.current();
      }}
      {...({ closedby: isBusy ? 'none' : 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{ width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 36rem)' }}
    >
      {slot && (
        <>
          {/* Sticky Top Header */}
          <header className="px-4 sm:px-5 py-3.5 sm:py-4 border-b border-[#EFE8DC] bg-[#FFFDFA] flex items-start justify-between gap-3 shrink-0">
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex items-center gap-2 min-w-0">
                <span className="inline-flex items-center justify-center w-7 h-7 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] shrink-0">
                  <Clock className="w-3.5 h-3.5" aria-hidden="true" />
                </span>
                <h2
                  id={titleId}
                  className="text-sm sm:text-base font-bold text-[#2C2520] leading-snug break-words min-w-0"
                >
                  <span className="tabular-nums">{timeRangeLabel}</span>
                  <span aria-hidden="true"> · </span>
                  <span>{resolvedLocation}</span>
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 pl-9 text-[11px] text-[#6E6259]">
                {characterName && <span className="font-medium text-[#534A43]">{characterName}</span>}
                {slot.locked_by_user && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#EEF1F5] text-[#4C627A] font-semibold">
                    <Lock className="w-2.5 h-2.5" aria-hidden="true" />
                    <span>已锁定</span>
                  </span>
                )}
                {hasUserDate && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FCE6DC] border border-[#EAB6A0] text-[#A84326] font-semibold">
                    <Heart className="w-2.5 h-2.5 fill-current" aria-hidden="true" />
                    <span>和{userBadgeName}约好了</span>
                  </span>
                )}
                {isSplitHour && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FDF3EE] border border-[#F2D9CC] text-[#A45035] font-semibold">
                    <Layers className="w-2.5 h-2.5" aria-hidden="true" />
                    <span>已细化子段</span>
                  </span>
                )}
              </div>
            </div>

            <button
              ref={closeBtnRef}
              type="button"
              autoFocus
              disabled={isBusy}
              onClick={() => dialogRef.current?.close('close')}
              aria-label="关闭时段操作抽屉"
              className={`min-w-9 min-h-9 inline-flex items-center justify-center rounded-xl hover:bg-[#FAF7F2] text-[#6E6259] hover:text-[#2C2520] disabled:opacity-50 shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </header>

          {/* Form wrapping scrollable body + pinned footer */}
          <form
            ref={formRef}
            noValidate
            onSubmit={handleSubmit}
            className="flex-1 min-h-0 max-h-[calc(85dvh-var(--sat)-var(--sab))] flex flex-col overflow-hidden"
          >
            <div className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-5 py-4 space-y-4 tide-thin-scrollbar">
              {/* Inline Action Feedback Banner (visible above top-layer backdrop) */}
              {actionFeedback?.text && (
                <div
                  data-testid="drawer-action-feedback"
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

              {/* Quick Actions Bar */}
              <section aria-label="快捷操作" className="space-y-2">
                <div className="text-[11px] font-semibold text-[#6E6259]">快捷操作</div>
                <div className="flex flex-wrap items-center gap-2">
                  {/* Lock / Unlock */}
                  <button
                    type="button"
                    data-testid="drawer-lock-btn"
                    aria-pressed={slot.locked_by_user}
                    disabled={isBusy}
                    onClick={() => void onToggleLock(slot)}
                    className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-semibold motion-safe:transition-colors cursor-pointer disabled:opacity-55 ${FOCUS_RING} ${
                      slot.locked_by_user
                        ? 'bg-[#EEF2F6] border-[#CBD6E2] text-[#3F5872] hover:bg-[#E2E9F0]'
                        : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#534A43] hover:border-[#C86D4E] hover:text-[#B35B3D]'
                    }`}
                  >
                    {locking ? (
                      <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                    ) : slot.locked_by_user ? (
                      <Unlock className="w-3.5 h-3.5" aria-hidden="true" />
                    ) : (
                      <Lock className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>{slot.locked_by_user ? '解锁此段' : '加锁此段'}</span>
                  </button>

                  {/* Invite (only when future/current and not already invited) */}
                  {showInviteBtn && (
                    <button
                      type="button"
                      data-testid="drawer-invite-btn"
                      disabled={isBusy}
                      onClick={() => void onInvite(slot)}
                      className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border bg-[#FFF7F3] border-[#ECC8B8] text-[#B35B3D] hover:bg-[#C86D4E] hover:text-white hover:border-[#C86D4E] text-xs font-semibold motion-safe:transition-colors cursor-pointer disabled:opacity-55 ${FOCUS_RING}`}
                    >
                      {inviting ? (
                        <Loader2
                          className="w-3.5 h-3.5 motion-safe:animate-spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <CalendarHeart className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>{inviting ? '锁定约定中…' : '约她一起'}</span>
                    </button>
                  )}

                  {/* Split 15 min */}
                  <button
                    type="button"
                    data-testid="drawer-split-btn"
                    disabled={isBusy || !canSplit}
                    onClick={() => onOpenSplit(slot.hour)}
                    className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border bg-[#FAF7F2] hover:bg-[#EEF4F0] border-[#E8E0D5] hover:border-[#C3D8CA] text-xs font-semibold text-[#534A43] hover:text-[#355A44] motion-safe:transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${FOCUS_RING}`}
                  >
                    <Scissors className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>
                      {!canSplit ? '已细化 4 段' : isSplitHour ? '继续细化 15 分钟' : '细化 15 分钟'}
                    </span>
                  </button>

                  {/* Merge Hour (only when split) */}
                  {isSplitHour && (
                    <button
                      type="button"
                      data-testid="drawer-merge-btn"
                      disabled={isBusy}
                      onClick={() => onRequestMerge(slot.hour)}
                      className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border bg-[#FAF7F2] hover:bg-[#FDF3E3] border-[#E8E0D5] hover:border-[#E5C994] text-xs font-semibold text-[#6E6259] hover:text-[#8E5814] motion-safe:transition-colors cursor-pointer disabled:opacity-55 ${FOCUS_RING}`}
                    >
                      {merging ? (
                        <Loader2
                          className="w-3.5 h-3.5 motion-safe:animate-spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <Merge className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>{merging ? '合并中…' : '合并整点'}</span>
                    </button>
                  )}

                  {/* Revision History (only when revisions exist) */}
                  {showRevisionBtn && (
                    <button
                      type="button"
                      data-testid="drawer-revision-btn"
                      disabled={isBusy}
                      onClick={() => onOpenRevisions(slot.hour)}
                      className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border bg-[#FDF6E4] hover:bg-[#FAE9C6] border-[#ECCF9B] text-xs font-semibold text-[#945C14] motion-safe:transition-colors cursor-pointer disabled:opacity-55 ${FOCUS_RING}`}
                    >
                      <GitCompareArrows className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>
                        修订记录{revisionCount > 0 ? ` (${revisionCount})` : ''}
                      </span>
                    </button>
                  )}
                </div>
              </section>

              <hr className="border-[#EFE8DC]" />

              {/* Edit Details Form Fields */}
              <div className="space-y-3.5">
                {/* Room selector grouped by place */}
                <div className="space-y-1 min-w-0">
                  <label
                    htmlFor={roomFieldId}
                    className="flex items-center gap-1 text-xs font-semibold text-[#534A43]"
                  >
                    <MapPin className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                    <span>所在地点与房间</span>
                  </label>
                  <select
                    id={roomFieldId}
                    name="room_id"
                    data-testid="drawer-room-select"
                    disabled={isBusy}
                    value={roomId}
                    onChange={(e) => setRoomId(e.target.value)}
                    className={`w-full min-w-0 max-w-full min-h-10 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#DFD5C7] text-base sm:text-xs text-[#2C2520] disabled:opacity-60 ${FOCUS_RING}`}
                  >
                    <option value="">（未指定房间）</option>
                    {!roomExistsInPlaces && roomId && (
                      <option value={roomId}>
                        当前房间（{slot.room_name || roomId}）
                      </option>
                    )}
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

                {/* Activity text (Enter + IME protected) */}
                <div className="space-y-1 min-w-0">
                  <label
                    htmlFor={activityFieldId}
                    className="block text-xs font-semibold text-[#534A43]"
                  >
                    活动内容 <span className="text-[#C2413B]" aria-hidden="true">*</span>
                  </label>
                  <input
                    ref={activityInputRef}
                    id={activityFieldId}
                    name="activity"
                    type="text"
                    required
                    maxLength={200}
                    enterKeyHint="done"
                    data-testid="drawer-activity-input"
                    disabled={isBusy}
                    aria-invalid={activityError ? 'true' : undefined}
                    aria-describedby={activityError ? activityErrorId : undefined}
                    value={activity}
                    onChange={(e) => {
                      const next = e.target.value;
                      setActivity(next);
                      setActivityTouched(true);
                      if (activityError && next.trim()) {
                        setActivityError(null);
                      }
                    }}
                    onBlur={() => {
                      if (activityTouched) {
                        setActivityError(validateActivityValue(activity));
                      }
                    }}
                    onKeyDown={handleActivityKeyDown}
                    placeholder="例如：在窗边卡座喝手冲咖啡"
                    className={`tide-validated-field w-full min-w-0 min-h-10 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#DFD5C7] text-base sm:text-xs text-[#2C2520] disabled:opacity-60 ${FOCUS_RING}`}
                  />
                  {activityError && (
                    <p
                      id={activityErrorId}
                      role="alert"
                      className="text-xs font-medium text-[#B93832]"
                    >
                      {activityError}
                    </p>
                  )}
                </div>

                {/* Detail Note */}
                <div className="space-y-1 min-w-0">
                  <label
                    htmlFor={noteFieldId}
                    className="block text-xs font-semibold text-[#534A43]"
                  >
                    补充备注（可选）
                  </label>
                  <textarea
                    id={noteFieldId}
                    name="detail_note"
                    rows={3}
                    data-testid="drawer-note-input"
                    disabled={isBusy}
                    value={detailNote}
                    onChange={(e) => setDetailNote(e.target.value)}
                    placeholder="心情、小约定或细节补充…"
                    className={`tide-autogrow-textarea w-full min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#DFD5C7] text-base sm:text-xs text-[#2C2520] resize-y min-h-[4.5rem] disabled:opacity-60 ${FOCUS_RING}`}
                  />
                </div>

                {/* Companion multi-select pills */}
                <fieldset className="space-y-2 min-w-0">
                  <legend className="flex items-center gap-1.5 text-xs font-semibold text-[#534A43]">
                    <Users className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>同行人（可选）</span>
                  </legend>
                  <div className="flex flex-wrap items-center gap-2 pt-0.5">
                    {(() => {
                      const userCheckId = `${fieldPrefix}-comp-user`;
                      const checked = companions.includes('user');
                      return (
                        <label
                          htmlFor={userCheckId}
                          className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border text-xs motion-safe:transition-colors cursor-pointer ${
                            checked
                              ? 'bg-[#FCEEE8] border-[#EAB6A0] text-[#A84326] font-semibold'
                              : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#2C2520] hover:border-[#D6C7B5]'
                          }`}
                        >
                          <input
                            id={userCheckId}
                            name="companion_with"
                            value="user"
                            type="checkbox"
                            data-testid="drawer-companion-user"
                            disabled={isBusy}
                            checked={checked}
                            onChange={() => toggleCompanion('user')}
                            className={`rounded accent-[#C86D4E] ${FOCUS_RING}`}
                          />
                          <span>{userBadgeName}（我）</span>
                        </label>
                      );
                    })()}

                    {otherCharacters.map((ch) => {
                      const checkId = `${fieldPrefix}-comp-${ch.id}`;
                      const checked = companions.includes(ch.id);
                      return (
                        <label
                          key={ch.id}
                          htmlFor={checkId}
                          className={`min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border text-xs motion-safe:transition-colors cursor-pointer ${
                            checked
                              ? 'bg-[#ECF4EE] border-[#BBD6C4] text-[#2E5D42] font-semibold'
                              : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#2C2520] hover:border-[#D6C7B5]'
                          }`}
                        >
                          <input
                            id={checkId}
                            name="companion_with"
                            value={ch.id}
                            type="checkbox"
                            data-testid={`drawer-companion-${ch.id}`}
                            disabled={isBusy}
                            checked={checked}
                            onChange={() => toggleCompanion(ch.id)}
                            className={`rounded accent-[#5E836D] ${FOCUS_RING}`}
                          />
                          <span>{ch.name}</span>
                        </label>
                      );
                    })}
                  </div>
                </fieldset>

                {/* Lock on save checkbox */}
                <div className="pt-1">
                  <label
                    htmlFor={lockOnSaveId}
                    className="min-h-9 inline-flex items-center gap-2 text-xs text-[#534A43] cursor-pointer"
                  >
                    <input
                      id={lockOnSaveId}
                      name="locked_by_user"
                      type="checkbox"
                      data-testid="drawer-lock-on-save"
                      disabled={isBusy}
                      checked={lockedOnSave}
                      onChange={(e) => setLockedOnSave(e.target.checked)}
                      className={`w-4 h-4 rounded accent-[#C86D4E] ${FOCUS_RING}`}
                    />
                    <span>保存后自动锁定此段（防止重生成覆盖）</span>
                  </label>
                </div>

                {/* Read-only execution receipt preview if available */}
                {slot.execution_receipt && (
                  <div className="text-[11px] text-[#4A6E58] bg-[#F3F8F4] border border-[#DCECE0] rounded-xl px-3 py-2 break-words">
                    <span className="font-semibold">执行回执：</span>
                    <span>{slot.execution_receipt}</span>
                  </div>
                )}
              </div>
            </div>

            {/* Pinned Bottom Action Bar */}
            <footer className="shrink-0 px-4 sm:px-5 py-3 border-t border-[#EFE8DC] bg-[#FFFDFA] flex items-center justify-end gap-2">
              <button
                type="button"
                data-testid="drawer-cancel-btn"
                disabled={isBusy}
                onClick={() => dialogRef.current?.close('cancel')}
                className={`min-h-9 px-4 py-2 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#534A43] disabled:opacity-50 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                取消
              </button>
              <button
                type="submit"
                data-testid="drawer-save-btn"
                disabled={isBusy}
                className={`min-h-9 inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-60 text-white text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                {saving ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Check className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>{saving ? '保存中…' : '保存修改'}</span>
              </button>
            </footer>
          </form>
        </>
      )}
    </dialog>
  );
}

export default SlotActionDrawer;
