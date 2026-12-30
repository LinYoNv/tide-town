import {
  Fragment,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import { Link, useLocation, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import {
  ArrowDown,
  ArrowLeft,
  ArrowUpRight,
  X,
  Eye,
  Undo2,
  ChevronUp,
  MoreHorizontal,
  Sparkles,
  AlertCircle,
  MapPin,
  Smartphone,
  ArrowRight,
  Loader2,
  Moon,
  Sun,
  Sunset,
  CloudSun,
  Clock,
  CalendarClock,
  CalendarDays,
  Shirt,
  Lock,
  Gift,
  Brain,
  Check,
  Footprints,
  Search,
  Volume2,
  Image as ImageIcon,
  ImagePlus,
  PauseCircle,
  PlayCircle,
  Send,
  Tv,
} from 'lucide-react';
import {
  getCachedTvConfig,
  getTvConfig,
  getTvSession,
  loadTvMedia,
  openTv,
  subscribeTvConfig,
  syncTvState,
} from '../api/tv';
import {
  BreathingTypingDots,
  ChatMessageBubble,
  type AudioAssetReadyMeta,
  type GenerateImageRequestMode,
} from '../components/chat/ChatMessageBubble';
import { TvPlayerPanel, type TvTimeReportSnapshot } from '../components/chat/TvPlayerPanel';
import {
  ChatComposer,
  compressImageFilesForUpload,
  type ChatComposerHandle,
  type ChatMentionCandidate,
} from '../components/chat/ChatComposer';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ImageLightbox } from '../components/ImageLightbox';
import { OutfitQuickPopover } from '../components/OutfitQuickPopover';
import { StorybookAvatar } from '../components/StorybookAvatar';
import {
  ApiError,
  api,
  buildApiUrl,
  isCharacterTransitExpired,
  normalizeChatAttachment,
  normalizeCurrentOutfit,
  normalizeMessage,
  normalizeMessageReplyTo,
  normalizeTvShareMetadata,
  wakeInPersonRoom,
  type SseEvent,
} from '../lib/api';
import {
  clearPendingSendDraft,
  formatStorybookDateBookmark,
  getLocalDateKey,
  loadChatDraft,
  loadPendingSendDraft,
  mergeRecoveredDraft,
  savePendingSendDraft,
  type PendingSendDraft,
} from '../lib/chatDrafts';
import { getChatAssistPresetMeta } from '../lib/chatAssistPresets';
import {
  CHARACTER_ARCHIVE_COPY,
  formatArchivedDmBannerText,
  formatToggleEnabledToast,
  isArchivedPhoneDm,
} from '../lib/characterArchive';
import { buildHighlightedSnippetParts } from '../lib/chatSearchHighlight';
import {
  parseDirectedSceneSsePayload,
  type DirectedSceneTransport,
} from '../lib/directedScenes';
import {
  DEFAULT_NEAR_BOTTOM_THRESHOLD_PX,
  PROGRAMMATIC_AUTO_SCROLL_GRACE_MS,
  PROGRAMMATIC_SMOOTH_SCROLL_GRACE_MS,
  SNAP_BOTTOM_EPSILON_PX,
  TOUCH_SCROLL_UP_THRESHOLD_PX,
  USER_SCROLL_INTENT_WINDOW_MS,
  computeDistanceFromBottom,
  computeNextPinTimeoutDelayMs,
  isProgrammaticScrollActive,
  isUpwardScrollKeyEvent,
  isWithinBottomThreshold,
  resolveScrollEventState,
  shouldArmInitialBottomPin,
  shouldSnapToBottomOnContentGrowth,
  type ProgrammaticScrollGuard,
} from '../lib/chatAutoScroll';
import {
  applyAirTypingSseStep,
  createSelectingAirTypingStatus,
  formatTypingStatus,
  hasActiveSnapshotPendingWork,
  pruneAirTypingStatus,
  resolveAirTypingStatusFromSnapshot,
  resolveVisibleAirTypingStatus,
  shouldSyncRoomAfterSseEnd,
  type AirTypingState,
} from '../lib/chatTypingStatus';
import {
  formatIncomingTransitActivityText,
  formatIncomingTransitPillHint,
  formatIncomingTransitsBannerText,
  formatIncomingTransitsHeadline,
  formatMixedPhaseTransitSummary,
  formatTransitHeadingVerb,
  getNextDressingEndMs,
  isTransitDressing,
  isWalkIdTombstoned,
} from '../lib/transitPhase';
import {
  StreamDraftRegistry,
  applyActiveSnapshotToTimeline,
  extractStreamFallbackMeta,
  formatModelFallbackToast,
  markPreSnapshotClosedDrafts,
  normalizeDraftId,
  parseStreamTimestampMs,
  prepareTimelineForInterruptSend,
  upsertPersistedMessage,
  type ParsedPersistedMessage,
} from '../lib/chatStreamMerge';
import {
  extractProactivePushPayload,
  isTestOnlyProactivePush,
  registerActiveInPersonRoom,
  registerActivePhoneRoom,
} from '../lib/proactiveBridge';
import { formatMoveNoticeReason } from '../lib/transitNotice';
import type { TvConfigResponse, TvRoomSession } from '../lib/tvTypes';
import type {
  Character,
  CharacterMovedNotice,
  CharacterTransit,
  ChatAttachment,
  ChatImageMode,
  ChatSearchResultItem,
  CurrentOutfit,
  MemoryCuratedBadge,
  MessageReplyTo,
  TimeOfDay,
  TimelineMessage,
  TimelineMessageMetadata,
  TownDigestResponse,
  TownPlace,
  TvShareMetadata,
  WardrobeItem,
  WardrobePendingGift,
} from '../lib/types';
import {
  getWardrobeCategoryMeta,
  resolveWardrobeImageUrl,
  wardrobeApi,
} from '../lib/wardrobeApi';
import { townWs, type WsMessage } from '../lib/ws';
import {
  findRoomMeta,
  isSameRoomAsUser,
  normalizePhoneRoomKey,
  useAppStore,
} from '../stores/appStore';

const TIMELINE_PAGE_SIZE = 50;
const MAX_JUMP_FETCH_PAGES = 4;
const NEAR_BOTTOM_THRESHOLD_PX = DEFAULT_NEAR_BOTTOM_THRESHOLD_PX;
const AUTOPLAY_VOICE_STORAGE_KEY = 'rp_town_chat_autoplay_voice';
const ROOM_BG_STORAGE_KEY = 'rp_town_chat_room_bg';
const TV_PRE_SEND_SYNC_TIMEOUT_MS = 180;
const TV_PRE_SEND_FLUSH_FRAME_TIMEOUT_MS = 280;
const JOINT_MOVE_NAV_DELAY_MS = 700;
const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const EMPTY_TRANSITS: CharacterTransit[] = [];
const EMPTY_CHARS: Character[] = [];
const EMPTY_MENTION_CANDIDATES: ChatMentionCandidate[] = [];

const TOD_AMBIENCE_TINT_CLS: Record<TimeOfDay, string> = {
  morning: 'bg-gradient-to-b from-[#DCEBF7]/32 via-[#EAF3FA]/14 to-transparent',
  afternoon: 'bg-gradient-to-b from-[#FFF3D8]/24 via-[#FAF0DE]/10 to-transparent',
  dusk: 'bg-gradient-to-b from-[#F5C596]/30 via-[#F8DCC0]/14 to-transparent',
  night: 'bg-gradient-to-b from-[#2A3950]/18 via-[#DFB47C]/12 to-transparent',
};

function readIsMobileViewport(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(max-width: 1023px)').matches;
}

function readStoredAutoPlayVoice(): boolean {
  try {
    return localStorage.getItem(AUTOPLAY_VOICE_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function readStoredShowRoomBg(): boolean {
  try {
    return localStorage.getItem(ROOM_BG_STORAGE_KEY) !== '0';
  } catch {
    return true;
  }
}

function getMaxPersistedMessageId(list: TimelineMessage[]): number {
  let maxId = 0;
  for (const m of list) {
    if (m.id > maxId && !m.recalled_at) {
      maxId = m.id;
    }
  }
  return maxId;
}

interface ChatRoomPageProps {
  mode: 'in_person' | 'phone';
}

interface CuratedBadgeItem extends MemoryCuratedBadge {
  anchor_msg_id: number | null;
}

interface PendingJointMoveState {
  fromRoomId: string;
  toRoomId: string;
  toRoomName: string;
  companionLabel: string;
}

const DEFAULT_PHONE_ASLEEP_NOTICES = new Set([
  '她现在睡着了，醒来后会看到你的消息',
  '她现在睡着了，醒来后会看到群消息',
]);

interface AsleepNoticeItem {
  key: string;
  characterId?: string;
  charName: string;
  customText: string | null;
  messageId?: number;
}

function normalizeAsleepNoticeItem(
  data: Record<string, unknown>,
  charMap: Map<string, Character>,
  fallbackMessageId?: number | null,
): AsleepNoticeItem {
  const cid = readTrimmedString(data.character_id);
  const charName =
    readTrimmedString(data.character_name) ||
    (cid ? charMap.get(cid)?.name : undefined) ||
    '她';
  const rawText = readTrimmedString(data.message) ?? readTrimmedString(data.notice) ?? null;
  let customText: string | null = null;
  if (
    rawText &&
    !DEFAULT_PHONE_ASLEEP_NOTICES.has(rawText) &&
    rawText !== `${charName}现在睡着了，醒来后会看到你的消息` &&
    rawText !== `${charName}现在睡着了，醒来后会看到群消息`
  ) {
    customText =
      charName !== '她' && rawText.startsWith('她') && !rawText.includes(charName)
        ? `${charName}${rawText.slice(1)}`
        : rawText;
  }
  const parsedMessageId = parsePositiveInt(data.message_id);
  const resolvedMessageId =
    parsedMessageId ??
    (typeof fallbackMessageId === 'number' &&
    Number.isInteger(fallbackMessageId) &&
    fallbackMessageId > 0
      ? fallbackMessageId
      : undefined);
  return {
    key: cid || charName || rawText || 'asleep',
    characterId: cid,
    charName,
    customText,
    messageId: resolvedMessageId,
  };
}

function formatAsleepNoticeLines(items: AsleepNoticeItem[], isGroup: boolean): string[] {
  if (items.length === 0) return [];
  const defaultNames: string[] = [];
  const customLines: string[] = [];

  for (const item of items) {
    if (item.customText) {
      if (!customLines.includes(item.customText)) {
        customLines.push(item.customText);
      }
    } else if (!defaultNames.includes(item.charName)) {
      defaultNames.push(item.charName);
    }
  }

  const lines: string[] = [];
  if (defaultNames.length > 0) {
    const subject = defaultNames.join('、');
    lines.push(
      isGroup
        ? `${subject}现在睡着了，醒来后会看到群消息`
        : `${subject}现在睡着了，醒来后会看到你的消息`,
    );
  }
  lines.push(...customLines);
  return lines;
}

function parsePositiveInt(val: unknown): number | null {
  if (typeof val === 'number' && Number.isInteger(val) && val > 0) return val;
  if (typeof val === 'string' && /^\d+$/.test(val.trim())) {
    const n = Number.parseInt(val.trim(), 10);
    return n > 0 ? n : null;
  }
  return null;
}

function computeTransitRemainingSec(
  arriveAt: string | null | undefined,
  nowMs: number,
  fallbackDurationMs?: number | null,
): number {
  if (typeof arriveAt === 'string' && arriveAt.trim()) {
    const arriveMs = Date.parse(arriveAt);
    if (Number.isFinite(arriveMs)) {
      return Math.max(1, Math.ceil((arriveMs - nowMs) / 1000));
    }
  }
  if (typeof fallbackDurationMs === 'number' && Number.isFinite(fallbackDurationMs) && fallbackDurationMs > 0) {
    return Math.max(1, Math.ceil(fallbackDurationMs / 1000));
  }
  return 1;
}

function getMaxTimelineSeq(list: TimelineMessage[]): {
  maxSeq: number;
  maxCharSeq: number;
} {
  let maxSeq = 0;
  let maxCharSeq = 0;
  for (const m of list) {
    if (m.id <= 0 || m.recalled_at) continue;
    const seq = typeof m.seq === 'number' && Number.isFinite(m.seq) ? Math.floor(m.seq) : 0;
    if (seq > maxSeq) maxSeq = seq;
    if (m.sender_type === 'character' && seq > maxCharSeq) {
      maxCharSeq = seq;
    }
  }
  return { maxSeq, maxCharSeq };
}

function extractMemoryCuratedPayload(raw: Record<string, unknown>): {
  mutation_id: string;
  summary: string;
  character_id?: string;
  message_id: number | null;
  room_key?: string;
  action?: string;
} | null {
  const inner =
    raw.payload && typeof raw.payload === 'object' && !Array.isArray(raw.payload)
      ? (raw.payload as Record<string, unknown>)
      : raw;
  const mutationId = String(raw.mutation_id ?? inner.mutation_id ?? '').trim();
  if (!mutationId) return null;

  const rawSummary = raw.summary ?? inner.summary;
  const summary =
    typeof rawSummary === 'string' && rawSummary.trim()
      ? rawSummary.trim()
      : '已更新相关记忆';
  const characterId =
    typeof raw.character_id === 'string' && raw.character_id
      ? raw.character_id
      : typeof inner.character_id === 'string' && inner.character_id
        ? inner.character_id
        : undefined;
  const roomKeyVal =
    typeof raw.room_key === 'string' && raw.room_key
      ? raw.room_key
      : typeof inner.room_key === 'string' && inner.room_key
        ? inner.room_key
        : undefined;
  const messageId = parsePositiveInt(raw.message_id ?? inner.message_id);
  const action =
    typeof raw.action === 'string' && raw.action
      ? raw.action
      : typeof inner.action === 'string' && inner.action
        ? inner.action
        : undefined;

  return {
    mutation_id: mutationId,
    summary,
    character_id: characterId,
    message_id: messageId,
    room_key: roomKeyVal,
    action,
  };
}


const PENDING_SEND_UPDATED_EVENT = 'rp-town:pending-send-updated';
const inFlightSendAttemptIds = new Set<string>();

function notifyPendingSendUpdated(roomKey: string): void {
  if (typeof window === 'undefined' || !roomKey) return;
  try {
    window.dispatchEvent(new CustomEvent(PENDING_SEND_UPDATED_EVENT, { detail: { roomKey } }));
  } catch {
    // ignore dispatch errors in restricted runtimes
  }
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function revokeAttachmentBlobUrl(att: ChatAttachment | null | undefined): void {
  const url = att?.url;
  if (typeof url === 'string' && url.startsWith('blob:') && typeof URL !== 'undefined') {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore revoke errors
    }
  }
}

interface ActiveSseSession {
  roomKey: string;
  runId?: string;
  controller: AbortController;
  detached: boolean;
  serverAccepted: boolean;
  userStopped: boolean;
  userSaved: boolean;
  streamEndedNormally?: boolean;
  expectingFollowup?: boolean;
  sendAttemptId?: string;
  sendRawContent?: string;
  regenerateTargetMsg?: TimelineMessage;
  regenerateOriginalMsgs?: TimelineMessage[];
  regenerateSnapshotById?: Map<number, TimelineMessage>;
  replacementSaved?: boolean;
  restoredByServer?: boolean;
  restoreToastShown?: boolean;
  needsDirectedSceneSync?: boolean;
  needsSupersededSync?: boolean;
}

interface PendingAudioPatch {
  audio_asset_id?: string | null;
  audio_duration_ms?: number | null;
  audio_used_default_voice?: boolean;
  audio_generating?: boolean;
  audio_target_sec?: number | null;
  audio_error?: string | null;
}

function parseOptionalMetadata(raw: unknown): TimelineMessageMetadata | null {
  if (!raw) return null;
  let obj: Record<string, unknown> | null = null;
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    obj = raw as Record<string, unknown>;
  } else if (typeof raw === 'string' && raw.trim()) {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        obj = parsed as Record<string, unknown>;
      }
    } catch {
      return null;
    }
  }
  if (!obj) return null;
  const out: TimelineMessageMetadata = { ...obj };
  if ('tv_share' in obj) {
    out.tv_share = normalizeTvShareMetadata(obj.tv_share);
  }
  if ('burst_group_id' in obj) {
    const rawGroupId = typeof obj.burst_group_id === 'string' ? obj.burst_group_id.trim() : '';
    if (rawGroupId) {
      out.burst_group_id = rawGroupId;
    } else {
      delete out.burst_group_id;
    }
  }
  if ('burst_index' in obj) {
    const idx = readOptionalFiniteNumber(obj.burst_index);
    if (idx !== null && Number.isInteger(idx) && idx >= 0) {
      out.burst_index = idx;
    } else {
      delete out.burst_index;
    }
  }
  if ('burst_total' in obj) {
    const total = readOptionalFiniteNumber(obj.burst_total);
    if (total !== null && Number.isInteger(total) && total >= 1) {
      out.burst_total = total;
    } else {
      delete out.burst_total;
    }
  }
  return out;
}

function applyPendingAudioPatch(
  msg: TimelineMessage,
  patch: PendingAudioPatch,
): TimelineMessage {
  if (patch.audio_asset_id) {
    return {
      ...msg,
      audio_asset_id: patch.audio_asset_id,
      audio_duration_ms:
        patch.audio_duration_ms !== undefined
          ? patch.audio_duration_ms
          : (msg.audio_duration_ms ?? null),
      audio_used_default_voice:
        patch.audio_used_default_voice !== undefined
          ? patch.audio_used_default_voice
          : msg.audio_used_default_voice,
      audio_generating: false,
      audio_error: null,
    };
  }
  if (msg.audio_asset_id) {
    return msg;
  }
  if (patch.audio_generating) {
    return {
      ...msg,
      audio_generating: true,
      audio_target_sec: patch.audio_target_sec ?? msg.audio_target_sec ?? null,
      audio_error: null,
    };
  }
  if (patch.audio_error) {
    return {
      ...msg,
      audio_generating: false,
      audio_error: patch.audio_error,
    };
  }
  return msg;
}

/**
 * Merge incoming persisted timeline messages by ID without wiping previously
 * paginated older history or in-flight optimistic/streaming bubbles.
 */
function mergeTimelineById(
  prev: TimelineMessage[],
  incomingRaw: TimelineMessage[],
  opts?: {
    preserveLocalAudio?: boolean;
    bookmarkedIds?: Set<number>;
  },
): TimelineMessage[] {
  const preserveAudio = opts?.preserveLocalAudio !== false;
  const bookmarkedIds = opts?.bookmarkedIds;
  const incoming = incomingRaw.filter((m) => !m.recalled_at && m.id > 0);
  const inflight = prev.filter((m) => (m._streaming || m._pending) && m.id < 0);

  const byId = new Map<number, TimelineMessage>();
  for (const m of prev) {
    if (m.id > 0 && !m.recalled_at) {
      byId.set(m.id, m);
    }
  }
  for (const inc of incoming) {
    const existing = byId.get(inc.id);
    const mergedBookmarked =
      inc.bookmarked !== undefined
        ? inc.bookmarked
        : existing?.bookmarked !== undefined
          ? existing.bookmarked
          : bookmarkedIds?.has(inc.id) ?? false;
    const resolvedAudioAssetId =
      inc.audio_asset_id ?? (preserveAudio ? existing?.audio_asset_id ?? null : null);
    const resolvedDurationMs =
      inc.audio_duration_ms !== undefined && inc.audio_duration_ms !== null
        ? inc.audio_duration_ms
        : preserveAudio
          ? existing?.audio_duration_ms ?? null
          : null;
    const resolvedUsedDefaultVoice =
      inc.audio_used_default_voice !== undefined
        ? inc.audio_used_default_voice
        : preserveAudio
          ? existing?.audio_used_default_voice
          : undefined;
    byId.set(inc.id, {
      ...(existing ?? {}),
      ...inc,
      audio_asset_id: resolvedAudioAssetId,
      audio_duration_ms: resolvedDurationMs,
      audio_used_default_voice: resolvedUsedDefaultVoice,
      audio_generating: resolvedAudioAssetId
        ? false
        : (inc.audio_generating ?? existing?.audio_generating ?? false),
      audio_target_sec: inc.audio_target_sec ?? existing?.audio_target_sec ?? null,
      audio_error: resolvedAudioAssetId
        ? null
        : (inc.audio_error ?? existing?.audio_error ?? null),
      metadata:
        existing?.metadata && inc.metadata
          ? { ...existing.metadata, ...inc.metadata }
          : (inc.metadata ?? existing?.metadata ?? null),
      bookmarked: mergedBookmarked,
      _streaming: false,
      _pending: false,
    });
  }

  const sorted = Array.from(byId.values()).toSorted((a, b) => {
    const seqDiff = (a.seq || 0) - (b.seq || 0);
    return seqDiff !== 0 ? seqDiff : a.id - b.id;
  });
  return inflight.length > 0 ? [...sorted, ...inflight] : sorted;
}

export function collectBurstSiblingMessages(
  messages: ReadonlyArray<TimelineMessage>,
  target: TimelineMessage,
): TimelineMessage[] {
  const groupId =
    target.sender_type === 'character' && typeof target.metadata?.burst_group_id === 'string'
      ? target.metadata.burst_group_id.trim()
      : '';
  if (!groupId) {
    return [target];
  }
  const byId = new Map<number, TimelineMessage>();
  for (const m of messages) {
    if (
      m.id > 0 &&
      !m.recalled_at &&
      m.sender_type === 'character' &&
      m.sender_id === target.sender_id &&
      m.room_key === target.room_key &&
      typeof m.metadata?.burst_group_id === 'string' &&
      m.metadata.burst_group_id.trim() === groupId
    ) {
      byId.set(m.id, m);
    }
  }
  if (target.id > 0 && !byId.has(target.id)) {
    byId.set(target.id, target);
  }
  return Array.from(byId.values()).toSorted((a, b) => {
    const seqDiff = (a.seq || 0) - (b.seq || 0);
    return seqDiff !== 0 ? seqDiff : a.id - b.id;
  });
}

function lookupTimelineMessageById(
  id: number,
  sources: ReadonlyArray<
    ReadonlyMap<number, TimelineMessage> | ReadonlyArray<TimelineMessage> | undefined
  >,
): TimelineMessage | undefined {
  for (const src of sources) {
    if (!src) continue;
    if (Array.isArray(src)) {
      const hit = src.find((m) => m.id === id);
      if (hit) return hit;
    } else {
      const hit = (src as ReadonlyMap<number, TimelineMessage>).get(id);
      if (hit) return hit;
    }
  }
  return undefined;
}

/**
 * Restrict WS `message.recalled` capture strictly to the active regenerate target
 * itself or siblings sharing the same character, room, and non-empty `burst_group_id`.
 * Prevents unrelated recalls from another client/device in the same room from leaking
 * into the regenerate rollback snapshot and resurfacing on failure.
 */
export function filterRegenerateRelatedRecalledIds(
  recalledIds: Iterable<number>,
  target: TimelineMessage | undefined,
  ...sources: ReadonlyArray<
    ReadonlyMap<number, TimelineMessage> | ReadonlyArray<TimelineMessage> | undefined
  >
): Set<number> {
  const allowed = new Set<number>();
  if (!target || target.id <= 0) return allowed;

  const targetGroupId =
    target.sender_type === 'character' && typeof target.metadata?.burst_group_id === 'string'
      ? target.metadata.burst_group_id.trim()
      : '';

  for (const rawId of recalledIds) {
    if (!Number.isInteger(rawId) || rawId <= 0) continue;
    if (rawId === target.id) {
      allowed.add(rawId);
      continue;
    }
    if (!targetGroupId) continue;
    const cand = lookupTimelineMessageById(rawId, sources);
    if (
      cand &&
      cand.sender_type === 'character' &&
      cand.sender_id === target.sender_id &&
      cand.room_key === target.room_key &&
      typeof cand.metadata?.burst_group_id === 'string' &&
      cand.metadata.burst_group_id.trim() === targetGroupId
    ) {
      allowed.add(rawId);
    }
  }

  return allowed;
}

export function mergeRegenerateOriginalMessages(
  existing: ReadonlyArray<TimelineMessage> | undefined,
  recalledIds: Iterable<number>,
  ...sources: ReadonlyArray<ReadonlyMap<number, TimelineMessage> | ReadonlyArray<TimelineMessage> | undefined>
): TimelineMessage[] {
  const byId = new Map<number, TimelineMessage>();
  if (existing) {
    for (const m of existing) {
      if (m.id > 0) byId.set(m.id, m);
    }
  }
  const wanted = new Set<number>();
  for (const rawId of recalledIds) {
    if (Number.isInteger(rawId) && rawId > 0 && !byId.has(rawId)) {
      wanted.add(rawId);
    }
  }
  if (wanted.size > 0) {
    for (const src of sources) {
      if (!src || wanted.size === 0) continue;
      if (Array.isArray(src)) {
        for (const m of src) {
          if (wanted.has(m.id)) {
            byId.set(m.id, m);
            wanted.delete(m.id);
          }
        }
      } else {
        for (const id of Array.from(wanted)) {
          const hit = (src as ReadonlyMap<number, TimelineMessage>).get(id);
          if (hit) {
            byId.set(id, hit);
            wanted.delete(id);
          }
        }
      }
    }
  }
  return Array.from(byId.values()).toSorted((a, b) => {
    const seqDiff = (a.seq || 0) - (b.seq || 0);
    return seqDiff !== 0 ? seqDiff : a.id - b.id;
  });
}

export interface ParsedRestoredMessagesEvent {
  roomKey: string | undefined;
  runId: string | null;
  messageIds: Set<number>;
  messages: TimelineMessage[];
}

export interface RegenerateRestoredSessionLike {
  runId?: string | null;
  regenerateTargetMsg?: Pick<TimelineMessage, 'id'> | null;
  regenerateOriginalMsgs?: ReadonlyArray<Pick<TimelineMessage, 'id'>> | null;
}

/**
 * Determine whether an incoming `restored` / `message.restored` event belongs to
 * the currently active regenerate session and should consume its rollback snapshot.
 * Unrelated restores in the same room still merge into the timeline, but MUST NEVER
 * clear or mark `restoredByServer` on another active regenerate session.
 */
export function shouldConsumeRestoredForActiveRegenerate(
  restoredIds: Iterable<number>,
  restoredRunId: string | null | undefined,
  session: RegenerateRestoredSessionLike | null | undefined,
): boolean {
  if (!session) return false;

  const targetIds = new Set<number>();
  if (session.regenerateTargetMsg && session.regenerateTargetMsg.id > 0) {
    targetIds.add(session.regenerateTargetMsg.id);
  }
  if (session.regenerateOriginalMsgs) {
    for (const msg of session.regenerateOriginalMsgs) {
      if (msg.id > 0) targetIds.add(msg.id);
    }
  }
  if (targetIds.size === 0) return false;

  const normalizedRestoredRunId =
    typeof restoredRunId === 'string' && restoredRunId.trim() ? restoredRunId.trim() : null;
  const normalizedSessionRunId =
    typeof session.runId === 'string' && session.runId.trim() ? session.runId.trim() : null;

  if (normalizedRestoredRunId && normalizedSessionRunId) {
    return normalizedRestoredRunId === normalizedSessionRunId;
  }

  for (const rawId of restoredIds) {
    if (Number.isInteger(rawId) && rawId > 0 && targetIds.has(rawId)) {
      return true;
    }
  }
  return false;
}

export function parseRestoredMessagesFromEvent(
  raw: Record<string, unknown>,
  activeRoomKey?: string,
): ParsedRestoredMessagesEvent | null {
  const inner = unwrapWsPayload(raw);
  const evtRoomKey = readTrimmedString(raw.room_key ?? inner.room_key);
  if (activeRoomKey && evtRoomKey && evtRoomKey !== activeRoomKey) {
    return null;
  }
  const evtRunId = readTrimmedString(raw.run_id ?? inner.run_id) ?? null;

  const messageIds = new Set<number>();
  const rawIds = raw.message_ids ?? inner.message_ids;
  if (Array.isArray(rawIds)) {
    for (const item of rawIds) {
      const parsedId = parsePositiveInt(item);
      if (parsedId) messageIds.add(parsedId);
    }
  }

  const rawMsgs = raw.messages ?? inner.messages;
  const byId = new Map<number, TimelineMessage>();
  if (Array.isArray(rawMsgs)) {
    for (const item of rawMsgs) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const normalized = normalizeMessage(item as Record<string, unknown>);
      if (normalized.id <= 0 || normalized.recalled_at) continue;
      if (activeRoomKey && normalized.room_key && normalized.room_key !== activeRoomKey) {
        continue;
      }
      byId.set(normalized.id, {
        ...normalized,
        _streaming: false,
        _pending: false,
        _draft_id: undefined,
      });
      messageIds.add(normalized.id);
    }
  }

  if (Array.isArray(rawMsgs) && rawMsgs.length > 0 && byId.size === 0) {
    return null;
  }

  if (byId.size === 0 && messageIds.size === 0) {
    return null;
  }

  const messages = Array.from(byId.values()).toSorted((a, b) => {
    const seqDiff = (a.seq || 0) - (b.seq || 0);
    return seqDiff !== 0 ? seqDiff : a.id - b.id;
  });
  return { roomKey: evtRoomKey, runId: evtRunId, messageIds, messages };
}

export function restoreMessagesInTimeline(
  prev: TimelineMessage[],
  targets: ReadonlyArray<TimelineMessage>,
  opts?: { overwriteExisting?: boolean },
): TimelineMessage[] {
  if (targets.length === 0) return prev;
  const overwriteExisting = Boolean(opts?.overwriteExisting);
  const restoredById = new Map<number, TimelineMessage>();
  for (const t of targets) {
    if (t.id > 0 && !t.recalled_at) {
      restoredById.set(t.id, {
        ...t,
        _streaming: false,
        _pending: false,
        _draft_id: undefined,
      });
    }
  }
  if (restoredById.size === 0) return prev;

  let changed = false;
  const seenIds = new Set<number>();
  const persisted: TimelineMessage[] = [];
  const inflight: TimelineMessage[] = [];

  for (const m of prev) {
    if (m.id < 0) {
      inflight.push(m);
      continue;
    }
    seenIds.add(m.id);
    let nextMsg = m;
    const authoritative = restoredById.get(m.id);
    if (authoritative && overwriteExisting) {
      nextMsg = {
        ...m,
        ...authoritative,
        bookmarked: authoritative.bookmarked ?? m.bookmarked,
        audio_asset_id: authoritative.audio_asset_id ?? m.audio_asset_id ?? null,
        audio_duration_ms: authoritative.audio_duration_ms ?? m.audio_duration_ms ?? null,
        audio_used_default_voice:
          authoritative.audio_used_default_voice ?? m.audio_used_default_voice,
        metadata:
          m.metadata && authoritative.metadata
            ? { ...m.metadata, ...authoritative.metadata }
            : (authoritative.metadata ?? m.metadata ?? null),
        _streaming: false,
        _pending: false,
        _draft_id: undefined,
      };
      changed = true;
    } else {
      const replyTargetId = m.reply_to_message_id ?? m.reply_to?.id ?? null;
      const restoredQuoted = replyTargetId !== null ? restoredById.get(replyTargetId) : undefined;
      if (restoredQuoted && m.reply_to?.recalled) {
        const attachmentCount = restoredQuoted.attachments?.length ?? 0;
        nextMsg = {
          ...m,
          reply_to: {
            ...m.reply_to,
            id: restoredQuoted.id,
            seq: restoredQuoted.seq || m.reply_to.seq,
            sender_type: restoredQuoted.sender_type || m.reply_to.sender_type,
            sender_id: restoredQuoted.sender_id || m.reply_to.sender_id,
            excerpt: makeReplyExcerpt(restoredQuoted.content),
            has_attachments: attachmentCount > 0,
            attachment_count: attachmentCount,
            recalled: false,
            created_at: restoredQuoted.created_at || m.reply_to.created_at,
          },
        };
        changed = true;
      }
    }
    persisted.push(nextMsg);
  }

  for (const [id, msg] of restoredById.entries()) {
    if (!seenIds.has(id)) {
      persisted.push(msg);
      changed = true;
    }
  }

  if (!changed) return prev;

  persisted.sort((a, b) => {
    const seqDiff = (a.seq || 0) - (b.seq || 0);
    return seqDiff !== 0 ? seqDiff : a.id - b.id;
  });
  return inflight.length > 0 ? [...persisted, ...inflight] : persisted;
}

function unwrapWsPayload(raw: Record<string, unknown>): Record<string, unknown> {
  return raw.payload && typeof raw.payload === 'object' && !Array.isArray(raw.payload)
    ? (raw.payload as Record<string, unknown>)
    : raw;
}

function readOptionalFiniteNumber(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const n = Number(val);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

function readTrimmedString(val: unknown): string | undefined {
  if (typeof val !== 'string') return undefined;
  const trimmed = val.trim();
  return trimmed ? trimmed : undefined;
}

function extractTvSessionFromWs(raw: Record<string, unknown>): TvRoomSession | null {
  const inner = unwrapWsPayload(raw);
  const candidate =
    inner.session && typeof inner.session === 'object' && !Array.isArray(inner.session)
      ? (inner.session as Record<string, unknown>)
      : inner;
  const roomIdVal = readTrimmedString(candidate.room_id);
  const worldIdVal = readTrimmedString(candidate.world_id);
  if (!roomIdVal || !worldIdVal || typeof candidate.is_open !== 'boolean') {
    return null;
  }
  return candidate as unknown as TvRoomSession;
}

function parseTimestampMs(iso?: string | null): number | null {
  return parseStreamTimestampMs(iso);
}

const HISTORY_GAP_THRESHOLD_MS = 3600 * 1000;

function formatHistoryGapLabel(deltaMs: number): string | null {
  if (!Number.isFinite(deltaMs) || deltaMs < HISTORY_GAP_THRESHOLD_MS) {
    return null;
  }
  const totalHours = Math.floor(deltaMs / HISTORY_GAP_THRESHOLD_MS);
  if (totalHours < 24) {
    return `${totalHours} 小时`;
  }
  const days = Math.floor(totalHours / 24);
  return `${days} 天`;
}

function computeHistoryGapBetween(
  prevIso?: string | null,
  currIso?: string | null,
): string | null {
  const prevMs = parseTimestampMs(prevIso);
  const currMs = parseTimestampMs(currIso);
  if (prevMs === null || currMs === null) return null;
  return formatHistoryGapLabel(currMs - prevMs);
}

function extractEventRoomKey(raw: Record<string, unknown>): string | undefined {
  const inner = unwrapWsPayload(raw);
  const nestedMsg =
    raw.message && typeof raw.message === 'object' && !Array.isArray(raw.message)
      ? (raw.message as Record<string, unknown>)
      : inner.message && typeof inner.message === 'object' && !Array.isArray(inner.message)
        ? (inner.message as Record<string, unknown>)
        : null;
  return readTrimmedString(raw.room_key ?? inner.room_key ?? nestedMsg?.room_key);
}

function extractEventRunId(raw: Record<string, unknown>): string | undefined {
  const inner = unwrapWsPayload(raw);
  return readTrimmedString(raw.run_id ?? inner.run_id);
}

function extractEventDraftId(raw: Record<string, unknown>): string | undefined {
  const inner = unwrapWsPayload(raw);
  return readTrimmedString(raw.draft_id ?? inner.draft_id);
}

function normalizeAttachmentsFromRaw(raw: unknown): ChatAttachment[] {
  let list: unknown = raw;
  if (typeof raw === 'string' && raw.trim()) {
    try {
      list = JSON.parse(raw);
    } catch {
      return [];
    }
  }
  if (!Array.isArray(list)) return [];
  const out: ChatAttachment[] = [];
  for (const item of list) {
    const normalized = normalizeChatAttachment(item);
    if (normalized) {
      out.push(normalized);
    }
  }
  return out;
}

function normalizeChatImageMode(val: unknown): ChatImageMode {
  return val === 'selfie' ? 'selfie' : 'scene';
}

function makeReplyExcerpt(content: string, maxChars = 120): string {
  const compact = content.replace(/\s+/g, ' ').trim();
  if (!compact) return '';
  if (compact.length > maxChars) {
    return `${compact.slice(0, maxChars - 1).trimEnd()}…`;
  }
  return compact;
}

function applyRecalledMessageIds(
  prev: TimelineMessage[],
  recalledIds: Set<number>,
): TimelineMessage[] {
  if (recalledIds.size === 0) return prev;
  let changed = false;
  const next: TimelineMessage[] = [];
  for (const m of prev) {
    if (recalledIds.has(m.id)) {
      changed = true;
      continue;
    }
    const targetId = m.reply_to_message_id ?? m.reply_to?.id ?? null;
    if (targetId !== null && recalledIds.has(targetId)) {
      const alreadyDegraded =
        Boolean(m.reply_to?.recalled) &&
        m.reply_to?.excerpt === '' &&
        !m.reply_to?.has_attachments &&
        (m.reply_to?.attachment_count ?? 0) === 0;
      if (alreadyDegraded) {
        next.push(m);
      } else {
        changed = true;
        next.push({
          ...m,
          reply_to: m.reply_to
            ? {
                ...m.reply_to,
                recalled: true,
                excerpt: '',
                has_attachments: false,
                attachment_count: 0,
              }
            : {
                id: targetId,
                sender_type: '',
                sender_id: '',
                sender_name: '',
                excerpt: '',
                has_attachments: false,
                attachment_count: 0,
                recalled: true,
              },
        });
      }
    } else {
      next.push(m);
    }
  }
  return changed ? next : prev;
}

function extractAudioFailedMessage(raw: Record<string, unknown>): string {
  const inner = unwrapWsPayload(raw);
  const rawErr = raw.error ?? inner.error;
  if (typeof rawErr === 'string' && rawErr.trim()) {
    return rawErr.trim();
  }
  if (rawErr && typeof rawErr === 'object' && !Array.isArray(rawErr)) {
    const errObj = rawErr as Record<string, unknown>;
    const msg = readTrimmedString(errObj.message ?? raw.message ?? inner.message);
    if (msg) return msg;
  }
  return readTrimmedString(raw.message ?? inner.message) ?? '语音合成失败';
}

function extractImageFailedError(raw: Record<string, unknown>): {
  code?: string;
  message: string;
} {
  const inner = unwrapWsPayload(raw);
  const rawErr = raw.error ?? inner.error;
  if (typeof rawErr === 'string' && rawErr.trim()) {
    return {
      code: readTrimmedString(raw.code ?? inner.code),
      message: rawErr.trim(),
    };
  }
  if (rawErr && typeof rawErr === 'object' && !Array.isArray(rawErr)) {
    const errObj = rawErr as Record<string, unknown>;
    const code = readTrimmedString(errObj.code ?? raw.code ?? inner.code);
    const message =
      readTrimmedString(errObj.message ?? raw.message ?? inner.message) ??
      '图片生成失败，请稍后重试';
    return { code, message };
  }
  const fallbackMsg = readTrimmedString(raw.message ?? inner.message);
  return {
    code: readTrimmedString(raw.code ?? inner.code),
    message: fallbackMsg ?? '图片生成失败，请稍后重试',
  };
}

function parsePersistedMessageFromEvent(
  raw: Record<string, unknown>,
  defaults: {
    channel: 'in_person' | 'phone';
    roomKey: string;
    roomId: string | null;
    visibleCharIds: string[];
    fallbackSenderId?: string;
  },
): ParsedPersistedMessage | null {
  const inner = unwrapWsPayload(raw);
  const rawNestedMsg = raw.message ?? inner.message;
  const msgObj =
    rawNestedMsg && typeof rawNestedMsg === 'object' && !Array.isArray(rawNestedMsg)
      ? (rawNestedMsg as Record<string, unknown>)
      : null;

  const id =
    parsePositiveInt(
      msgObj?.id ?? raw.message_id ?? inner.message_id ?? raw.id ?? inner.id,
    ) ?? 0;

  const senderTypeRaw = msgObj?.sender_type ?? raw.sender_type ?? inner.sender_type;
  const senderType: TimelineMessage['sender_type'] =
    senderTypeRaw === 'user' ||
    senderTypeRaw === 'character' ||
    senderTypeRaw === 'system_event'
      ? senderTypeRaw
      : 'character';

  const senderId = String(
    msgObj?.sender_id ??
      raw.character_id ??
      inner.character_id ??
      defaults.fallbackSenderId ??
      '',
  ).trim();

  if (!senderId && id <= 0) return null;

  const explicitContent =
    typeof msgObj?.content === 'string'
      ? msgObj.content
      : typeof raw.content === 'string'
        ? raw.content
        : typeof inner.content === 'string'
          ? inner.content
          : undefined;

  const explicitThought =
    typeof msgObj?.thought_content === 'string'
      ? msgObj.thought_content
      : typeof raw.thought_content === 'string'
        ? raw.thought_content
        : typeof inner.thought_content === 'string'
          ? inner.thought_content
          : undefined;

  const seq = readOptionalFiniteNumber(msgObj?.seq ?? raw.seq ?? inner.seq) ?? 0;
  const traceId = readTrimmedString(msgObj?.trace_id ?? raw.trace_id ?? inner.trace_id) ?? null;
  const audioAssetId =
    readTrimmedString(msgObj?.audio_asset_id ?? raw.audio_asset_id ?? inner.audio_asset_id) ??
    null;
  const audioDurationMs = readOptionalFiniteNumber(
    msgObj?.audio_duration_ms ?? raw.audio_duration_ms ?? inner.audio_duration_ms,
  );
  const rawUsedDefaultVoice =
    msgObj?.audio_used_default_voice ??
    raw.audio_used_default_voice ??
    inner.audio_used_default_voice;
  const audioUsedDefaultVoice =
    rawUsedDefaultVoice === undefined || rawUsedDefaultVoice === null
      ? undefined
      : Boolean(rawUsedDefaultVoice);
  const metadata = parseOptionalMetadata(
    msgObj?.metadata ??
      msgObj?.metadata_json ??
      raw.metadata ??
      raw.metadata_json ??
      inner.metadata ??
      inner.metadata_json,
  );
  const rawAudioGenerating =
    msgObj?.audio_generating ?? raw.audio_generating ?? inner.audio_generating;
  const audioGenerating = audioAssetId
    ? false
    : rawAudioGenerating === undefined || rawAudioGenerating === null
      ? undefined
      : Boolean(rawAudioGenerating);
  const rawAudioTargetSec = readOptionalFiniteNumber(
    msgObj?.audio_target_sec ?? raw.audio_target_sec ?? inner.audio_target_sec,
  );
  const audioTargetSec =
    rawAudioTargetSec !== null && rawAudioTargetSec > 0
      ? rawAudioTargetSec
      : typeof metadata?.voice_target_sec === 'number' &&
          Number.isFinite(metadata.voice_target_sec) &&
          metadata.voice_target_sec > 0
        ? metadata.voice_target_sec
        : null;
  const createdAt =
    readTrimmedString(msgObj?.created_at ?? raw.created_at ?? inner.created_at) ??
    new Date().toISOString();

  const visibleRaw = msgObj?.visible_char_ids;
  const visibleCharIds = Array.isArray(visibleRaw)
    ? visibleRaw.map((x) => String(x)).filter(Boolean)
    : defaults.visibleCharIds;

  const channelRaw = msgObj?.channel ?? raw.channel ?? inner.channel;
  const channel: TimelineMessage['channel'] =
    channelRaw === 'in_person' || channelRaw === 'phone' || channelRaw === 'backstage'
      ? channelRaw
      : defaults.channel;

  const roomKeyVal =
    readTrimmedString(msgObj?.room_key ?? raw.room_key ?? inner.room_key) ?? defaults.roomKey;
  const roomIdVal =
    typeof msgObj?.room_id === 'string'
      ? msgObj.room_id
      : msgObj?.room_id === null
        ? null
        : defaults.roomId;

  const recalledAt = typeof msgObj?.recalled_at === 'string' ? msgObj.recalled_at : null;
  const replyTo = normalizeMessageReplyTo(msgObj?.reply_to ?? raw.reply_to ?? inner.reply_to);
  const replyToMessageId =
    parsePositiveInt(
      msgObj?.reply_to_message_id ?? raw.reply_to_message_id ?? inner.reply_to_message_id,
    ) ??
    replyTo?.id ??
    null;

  return {
    message: {
      id,
      seq,
      channel,
      room_key: roomKeyVal,
      room_id: roomIdVal,
      sender_type: senderType,
      sender_id: senderId || 'assistant',
      visible_char_ids: visibleCharIds,
      content: explicitContent ?? '',
      attachments: normalizeAttachmentsFromRaw(msgObj?.attachments ?? msgObj?.attachments_json),
      thought_content: explicitThought ?? null,
      audio_asset_id: audioAssetId,
      audio_duration_ms: audioDurationMs,
      audio_used_default_voice: audioUsedDefaultVoice,
      audio_generating: audioGenerating,
      audio_target_sec: audioTargetSec,
      metadata,
      is_proactive: Boolean(msgObj?.is_proactive ?? raw.is_proactive ?? inner.is_proactive),
      recalled_at: recalledAt,
      trace_id: traceId,
      reply_to_message_id: replyToMessageId,
      reply_to: replyTo,
      created_at: createdAt,
      _streaming: false,
      _pending: false,
    },
    hasExplicitContent: explicitContent !== undefined,
    hasExplicitThought: explicitThought !== undefined,
  };
}

// --- Room Scene, Outfit Bar & Wardrobe Gift Helpers ---

interface LightboxState {
  src: string;
  alt?: string;
  caption?: string;
}

interface GiftUndoBannerItem {
  id: string;
  character_id: string;
  character_name: string;
  item_name: string;
  worn_now: boolean;
  room_key?: string;
  undoing?: boolean;
}

interface ScheduleUpdatedChangedSlot {
  slot_id?: number;
  hour?: number;
  start_minute?: number;
  duration_minutes?: number;
  time_label?: string;
  room_id?: string;
  room_name?: string;
  activity?: string;
}

interface ScheduleUpdatedBannerState {
  id: number;
  character_id: string;
  character_name: string;
  date?: string;
  summary: string;
}

interface DirectedSceneBannerState {
  id: number;
  sceneId: string;
  initiatorName: string;
  targetName: string;
  transport: DirectedSceneTransport;
  roomId: string | null;
  roomName: string | null;
}

const SCHEDULE_BANNER_AUTO_DISMISS_MS = 15_000;
const SCHEDULE_BANNER_FADE_MS = 280;
const SCHEDULE_WORLD_REFRESH_THROTTLE_MS = 1_200;
const SCHEDULE_ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isValidScheduleDate(val: string | null | undefined): val is string {
  if (!val || !SCHEDULE_ISO_DATE_RE.test(val)) return false;
  const [y, m, d] = val.split('-').map((n) => Number.parseInt(n, 10));
  if (m < 1 || m > 12 || d < 1 || d > 31) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return (
    dt.getUTCFullYear() === y &&
    dt.getUTCMonth() === m - 1 &&
    dt.getUTCDate() === d
  );
}

const SILENT_SCHEDULE_SOURCES = new Set([
  'daily_gen',
  'daily_regen',
  'background_tick',
  'background_sync',
  'minute_sync',
  'schedule_tick',
  'tick',
  'batch',
  'batch_refresh',
  'fallback',
  'auto_sync',
  'silent',
]);

const IGNORED_SCHEDULE_ACTIONS = new Set([
  'outfit_updated',
  'outfit_restored',
  'weather_updated',
]);

const NOTIFIABLE_SCHEDULE_SOURCES = new Set([
  'user_interaction',
  'manual_override',
  'manual',
  'schedule_invite',
  'split_hour',
  'merge_hour',
  'chat_revision',
  'peer_interaction',
]);

function formatScheduleSlotTimeLabel(slot: ScheduleUpdatedChangedSlot): string | undefined {
  const explicitLabel = readTrimmedString(slot.time_label);
  if (explicitLabel) return explicitLabel;

  const hourNum = readOptionalFiniteNumber(slot.hour);
  if (hourNum === null || !Number.isInteger(hourNum) || hourNum < 0 || hourNum > 23) {
    return undefined;
  }
  const hh = String(hourNum).padStart(2, '0');
  const rawStart = readOptionalFiniteNumber(slot.start_minute);
  const startMin =
    rawStart !== null && Number.isInteger(rawStart) && rawStart >= 0 && rawStart <= 59
      ? rawStart
      : 0;
  const maxRemaining = 60 - startMin;
  const rawDur = readOptionalFiniteNumber(slot.duration_minutes);
  const durMin =
    rawDur !== null && Number.isInteger(rawDur) && rawDur > 0 && rawDur <= maxRemaining
      ? rawDur
      : maxRemaining;

  if (startMin === 0 && durMin === 60) {
    return `${hh}:00`;
  }
  const endTotal = startMin + durMin;
  const endHour = hourNum + Math.floor(endTotal / 60);
  const endMin = endTotal % 60;
  return `${hh}:${String(startMin).padStart(2, '0')}–${String(endHour).padStart(2, '0')}:${String(endMin).padStart(2, '0')}`;
}

function parseScheduleChangedSlots(rawList: unknown): ScheduleUpdatedChangedSlot[] {
  if (!Array.isArray(rawList)) return [];
  const slots: ScheduleUpdatedChangedSlot[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const rec = item as Record<string, unknown>;
    const hourNum = readOptionalFiniteNumber(rec.hour);
    const startMin = readOptionalFiniteNumber(rec.start_minute);
    const durMin = readOptionalFiniteNumber(rec.duration_minutes);
    const slotId = parsePositiveInt(rec.slot_id ?? rec.id) ?? undefined;
    slots.push({
      slot_id: slotId,
      hour: hourNum !== null && Number.isInteger(hourNum) ? hourNum : undefined,
      start_minute: startMin !== null && Number.isInteger(startMin) ? startMin : undefined,
      duration_minutes: durMin !== null && Number.isInteger(durMin) ? durMin : undefined,
      time_label: readTrimmedString(rec.time_label),
      room_id: readTrimmedString(rec.room_id),
      room_name: readTrimmedString(rec.room_name),
      activity: readTrimmedString(rec.activity),
    });
  }
  return slots;
}

function extractScheduleUpdatedBannerPayload(
  raw: Record<string, unknown>,
  charMap: Map<string, Character>,
  places: TownPlace[],
): Omit<ScheduleUpdatedBannerState, 'id'> | null {
  const inner = unwrapWsPayload(raw);

  const characterId = readTrimmedString(raw.character_id ?? inner.character_id);
  if (!characterId) return null;

  const action = readTrimmedString(raw.action ?? inner.action)?.toLowerCase();
  if (action && IGNORED_SCHEDULE_ACTIONS.has(action)) {
    return null;
  }

  const source = readTrimmedString(raw.source ?? inner.source)?.toLowerCase();
  const triggerType = readTrimmedString(raw.trigger_type ?? inner.trigger_type)?.toLowerCase();
  const reason = readTrimmedString(raw.reason ?? inner.reason)?.toLowerCase();
  const effectiveSource = source ?? triggerType ?? reason;

  if (effectiveSource && SILENT_SCHEDULE_SOURCES.has(effectiveSource)) {
    return null;
  }

  const explicitSummary = readTrimmedString(raw.summary ?? inner.summary);
  const rawSlots = raw.changed_slots ?? inner.changed_slots ?? raw.applied ?? inner.applied;
  const changedSlots = parseScheduleChangedSlots(rawSlots);

  const topHour = readOptionalFiniteNumber(raw.hour ?? inner.hour);
  const validTopHour =
    topHour !== null && Number.isInteger(topHour) && topHour >= 0 && topHour <= 23
      ? topHour
      : null;

  const hasExplicitDetails = Boolean(explicitSummary) || changedSlots.length > 0;
  const isNotifiableAction =
    action === 'schedule_invite' ||
    action === 'split_hour' ||
    action === 'merge_hour';
  const isNotifiableSource =
    (effectiveSource !== undefined && NOTIFIABLE_SCHEDULE_SOURCES.has(effectiveSource)) ||
    isNotifiableAction;

  if (effectiveSource !== undefined) {
    // Fail-closed for any known source/trigger_type/reason outside the explicit allowlist
    // so periodic sync frames carrying summary/changed_slots never spam chat banners.
    if (!isNotifiableSource) {
      return null;
    }
  } else if (!hasExplicitDetails && !isNotifiableAction) {
    return null;
  }

  // Outfit-only update emitted on schedule.updated without any slot changes is handled by outfit.updated
  const hasDailyOutfitOnly =
    !hasExplicitDetails &&
    validTopHour === null &&
    Boolean(readTrimmedString(raw.daily_outfit ?? inner.daily_outfit));
  if (hasDailyOutfitOnly) {
    return null;
  }

  const characterName =
    readTrimmedString(raw.character_name ?? inner.character_name) ??
    charMap.get(characterId)?.name ??
    '她';

  let summary = explicitSummary;
  if (!summary && changedSlots.length > 0) {
    const first = changedSlots[0];
    const timeLabel = formatScheduleSlotTimeLabel(first);
    const roomLabel =
      first.room_name ??
      (first.room_id ? findRoomMeta(places, first.room_id)?.room.name : undefined);
    const activityLabel = first.activity;

    const parts: string[] = [];
    if (timeLabel) parts.push(timeLabel);
    if (roomLabel) parts.push(roomLabel);
    if (activityLabel && activityLabel !== roomLabel) parts.push(activityLabel);

    if (parts.length > 0) {
      summary =
        changedSlots.length > 1
          ? `${parts.join(' · ')} 等 ${changedSlots.length} 项`
          : parts.join(' · ');
    }
  }
  if (!summary && validTopHour !== null) {
    summary = `${String(validTopHour).padStart(2, '0')}:00 时段已调整`;
  }
  if (!summary) {
    summary = '今日安排已调整';
  }

  const rawDateStr = readTrimmedString(raw.date ?? inner.date ?? raw.local_date ?? inner.local_date);
  const dateStr = isValidScheduleDate(rawDateStr) ? rawDateStr : undefined;

  return {
    character_id: characterId,
    character_name: characterName,
    date: dateStr,
    summary,
  };
}

const TOD_STORAGE_KEY = 'rp_town_tod_choice';

const TOD_LABELS: Record<TimeOfDay, string> = {
  morning: '清晨',
  afternoon: '午后',
  dusk: '黄昏',
  night: '深夜',
};

function readEffectiveTodChoice(): TimeOfDay | null {
  try {
    const v = localStorage.getItem(TOD_STORAGE_KEY);
    if (v === 'morning' || v === 'afternoon' || v === 'dusk' || v === 'night') {
      return v;
    }
  } catch {
    // ignore storage access errors
  }
  return null;
}

function getLocalRoomClockInfo(tz: string): { timeText: string; autoTod: TimeOfDay } {
  const now = new Date();
  let hour = now.getHours();
  let timeText = '';
  try {
    const parts = new Intl.DateTimeFormat('zh-CN', {
      timeZone: tz,
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }).formatToParts(now);
    const hStr = parts.find((p) => p.type === 'hour')?.value ?? '12';
    const mStr = parts.find((p) => p.type === 'minute')?.value ?? '00';
    hour = Number.parseInt(hStr, 10) % 24;
    timeText = `${String(hour).padStart(2, '0')}:${mStr}`;
  } catch {
    timeText = now.toLocaleTimeString('zh-CN', {
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    });
  }

  let autoTod: TimeOfDay = 'afternoon';
  if (hour >= 5 && hour < 11) autoTod = 'morning';
  else if (hour >= 11 && hour < 17) autoTod = 'afternoon';
  else if (hour >= 17 && hour < 20) autoTod = 'dusk';
  else autoTod = 'night';

  return { timeText, autoTod };
}

function getSleepBadgeMeta(sleepState?: string): {
  label: string;
  dotCls: string;
  badgeCls: string;
  isAsleep: boolean;
} {
  if (sleepState === 'asleep') {
    return {
      label: '休息中',
      dotCls: 'bg-[#3F5872]',
      badgeCls: 'bg-[#EEF2F7] text-[#3F5872] border-[#D3DFEC]',
      isAsleep: true,
    };
  }
  if (sleepState === 'drowsy') {
    return {
      label: '微困',
      dotCls: 'bg-[#C78D30]',
      badgeCls: 'bg-[#FDF4E2] text-[#9A6520] border-[#EFE0B9]',
      isAsleep: false,
    };
  }
  return {
    label: '清醒',
    dotCls: 'bg-[#5E836D]',
    badgeCls: 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]',
    isAsleep: false,
  };
}

function formatOutfitShortLabel(
  outfit: CurrentOutfit | null | undefined,
  fallbackText?: string | null,
): string {
  const name = outfit?.name?.trim();
  if (name) return name;
  const desc = outfit?.description?.trim();
  if (desc) return desc.length > 18 ? `${desc.slice(0, 18)}…` : desc;
  const fb = fallbackText?.trim();
  if (fb) return fb.length > 18 ? `${fb.slice(0, 18)}…` : fb;
  return '今日穿搭';
}

function unwrapWsDataRecord(raw: Record<string, unknown>): Record<string, unknown> {
  const inner = unwrapWsPayload(raw);
  if (raw.data && typeof raw.data === 'object' && !Array.isArray(raw.data)) {
    return raw.data as Record<string, unknown>;
  }
  if (inner.data && typeof inner.data === 'object' && !Array.isArray(inner.data)) {
    return inner.data as Record<string, unknown>;
  }
  return inner;
}

function extractWardrobeEventMeta(raw: Record<string, unknown>): {
  action?: string;
  characterId?: string;
  roomKey?: string;
  pendingId?: string;
  itemId?: string;
  weather?: string;
  currentOutfit: CurrentOutfit | null;
} {
  const inner = unwrapWsPayload(raw);
  const data = unwrapWsDataRecord(raw);
  const rawOutfit =
    raw.current_outfit ??
    inner.current_outfit ??
    data.current_outfit ??
    raw.outfit ??
    inner.outfit ??
    data.outfit;
  const normalized = normalizeCurrentOutfit(rawOutfit);
  const hydrated = normalized
    ? { ...normalized, image_url: resolveWardrobeImageUrl(normalized) }
    : null;

  return {
    action: readTrimmedString(raw.action ?? inner.action ?? data.action),
    characterId: readTrimmedString(raw.character_id ?? inner.character_id ?? data.character_id),
    roomKey: readTrimmedString(raw.room_key ?? inner.room_key ?? data.room_key),
    pendingId: readTrimmedString(
      raw.pending_id ?? inner.pending_id ?? data.pending_id ?? data.pending_gift_id,
    ),
    itemId: readTrimmedString(
      raw.deleted_item_id ??
        inner.deleted_item_id ??
        data.deleted_item_id ??
        raw.undo_item_id ??
        inner.undo_item_id ??
        data.undo_item_id ??
        raw.item_id ??
        inner.item_id ??
        data.item_id,
    ),
    weather: readTrimmedString(raw.weather ?? inner.weather ?? data.weather),
    currentOutfit: hydrated,
  };
}

function extractWardrobeGiftAddedPayload(
  raw: Record<string, unknown>,
  charMap: Map<string, Character>,
): GiftUndoBannerItem | null {
  const inner = unwrapWsPayload(raw);
  const data = unwrapWsDataRecord(raw);
  const action = readTrimmedString(raw.action ?? inner.action ?? data.action);
  if (action !== 'gift_added') return null;

  const itemObj =
    data.item && typeof data.item === 'object' && !Array.isArray(data.item)
      ? (data.item as Record<string, unknown>)
      : inner.item && typeof inner.item === 'object' && !Array.isArray(inner.item)
        ? (inner.item as Record<string, unknown>)
        : null;

  const undoItemId = readTrimmedString(
    raw.undo_item_id ??
      inner.undo_item_id ??
      data.undo_item_id ??
      raw.item_id ??
      inner.item_id ??
      data.item_id ??
      itemObj?.id,
  );
  if (!undoItemId) return null;

  const characterId =
    readTrimmedString(
      raw.character_id ?? inner.character_id ?? data.character_id ?? itemObj?.character_id,
    ) ?? '';
  const characterName =
    readTrimmedString(raw.character_name ?? inner.character_name ?? data.character_name) ??
    (characterId ? charMap.get(characterId)?.name : undefined) ??
    '她';
  const itemName =
    readTrimmedString(
      raw.item_name ??
        inner.item_name ??
        data.item_name ??
        itemObj?.name ??
        raw.name ??
        data.name,
    ) ?? '新服饰';
  const wornNow = Boolean(
    raw.worn_now ??
      inner.worn_now ??
      data.worn_now ??
      raw.wear_immediately ??
      inner.wear_immediately ??
      data.wear_immediately,
  );
  const evtRoomKey = readTrimmedString(raw.room_key ?? inner.room_key ?? data.room_key);

  return {
    id: undoItemId,
    character_id: characterId,
    character_name: characterName,
    item_name: itemName,
    worn_now: wornNow,
    room_key: evtRoomKey,
    undoing: false,
  };
}

function extractPendingGiftFromWs(raw: Record<string, unknown>): WardrobePendingGift | null {
  const inner = unwrapWsPayload(raw);
  const data = unwrapWsDataRecord(raw);
  const candidateObj =
    raw.pending_gift && typeof raw.pending_gift === 'object' && !Array.isArray(raw.pending_gift)
      ? (raw.pending_gift as Record<string, unknown>)
      : inner.pending_gift &&
          typeof inner.pending_gift === 'object' &&
          !Array.isArray(inner.pending_gift)
        ? (inner.pending_gift as Record<string, unknown>)
        : data.pending_gift &&
            typeof data.pending_gift === 'object' &&
            !Array.isArray(data.pending_gift)
          ? (data.pending_gift as Record<string, unknown>)
          : data;

  const id = readTrimmedString(candidateObj.id ?? candidateObj.pending_id ?? raw.pending_id);
  if (!id) return null;

  let itemObj: Record<string, unknown> = {};
  if (
    candidateObj.item &&
    typeof candidateObj.item === 'object' &&
    !Array.isArray(candidateObj.item)
  ) {
    itemObj = candidateObj.item as Record<string, unknown>;
  } else if (typeof candidateObj.item_json === 'string' && candidateObj.item_json.trim()) {
    try {
      const parsed: unknown = JSON.parse(candidateObj.item_json);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        itemObj = parsed as Record<string, unknown>;
      }
    } catch {
      // ignore malformed item_json fallback
    }
  }

  const candidatesRaw = Array.isArray(candidateObj.candidate_characters)
    ? candidateObj.candidate_characters
    : [];
  const candidateCharacters = candidatesRaw
    .map((entry) => {
      if (!entry || typeof entry !== 'object') return null;
      const rec = entry as Record<string, unknown>;
      const cid = readTrimmedString(rec.id);
      if (!cid) return null;
      return { id: cid, name: readTrimmedString(rec.name) ?? cid };
    })
    .filter((c): c is { id: string; name: string } => c !== null);

  const imageAssetId = readTrimmedString(candidateObj.image_asset_id) ?? null;
  const imageEtag = readTrimmedString(candidateObj.image_etag ?? candidateObj.etag) ?? null;
  const rawImageUrl = readTrimmedString(candidateObj.image_url ?? candidateObj.url) ?? null;
  const resolvedImageUrl = resolveWardrobeImageUrl({
    image_url: rawImageUrl,
    image_asset_id: imageAssetId,
    image_etag: imageEtag,
  });

  const roomKeyVal =
    readTrimmedString(candidateObj.room_key ?? raw.room_key ?? inner.room_key) ?? '';
  const status = readTrimmedString(candidateObj.status) ?? 'pending';

  return {
    id,
    room_key: roomKeyVal,
    trigger_message_id: Number(candidateObj.trigger_message_id ?? 0) || 0,
    image_asset_id: imageAssetId,
    image_etag: imageEtag,
    image_url: resolvedImageUrl,
    item: {
      ...itemObj,
      name: readTrimmedString(itemObj.name) ?? '新服饰',
      category: readTrimmedString(itemObj.category) ?? 'outdoor',
      description: typeof itemObj.description === 'string' ? itemObj.description : '',
      visual_tags: typeof itemObj.visual_tags === 'string' ? itemObj.visual_tags : '',
      seasons: Array.isArray(itemObj.seasons)
        ? itemObj.seasons.filter((s): s is string => typeof s === 'string')
        : [],
      weather_tags: Array.isArray(itemObj.weather_tags)
        ? itemObj.weather_tags.filter((s): s is string => typeof s === 'string')
        : [],
    },
    candidate_characters: candidateCharacters,
    wear_immediately: Boolean(candidateObj.wear_immediately),
    status,
    created_at: readTrimmedString(candidateObj.created_at) ?? new Date().toISOString(),
    updated_at: readTrimmedString(candidateObj.updated_at),
  };
}

export function ChatRoomPage({ mode }: ChatRoomPageProps) {
  const { roomId, target } = useParams<{ roomId?: string; target?: string }>();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const places = useAppStore((s) => s.places);
  const characters = useAppStore((s) => s.characters);
  const userRoomId = useAppStore((s) => s.userRoomId);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const authStatus = useAppStore((s) => s.authStatus);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const worldStateEpoch = useAppStore((s) => s.worldStateEpoch);
  const activeWorldId = activeWorld?.id ?? null;
  const worldName = activeWorld?.name || '潮汐小镇';
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  const movedNotice = useAppStore((s) => s.movedNotice);
  const transitsByChar = useAppStore((s) => s.transitsByChar);
  const endedWalkTombstones = useAppStore((s) => s.endedWalkTombstones);
  const moveUserToRoom = useAppStore((s) => s.moveUserToRoom);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const setMovedNotice = useAppStore((s) => s.setMovedNotice);
  const clearCharacterTransit = useAppStore((s) => s.clearCharacterTransit);
  const markPhoneChannelRead = useAppStore((s) => s.markPhoneChannelRead);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const [walkClockTick, setWalkClockTick] = useState(0);
  const [pendingJointMove, setPendingJointMove] = useState<PendingJointMoveState | null>(null);

  const enabledChars = useMemo(() => characters.filter((c) => c.enabled), [characters]);
  const charMap = useMemo(
    () => new Map(characters.map((c) => [c.id, c])),
    [characters],
  );

  const isGroup = mode === 'phone' && target === 'group';
  const dmChar = mode === 'phone' && !isGroup && target ? charMap.get(target) : undefined;
  const isArchivedDm = isArchivedPhoneDm(mode, dmChar, isGroup);
  const roomMeta = mode === 'in_person' ? findRoomMeta(places, roomId) : null;

  const roomKey =
    mode === 'in_person'
      ? `room:${roomId ?? ''}`
      : isGroup
        ? 'phone:group'
        : `phone:dm:${target ?? ''}`;

  const mergedTransits = useMemo(() => {
    const map = new Map<string, CharacterTransit>();
    const enabledIds = new Set(enabledChars.map((c) => c.id));
    for (const [charId, transit] of Object.entries(transitsByChar)) {
      if (!transit) continue;
      if (charMap.has(charId) && !enabledIds.has(charId)) continue;
      if (isWalkIdTombstoned(endedWalkTombstones, transit.walk_id)) continue;
      map.set(charId, transit);
    }
    return map;
  }, [enabledChars, charMap, transitsByChar, endedWalkTombstones]);

  const rawIncomingTransits = useMemo(() => {
    if (mode !== 'in_person' || !roomId || mergedTransits.size === 0) return EMPTY_TRANSITS;
    const list: CharacterTransit[] = [];
    for (const transit of mergedTransits.values()) {
      if (transit.to_room_id !== roomId) continue;
      const known = charMap.get(transit.character_id);
      if (known && !known.enabled) continue;
      list.push(transit);
    }
    return list.length > 0 ? list : EMPTY_TRANSITS;
  }, [mode, roomId, mergedTransits, charMap]);

  const rawPhoneTransits = useMemo(() => {
    if (mode !== 'phone' || mergedTransits.size === 0) return EMPTY_TRANSITS;
    if (!isGroup) {
      const dmId = dmChar?.id ?? target ?? '';
      const transit = dmId ? mergedTransits.get(dmId) : undefined;
      return transit ? [transit] : EMPTY_TRANSITS;
    }
    const list: CharacterTransit[] = [];
    for (const transit of mergedTransits.values()) {
      const known = charMap.get(transit.character_id);
      if (known && !known.enabled) continue;
      list.push(transit);
    }
    if (list.length === 0) return EMPTY_TRANSITS;
    list.sort((a, b) => {
      const aToUser = Boolean(userRoomId && a.to_room_id === userRoomId);
      const bToUser = Boolean(userRoomId && b.to_room_id === userRoomId);
      if (aToUser !== bToUser) return aToUser ? -1 : 1;
      const aMs = Date.parse(a.arrive_at);
      const bMs = Date.parse(b.arrive_at);
      if (Number.isFinite(aMs) && Number.isFinite(bMs) && aMs !== bMs) {
        return aMs - bMs;
      }
      return a.character_id.localeCompare(b.character_id);
    });
    return list;
  }, [mode, isGroup, dmChar?.id, target, mergedTransits, charMap, userRoomId]);

  const followBannerActive = Boolean(
    mode === 'in_person' &&
      movedNotice &&
      movedNotice.to_room_id !== roomId &&
      (!movedNotice.from_room_id || movedNotice.from_room_id === roomId) &&
      !(
        pendingJointMove &&
        pendingJointMove.fromRoomId === roomId &&
        pendingJointMove.toRoomId === movedNotice.to_room_id
      ),
  );
  const followNoticeTransit =
    followBannerActive && movedNotice
      ? transitsByChar[movedNotice.character_id] ?? null
      : null;
  const followNoticeArriveAt = followNoticeTransit?.arrive_at ?? movedNotice?.arrive_at;

  const hasOriginDressingWalk = useMemo(() => {
    if (mode !== 'in_person' || !roomId || mergedTransits.size === 0) return false;
    for (const transit of mergedTransits.values()) {
      if (transit.from_room_id === roomId && transit.phase === 'dressing') {
        return true;
      }
    }
    return false;
  }, [mode, roomId, mergedTransits]);

  const hasCandidateWalk =
    rawIncomingTransits.length > 0 ||
    rawPhoneTransits.length > 0 ||
    hasOriginDressingWalk ||
    Boolean(followBannerActive && movedNotice?.is_walking);
  const walkNowMs = useMemo(() => {
    void walkClockTick;
    void rawIncomingTransits;
    void rawPhoneTransits;
    void followNoticeArriveAt;
    return hasCandidateWalk ? Date.now() : 0;
  }, [hasCandidateWalk, walkClockTick, rawIncomingTransits, rawPhoneTransits, followNoticeArriveAt]);

  const incomingTransits = useMemo(() => {
    if (rawIncomingTransits.length === 0) return EMPTY_TRANSITS;
    const active = rawIncomingTransits.filter(
      (transit) => !isCharacterTransitExpired(transit, undefined, walkNowMs),
    );
    return active.length > 0 ? active : EMPTY_TRANSITS;
  }, [rawIncomingTransits, walkNowMs]);

  const incomingTransitByCharId = useMemo(
    () => new Map(incomingTransits.map((t) => [t.character_id, t])),
    [incomingTransits],
  );

  const activePhoneTransits = useMemo(() => {
    if (rawPhoneTransits.length === 0) return EMPTY_TRANSITS;
    const active = rawPhoneTransits.filter(
      (transit) => !isCharacterTransitExpired(transit, undefined, walkNowMs),
    );
    return active.length > 0 ? active : EMPTY_TRANSITS;
  }, [rawPhoneTransits, walkNowMs]);

  const activePhoneTransitByCharId = useMemo(
    () => new Map(activePhoneTransits.map((t) => [t.character_id, t])),
    [activePhoneTransits],
  );

  const dmActiveTransit =
    mode === 'phone' && !isGroup ? (activePhoneTransits[0] ?? null) : null;

  const followNoticeIsWalking = Boolean(
    followBannerActive &&
      movedNotice?.is_walking &&
      (!followNoticeArriveAt ||
        !isCharacterTransitExpired({ arrive_at: followNoticeArriveAt }, undefined, walkNowMs)),
  );

  const needsWalkClock =
    incomingTransits.length > 0 ||
    followNoticeIsWalking ||
    activePhoneTransits.length > 0;
  const walkClockIntervalMs =
    incomingTransits.length > 0 || followNoticeIsWalking ? 500 : 1000;

  useEffect(() => {
    if (!needsWalkClock || typeof window === 'undefined') return;
    const id = window.setInterval(
      () => setWalkClockTick((n) => (n + 1) & 0x3fffffff),
      walkClockIntervalMs,
    );
    return () => window.clearInterval(id);
  }, [needsWalkClock, walkClockIntervalMs]);

  const nextDressingEndMs = useMemo(() => {
    const candidates: Array<CharacterTransit | CharacterMovedNotice | null | undefined> = [
      ...incomingTransits,
      ...activePhoneTransits,
      followNoticeIsWalking ? (followNoticeTransit ?? movedNotice) : null,
    ];
    if (mode === 'in_person' && roomId) {
      for (const transit of mergedTransits.values()) {
        if (transit.from_room_id === roomId) {
          candidates.push(transit);
        }
      }
    }
    return getNextDressingEndMs(candidates, walkNowMs > 0 ? walkNowMs : Date.now());
  }, [
    incomingTransits,
    activePhoneTransits,
    followNoticeIsWalking,
    followNoticeTransit,
    movedNotice,
    mode,
    roomId,
    mergedTransits,
    walkNowMs,
  ]);

  useEffect(() => {
    if (nextDressingEndMs === null || typeof window === 'undefined') return;
    const delayMs = Math.max(20, nextDressingEndMs - Date.now() + 25);
    const timerId = window.setTimeout(() => {
      setWalkClockTick((n) => (n + 1) & 0x3fffffff);
    }, delayMs);
    return () => window.clearTimeout(timerId);
  }, [nextDressingEndMs]);

  const expiredChatTransits = useMemo(() => {
    if (walkNowMs === 0) return EMPTY_TRANSITS;
    const expired: CharacterTransit[] = [];
    for (const [charId, transit] of Object.entries(transitsByChar)) {
      const relevant =
        (mode === 'in_person' && Boolean(roomId && transit.to_room_id === roomId)) ||
        movedNotice?.character_id === charId ||
        (mode === 'phone' && (isGroup || charId === (dmChar?.id ?? target)));
      if (relevant && isCharacterTransitExpired(transit, undefined, walkNowMs)) {
        expired.push(transit);
      }
    }
    return expired.length > 0 ? expired : EMPTY_TRANSITS;
  }, [transitsByChar, mode, roomId, isGroup, dmChar?.id, target, movedNotice, walkNowMs]);

  useEffect(() => {
    if (expiredChatTransits.length === 0) return;
    for (const transit of expiredChatTransits) {
      clearCharacterTransit(transit.character_id, { walkId: transit.walk_id });
    }
  }, [expiredChatTransits, clearCharacterTransit]);

  const stationaryPresentChars = useMemo(() => {
    if (mode === 'in_person') {
      return enabledChars.filter((c) => {
        const transit = mergedTransits.get(c.id);
        if (transit && !isCharacterTransitExpired(transit, undefined, walkNowMs)) {
          if (isTransitDressing(transit, walkNowMs > 0 ? walkNowMs : Date.now())) {
            return transit.from_room_id === roomId;
          }
          return false;
        }
        return c.room_id === roomId;
      });
    }
    if (isGroup) return enabledChars;
    return dmChar ? [dmChar] : [];
  }, [mode, enabledChars, mergedTransits, walkNowMs, roomId, isGroup, dmChar]);

  const incomingChars = useMemo(() => {
    if (mode !== 'in_person' || incomingTransitByCharId.size === 0) return EMPTY_CHARS;
    const stationaryIds = new Set(stationaryPresentChars.map((c) => c.id));
    const list = enabledChars.filter(
      (c) => incomingTransitByCharId.has(c.id) && !stationaryIds.has(c.id),
    );
    return list.length > 0 ? list : EMPTY_CHARS;
  }, [mode, incomingTransitByCharId, stationaryPresentChars, enabledChars]);

  const presentChars = useMemo(() => {
    if (mode === 'in_person' && incomingChars.length > 0) {
      return [...stationaryPresentChars, ...incomingChars];
    }
    return stationaryPresentChars;
  }, [mode, stationaryPresentChars, incomingChars]);

  const visibleCharIds = useMemo(() => {
    if (mode === 'in_person') {
      if (incomingTransits.length === 0) {
        return presentChars.map((c) => c.id);
      }
      const ids = new Set(presentChars.map((c) => c.id));
      for (const t of incomingTransits) {
        ids.add(t.character_id);
      }
      return Array.from(ids);
    }
    if (isGroup) return enabledChars.map((c) => c.id);
    return target ? [target] : [];
  }, [mode, presentChars, incomingTransits, isGroup, enabledChars, target]);

  const isCharSameRoomAsUserNow = useCallback(
    (c: Character): boolean => {
      const effectiveNow = walkNowMs > 0 ? walkNowMs : Date.now();
      const transit = mergedTransits.get(c.id);
      const activeTransit =
        transit && !isCharacterTransitExpired(transit, undefined, effectiveNow) ? transit : null;
      return isSameRoomAsUser(c, userRoomId, activeTransit, effectiveNow);
    },
    [mergedTransits, walkNowMs, userRoomId],
  );

  // Same-room phone guard (M1-10c): respects dressing physical location in from_room_id
  // Archived phone DMs bypass same-room guard so users see the read-only archive state instead.
  const blockedSameRoom = useMemo(() => {
    if (mode !== 'phone' || isArchivedDm) return false;
    if (isGroup) {
      return enabledChars.length > 0 && enabledChars.every((c) => isCharSameRoomAsUserNow(c));
    }
    return Boolean(dmChar && isCharSameRoomAsUserNow(dmChar));
  }, [mode, isArchivedDm, isGroup, enabledChars, dmChar, isCharSameRoomAsUserNow]);

  const isInputBlocked = blockedSameRoom || isArchivedDm;

  const guardTargetRoomId = isGroup
    ? userRoomId
    : (() => {
        const dmTransit = dmChar ? mergedTransits.get(dmChar.id) : undefined;
        if (
          dmTransit &&
          !isCharacterTransitExpired(dmTransit, undefined, walkNowMs) &&
          isTransitDressing(dmTransit, walkNowMs > 0 ? walkNowMs : Date.now())
        ) {
          return dmTransit.from_room_id || dmChar?.room_id || userRoomId;
        }
        return dmChar?.room_id ?? userRoomId;
      })();

  const searchInputId = useId();
  const moreMenuTriggerId = useId();
  const moreMenuId = useId();

  const [messages, setMessages] = useState<TimelineMessage[]>([]);
  const [loadingTimeline, setLoadingTimeline] = useState(true);
  const [hasMoreHistory, setHasMoreHistory] = useState(false);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [showScrollBottomBtn, setShowScrollBottomBtn] = useState(false);
  const [scrolledUpAnchorMaxId, setScrolledUpAnchorMaxId] = useState<number | null>(null);
  const [autoPlayVoice, setAutoPlayVoice] = useState<boolean>(readStoredAutoPlayVoice);
  const [showRoomBg, setShowRoomBg] = useState<boolean>(readStoredShowRoomBg);
  const [audioPlaySignalByMsgId, setAudioPlaySignalByMsgId] = useState<Record<number, number>>({});
  const [bookmarkedIds, setBookmarkedIds] = useState<Record<number, boolean>>({});
  const [bookmarkBusyByMsgId, setBookmarkBusyByMsgId] = useState<Record<number, boolean>>({});
  const [searchOpen, setSearchOpen] = useState(false);
  const [headerMoreOpen, setHeaderMoreOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [submittedSearchQuery, setSubmittedSearchQuery] = useState('');
  const [searchingRoom, setSearchingRoom] = useState(false);
  const [searchResults, setSearchResults] = useState<ChatSearchResultItem[]>([]);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchSubmitted, setSearchSubmitted] = useState(false);
  const [pendingAttachmentsState, setPendingAttachmentsState] = useState<{
    roomKey: string;
    items: ChatAttachment[];
  }>(() => ({ roomKey, items: [] }));
  const [uploadingState, setUploadingState] = useState<{
    roomKey: string;
    count: number;
  }>(() => ({ roomKey, count: 0 }));
  const [recoverableDraftState, setRecoverableDraftState] = useState<{
    roomKey: string;
    draft: PendingSendDraft | null;
  }>(() => ({ roomKey, draft: null }));
  const pendingAttachments =
    pendingAttachmentsState.roomKey === roomKey ? pendingAttachmentsState.items : [];
  const uploadingCount = uploadingState.roomKey === roomKey ? uploadingState.count : 0;
  const recoverableDraft =
    recoverableDraftState.roomKey === roomKey ? recoverableDraftState.draft : null;
  const [uploadError, setUploadError] = useState<{ code: string; message: string } | null>(null);
  const [streamError, setStreamError] = useState<{
    code: string;
    message: string;
    cid?: string | null;
  } | null>(null);
  const [sending, setSending] = useState(false);
  const [submittingSend, setSubmittingSend] = useState(false);
  const [airStatus, setAirStatus] = useState<AirTypingState | null>(null);
  const visibleAirStatus = useMemo(
    () => resolveVisibleAirTypingStatus(airStatus, messages, charMap, mode),
    [airStatus, messages, charMap, mode],
  );
  const [recentlyWokenCharIds, setRecentlyWokenCharIds] = useState<Record<string, boolean>>({});
  const [asleepNotices, setAsleepNotices] = useState<AsleepNoticeItem[]>([]);
  const [wakingInPerson, setWakingInPerson] = useState(false);
  const [wakeError, setWakeError] = useState<string | null>(null);
  const asleepNoticeLines = useMemo(
    () => formatAsleepNoticeLines(asleepNotices, isGroup),
    [asleepNotices, isGroup],
  );
  const [isDragging, setIsDragging] = useState(false);
  const [lightbox, setLightbox] = useState<LightboxState | null>(null);
  const [expandedThoughts, setExpandedThoughts] = useState<Record<string, boolean>>({});
  const [defaultExpandThought, setDefaultExpandThought] = useState(false);
  const [busyMsgId, setBusyMsgId] = useState<number | null>(null);
  const [recallConfirmTarget, setRecallConfirmTarget] = useState<TimelineMessage | null>(null);
  const [generatingImageByMsgId, setGeneratingImageByMsgId] = useState<
    Record<number, GenerateImageRequestMode>
  >({});
  const [replyTarget, setReplyTarget] = useState<MessageReplyTo | null>(null);
  const [highlightedMessageId, setHighlightedMessageId] = useState<number | null>(null);
  const [curatedBadges, setCuratedBadges] = useState<CuratedBadgeItem[]>([]);

  // Room scene, outfit quick popover, 3A gift undo banner, & Scheme B pending gift states
  const [clockTick, setClockTick] = useState(0);
  const [failedBannerUrls, setFailedBannerUrls] = useState<Record<string, boolean>>({});
  const [movingToCharId, setMovingToCharId] = useState<string | null>(null);
  const [activePopoverCharId, setActivePopoverCharId] = useState<string | null>(null);
  const [outfitOverrides, setOutfitOverrides] = useState<Record<string, CurrentOutfit | null>>({});
  const [townWeather, setTownWeather] = useState<string>('');
  const [weatherLoaded, setWeatherLoaded] = useState<boolean>(false);
  const [townDigest, setTownDigest] = useState<TownDigestResponse | null>(null);
  const [wardrobeItemsByChar, setWardrobeItemsByChar] = useState<Record<string, WardrobeItem[]>>(
    {},
  );
  const [loadingWardrobeCharId, setLoadingWardrobeCharId] = useState<string | null>(null);
  const [wardrobeLoadError, setWardrobeLoadError] = useState<string | null>(null);
  const [lockingCharId, setLockingCharId] = useState<string | null>(null);
  const [wearingItemId, setWearingItemId] = useState<string | null>(null);
  const [giftUndoBanners, setGiftUndoBanners] = useState<GiftUndoBannerItem[]>([]);
  const [scheduleBanner, setScheduleBanner] = useState<ScheduleUpdatedBannerState | null>(null);
  const [scheduleBannerFading, setScheduleBannerFading] = useState(false);
  const [scheduleBannerPaused, setScheduleBannerPaused] = useState(false);
  const [directedSceneBanner, setDirectedSceneBanner] =
    useState<DirectedSceneBannerState | null>(null);
  const [pendingGifts, setPendingGifts] = useState<WardrobePendingGift[]>([]);
  const [pendingWearNowMap, setPendingWearNowMap] = useState<Record<string, boolean>>({});
  const [busyPendingGiftId, setBusyPendingGiftId] = useState<string | null>(null);

  // Optional TV extension state (authoritative config maintained across all chat modes;
  // live TV player panel strictly gated to in_person configured TV room)
  const [tvConfigResp, setTvConfigResp] = useState<TvConfigResponse | null>(() =>
    getCachedTvConfig(),
  );
  const [tvSession, setTvSession] = useState<TvRoomSession | null>(null);
  const [tvPanelOpen, setTvPanelOpen] = useState(false);
  const [watchingTvShareMessageId, setWatchingTvShareMessageId] = useState<number | null>(null);
  const [movingToTransitRoomId, setMovingToTransitRoomId] = useState<string | null>(null);
  const [reenablingDmCharId, setReenablingDmCharId] = useState<string | null>(null);
  const [isMobileViewport, setIsMobileViewport] = useState<boolean>(readIsMobileViewport);
  const isReenablingDm = Boolean(dmChar && reenablingDmCharId === dmChar.id);

  const tvConfig = tvConfigResp?.config ?? null;
  const tvWorldMatches =
    !activeWorldId || !tvConfigResp || tvConfigResp.active_world_id === activeWorldId;
  const tvEnabled = Boolean(
    authStatus === 'authenticated' && tvConfig?.enabled === true && tvWorldMatches,
  );
  const isTvRoom = Boolean(
    mode === 'in_person' &&
      roomId &&
      tvEnabled &&
      tvConfigResp?.active_room_valid &&
      tvConfigResp.active_room_id === roomId,
  );
  const tvTargetWorldId = activeWorldId ?? tvConfigResp?.active_world_id ?? null;
  const showTvPanel = isTvRoom && tvPanelOpen && Boolean(roomId);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const composerInputRef = useRef<HTMLTextAreaElement | null>(null);
  const composerHandleRef = useRef<ChatComposerHandle | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const moreMenuContainerRef = useRef<HTMLDivElement | null>(null);
  const moreMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const moreMenuPanelRef = useRef<HTMLDivElement | null>(null);
  const moreMenuEnterFocusRef = useRef(false);
  const messageListRef = useRef<HTMLDivElement | null>(null);
  const messageListContentRef = useRef<HTMLDivElement | null>(null);
  const msgRowRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const highlightTimerRef = useRef<number | null>(null);
  const activePopoverCharIdRef = useRef<string | null>(null);
  activePopoverCharIdRef.current = activePopoverCharId;
  const outfitFetchSeqRef = useRef(0);
  const wardrobeFetchSeqByCharRef = useRef<Map<string, number>>(new Map());
  const tempIdCounter = useRef(-1);
  const messagesRef = useRef<TimelineMessage[]>([]);
  messagesRef.current = messages;
  const charMapRef = useRef(charMap);
  charMapRef.current = charMap;
  const placesRef = useRef(places);
  placesRef.current = places;
  const movedNoticeRef = useRef(movedNotice);
  movedNoticeRef.current = movedNotice;
  const scheduleBannerElRef = useRef<HTMLDivElement | null>(null);
  const scheduleBannerTimerRef = useRef<number | null>(null);
  const scheduleBannerFadeTimerRef = useRef<number | null>(null);
  const scheduleBannerSeqRef = useRef(0);
  const directedSceneBannerSeqRef = useRef(0);
  const scheduleBannerHoverRef = useRef(false);
  const scheduleBannerFocusRef = useRef(false);
  const lastScheduleWorldRefreshAtRef = useRef(0);
  const visibleCharIdsRef = useRef(visibleCharIds);
  visibleCharIdsRef.current = visibleCharIds;
  const roomIdRef = useRef(roomId);
  roomIdRef.current = roomId;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const sendingRef = useRef(sending);
  sendingRef.current = sending;
  const pendingJointMoveRef = useRef<PendingJointMoveState | null>(pendingJointMove);
  pendingJointMoveRef.current = pendingJointMove;
  const jointMoveNavTimerRef = useRef<number | null>(null);
  const activeRoomKeyRef = useRef(roomKey);
  activeRoomKeyRef.current = roomKey;
  const wakingInPersonRef = useRef(false);
  const recentlyWokenCharIdsRef = useRef<Record<string, boolean>>({});
  recentlyWokenCharIdsRef.current = recentlyWokenCharIds;
  const lastSeenNearBottomMaxIdRef = useRef<number>(0);
  const roomSearchSeqRef = useRef<number>(0);
  const roomUploadGenRef = useRef<number>(0);
  const sendAttemptSeqRef = useRef<number>(0);
  const completedWsRunIdsRef = useRef<Set<string>>(new Set());
  const mountedRef = useRef(true);
  const activeWorldIdRef = useRef<string | null>(activeWorldId);
  activeWorldIdRef.current = activeWorldId;
  const worldStateEpochRef = useRef<number>(worldStateEpoch);
  worldStateEpochRef.current = worldStateEpoch;
  const routeKeyRef = useRef(`${mode}:${roomKey}:${location.pathname}`);
  routeKeyRef.current = `${mode}:${roomKey}:${location.pathname}`;
  const tvConfigRespRef = useRef<TvConfigResponse | null>(tvConfigResp);
  tvConfigRespRef.current = tvConfigResp;
  const tvConfigFetchSeqRef = useRef(0);
  const tvTimeReportRef = useRef<(() => TvTimeReportSnapshot) | null>(null);
  const tvSessionRef = useRef<TvRoomSession | null>(tvSession);
  tvSessionRef.current = tvSession;
  const isTvRoomRef = useRef(isTvRoom);
  isTvRoomRef.current = isTvRoom;
  const tvTargetWorldIdRef = useRef<string | null>(tvTargetWorldId);
  tvTargetWorldIdRef.current = tvTargetWorldId;
  const activeTvTargetKeyRef = useRef('');
  activeTvTargetKeyRef.current = isTvRoom && roomId ? `${tvTargetWorldId ?? ''}:${roomId}` : '';
  const tvOpeningRef = useRef(false);
  const tvSessionMutationSeqRef = useRef(0);
  const tvPanelUserToggledRef = useRef(false);
  const watchShareSeqRef = useRef(0);
  const transitNavSeqRef = useRef(0);
  const prevRouteOrWorldRef = useRef<{ routeKey: string; worldId: string | null }>({
    routeKey: `${mode}:${roomKey}:${location.pathname}`,
    worldId: activeWorldId,
  });
  const watchingTvShareRef = useRef<number | null>(null);
  const movingToTransitRoomRef = useRef<string | null>(null);
  const lastSentTvSubtitleRef = useRef<string | null>(null);
  const proactiveRefreshSeqRef = useRef(0);
  const phoneReadAckSeqByRoomRef = useRef<Map<string, number>>(new Map());
  const pendingUnseqPhoneCharReplyRef = useRef(false);
  const generatingImageIdsRef = useRef<Set<number>>(new Set());
  const lastImageFailToastByMsgRef = useRef<Map<number, number>>(new Map());

  // Scroll stickiness, initial bottom-pin stabilization, pagination, drag counter, bookmark set, and silent catch-up refs
  const loadingTimelineRef = useRef(loadingTimeline);
  loadingTimelineRef.current = loadingTimeline;
  const isNearBottomRef = useRef(true);
  const pendingInitialScrollRef = useRef(true);
  const initialPinActiveRef = useRef(false);
  const initialPinStartedAtRef = useRef(0);
  const initialPinTimerRef = useRef<number | null>(null);
  const initialSnapRafRef = useRef<number | null>(null);
  const growthSnapRafRef = useRef<number | null>(null);
  const prependAnchorPendingRef = useRef(false);
  const prependAnchorRaf1Ref = useRef<number | null>(null);
  const prependAnchorRaf2Ref = useRef<number | null>(null);
  const highlightMsgParamRef = useRef<number | null>(null);
  const highlightJumpActiveRef = useRef(false);
  const hydratedRoomKeyRef = useRef<string | null>(null);
  const programmaticScrollRef = useRef<ProgrammaticScrollGuard | null>(null);
  const userScrollIntentUntilRef = useRef(0);
  const pointerDownInListRef = useRef(false);
  const touchStartYRef = useRef<number | null>(null);
  const touchMinYRef = useRef<number | null>(null);
  const lastScrollTopRef = useRef(0);
  const lastScrollHeightRef = useRef(0);
  const lastClientHeightRef = useRef(0);
  const prevLocationKeyRef = useRef(location.key);
  const prevRoomKeyForLocationRef = useRef(roomKey);
  const hasMoreHistoryRef = useRef(false);
  hasMoreHistoryRef.current = hasMoreHistory;
  const loadingOlderRef = useRef(false);
  loadingOlderRef.current = loadingOlder;
  const dragDepthRef = useRef(0);
  const lastSilentSyncAtRef = useRef(0);
  const bookmarkedIdsSetRef = useRef<Set<number>>(new Set());
  const handledHighlightKeyRef = useRef<string | null>(null);
  const appliedPrefillKeyRef = useRef<string | null>(null);
  const searchComposingRef = useRef<boolean>(false);
  const searchLastCompEndRef = useRef<number | null>(null);

  // Voice auto-play sequential queue refs
  const autoPlayVoiceRef = useRef(autoPlayVoice);
  autoPlayVoiceRef.current = autoPlayVoice;
  const autoPlayQueueRef = useRef<number[]>([]);
  const activeAutoPlayMsgIdRef = useRef<number | null>(null);
  const pendingAudioByMsgIdRef = useRef<Map<number, PendingAudioPatch>>(new Map());

  // Per-room streaming state registries (draft_id-scoped) + rAF delta batching
  const streamDraftsRef = useRef<StreamDraftRegistry>(new StreamDraftRegistry());
  const finalizedMsgIdByCharRef = useRef<Map<string, number>>(new Map());
  const persistedCharMsgIdsRef = useRef<Set<number>>(new Set());
  const fallbackNotifiedKeysRef = useRef<Set<string>>(new Set());
  const deltaRafIdRef = useRef<number | null>(null);
  const activeWsRunIdRef = useRef<string | null>(null);
  const hasActiveSseRef = useRef<boolean>(false);
  const activeSseSessionRef = useRef<ActiveSseSession | null>(null);
  const activeSendInFlightSessionRef = useRef<ActiveSseSession | null>(null);
  const stoppingRef = useRef<boolean>(false);

  const releaseSendInFlight = useCallback((session: ActiveSseSession) => {
    if (activeSendInFlightSessionRef.current === session) {
      activeSendInFlightSessionRef.current = null;
      setSubmittingSend(false);
    }
  }, []);

  const clearScheduleBannerTimers = useCallback(() => {
    if (scheduleBannerTimerRef.current !== null) {
      window.clearTimeout(scheduleBannerTimerRef.current);
      scheduleBannerTimerRef.current = null;
    }
    if (scheduleBannerFadeTimerRef.current !== null) {
      window.clearTimeout(scheduleBannerFadeTimerRef.current);
      scheduleBannerFadeTimerRef.current = null;
    }
  }, []);

  const handleDismissScheduleBanner = useCallback(() => {
    const bannerEl = scheduleBannerElRef.current;
    let shouldRestoreKeyboardFocus = false;
    if (
      bannerEl &&
      typeof document !== 'undefined' &&
      document.activeElement &&
      bannerEl.contains(document.activeElement)
    ) {
      try {
        shouldRestoreKeyboardFocus = bannerEl.querySelector(':focus-visible') !== null;
      } catch {
        shouldRestoreKeyboardFocus = false;
      }
    }
    clearScheduleBannerTimers();
    scheduleBannerHoverRef.current = false;
    scheduleBannerFocusRef.current = false;
    setScheduleBannerPaused(false);
    setScheduleBannerFading(false);
    setScheduleBanner(null);
    if (shouldRestoreKeyboardFocus && typeof window !== 'undefined') {
      window.requestAnimationFrame(() => {
        const composer = composerInputRef.current;
        if (composer && !composer.disabled) {
          composer.focus();
        }
      });
    }
  }, [clearScheduleBannerTimers]);

  const clearInitialPinTimer = useCallback(() => {
    if (initialPinTimerRef.current !== null && typeof window !== 'undefined') {
      window.clearTimeout(initialPinTimerRef.current);
      initialPinTimerRef.current = null;
    }
  }, []);

  const cancelPendingSnapRafs = useCallback(() => {
    if (typeof window === 'undefined') return;
    if (initialSnapRafRef.current !== null) {
      window.cancelAnimationFrame(initialSnapRafRef.current);
      initialSnapRafRef.current = null;
    }
    if (growthSnapRafRef.current !== null) {
      window.cancelAnimationFrame(growthSnapRafRef.current);
      growthSnapRafRef.current = null;
    }
  }, []);

  const cancelPrependAnchorRafs = useCallback(() => {
    if (typeof window === 'undefined') return;
    if (prependAnchorRaf1Ref.current !== null) {
      window.cancelAnimationFrame(prependAnchorRaf1Ref.current);
      prependAnchorRaf1Ref.current = null;
    }
    if (prependAnchorRaf2Ref.current !== null) {
      window.cancelAnimationFrame(prependAnchorRaf2Ref.current);
      prependAnchorRaf2Ref.current = null;
    }
  }, []);

  const disarmInitialPin = useCallback(() => {
    initialPinActiveRef.current = false;
    initialPinStartedAtRef.current = 0;
    clearInitialPinTimer();
    if (initialSnapRafRef.current !== null && typeof window !== 'undefined') {
      window.cancelAnimationFrame(initialSnapRafRef.current);
      initialSnapRafRef.current = null;
    }
  }, [clearInitialPinTimer]);

  const scheduleInitialPinIdleRelease = useCallback(() => {
    clearInitialPinTimer();
    if (!initialPinActiveRef.current || typeof window === 'undefined') return;
    const delayMs = computeNextPinTimeoutDelayMs({
      startedAtMs: initialPinStartedAtRef.current,
      nowMs: Date.now(),
    });
    if (delayMs <= 0) {
      initialPinActiveRef.current = false;
      return;
    }
    initialPinTimerRef.current = window.setTimeout(() => {
      initialPinTimerRef.current = null;
      initialPinActiveRef.current = false;
    }, delayMs);
  }, [clearInitialPinTimer]);

  const scrollMessageListToBottom = useCallback(
    (behavior: ScrollBehavior = 'smooth', opts?: { force?: boolean }) => {
      const el = messageListRef.current;
      if (!el) return;
      const distance = computeDistanceFromBottom(el.scrollHeight, el.scrollTop, el.clientHeight);
      if (!opts?.force && distance <= SNAP_BOTTOM_EPSILON_PX) {
        lastScrollTopRef.current = el.scrollTop;
        lastScrollHeightRef.current = el.scrollHeight;
        lastClientHeightRef.current = el.clientHeight;
        return;
      }
      const effectiveBehavior: ScrollBehavior =
        behavior === 'smooth' && prefersReducedMotion() ? 'auto' : behavior;
      const now = Date.now();
      const targetTop = Math.max(0, el.scrollHeight - el.clientHeight);
      if (effectiveBehavior === 'auto') {
        el.scrollTop = el.scrollHeight;
        const landedTop = el.scrollTop;
        programmaticScrollRef.current = {
          mode: 'auto',
          targetTop: landedTop,
          untilMs: now + PROGRAMMATIC_AUTO_SCROLL_GRACE_MS,
        };
        lastScrollTopRef.current = landedTop;
      } else {
        programmaticScrollRef.current = {
          mode: 'smooth',
          targetTop,
          untilMs: now + PROGRAMMATIC_SMOOTH_SCROLL_GRACE_MS,
        };
        if (typeof el.scrollTo === 'function') {
          el.scrollTo({ top: el.scrollHeight, behavior: effectiveBehavior });
        } else {
          el.scrollTop = el.scrollHeight;
        }
      }
      lastScrollHeightRef.current = el.scrollHeight;
      lastClientHeightRef.current = el.clientHeight;
    },
    [],
  );

  const canSnapToBottomNow = useCallback(
    () =>
      shouldSnapToBottomOnContentGrowth({
        pinActive: initialPinActiveRef.current,
        isNearBottom: isNearBottomRef.current,
        loadingOlderHistory: loadingOlderRef.current || prependAnchorPendingRef.current,
        hasHighlightMsg: highlightJumpActiveRef.current,
      }),
    [],
  );

  const snapDuringContentGrowth = useCallback(
    (opts?: { scheduleFollowUpFrame?: boolean }) => {
      const runSnap = () => {
        if (loadingTimelineRef.current || messagesRef.current.length === 0) return;
        if (!canSnapToBottomNow()) return;
        isNearBottomRef.current = true;
        setShowScrollBottomBtn((prev) => (prev ? false : prev));
        scrollMessageListToBottom('auto');
        if (initialPinActiveRef.current) {
          scheduleInitialPinIdleRelease();
        }
      };

      runSnap();

      if (
        opts?.scheduleFollowUpFrame &&
        typeof window !== 'undefined' &&
        growthSnapRafRef.current === null
      ) {
        growthSnapRafRef.current = window.requestAnimationFrame(() => {
          growthSnapRafRef.current = null;
          runSnap();
        });
      }
    },
    [canSnapToBottomNow, scheduleInitialPinIdleRelease, scrollMessageListToBottom],
  );

  const armInitialBottomPinAndSnap = useCallback(() => {
    highlightJumpActiveRef.current = false;
    initialPinActiveRef.current = true;
    initialPinStartedAtRef.current = Date.now();
    scheduleInitialPinIdleRelease();
    isNearBottomRef.current = true;
    setShowScrollBottomBtn((prev) => (prev ? false : prev));
    scrollMessageListToBottom('auto', { force: true });

    if (typeof window !== 'undefined') {
      if (initialSnapRafRef.current !== null) {
        window.cancelAnimationFrame(initialSnapRafRef.current);
      }
      initialSnapRafRef.current = window.requestAnimationFrame(() => {
        initialSnapRafRef.current = null;
        if (loadingTimelineRef.current || messagesRef.current.length === 0) return;
        if (!canSnapToBottomNow()) return;
        isNearBottomRef.current = true;
        setShowScrollBottomBtn((prev) => (prev ? false : prev));
        scrollMessageListToBottom('auto');
        if (initialPinActiveRef.current) {
          scheduleInitialPinIdleRelease();
        }
      });
    }
  }, [canSnapToBottomNow, scheduleInitialPinIdleRelease, scrollMessageListToBottom]);

  const scrollTailMessageIntoView = useCallback(
    (msgId: number) => {
      const cur = messagesRef.current;
      if (cur.length === 0 || cur[cur.length - 1].id !== msgId || !canSnapToBottomNow()) {
        return;
      }
      window.requestAnimationFrame(() => {
        if (!canSnapToBottomNow()) return;
        if (initialPinActiveRef.current) {
          snapDuringContentGrowth();
        } else {
          scrollMessageListToBottom('smooth');
        }
      });
    },
    [canSnapToBottomNow, scrollMessageListToBottom, snapDuringContentGrowth],
  );

  const handleMessageListScroll = useCallback(() => {
    const el = messageListRef.current;
    if (!el) return;
    const now = Date.now();
    const prevScrollTop = lastScrollTopRef.current;
    const prevScrollHeight = lastScrollHeightRef.current;
    const prevClientHeight = lastClientHeightRef.current;
    const nextScrollTop = el.scrollTop;
    const nextScrollHeight = el.scrollHeight;
    const nextClientHeight = el.clientHeight;

    const programmatic = isProgrammaticScrollActive({
      guard: programmaticScrollRef.current,
      nowMs: now,
      prevScrollTop,
      nextScrollTop,
    });
    if (!programmatic && programmaticScrollRef.current !== null) {
      programmaticScrollRef.current = null;
    }

    const userIntentActive =
      pointerDownInListRef.current || now <= userScrollIntentUntilRef.current;

    const resolution = resolveScrollEventState({
      scrollHeight: nextScrollHeight,
      scrollTop: nextScrollTop,
      clientHeight: nextClientHeight,
      prevScrollTop,
      prevScrollHeight,
      prevClientHeight,
      pinActive: initialPinActiveRef.current,
      wasNearBottom: isNearBottomRef.current,
      isProgrammaticScroll: programmatic,
      userIntentActive,
      loadingOlderHistory: loadingOlderRef.current || prependAnchorPendingRef.current,
      hasHighlightMsg: highlightJumpActiveRef.current,
      thresholdPx: NEAR_BOTTOM_THRESHOLD_PX,
    });

    if (
      programmatic &&
      programmaticScrollRef.current?.mode === 'smooth' &&
      resolution.distanceFromBottom <= SNAP_BOTTOM_EPSILON_PX
    ) {
      programmaticScrollRef.current = null;
    }

    lastScrollTopRef.current = nextScrollTop;
    lastScrollHeightRef.current = nextScrollHeight;
    lastClientHeightRef.current = nextClientHeight;

    if (initialPinActiveRef.current && !resolution.nextPinActive) {
      disarmInitialPin();
    }
    isNearBottomRef.current = resolution.nextIsNearBottom;
    setShowScrollBottomBtn((prev) =>
      prev === resolution.showScrollBottomBtn ? prev : resolution.showScrollBottomBtn,
    );

    if (resolution.shouldSnapBack) {
      snapDuringContentGrowth();
    }
  }, [disarmInitialPin, snapDuringContentGrowth]);

  const clearPendingDeltas = useCallback(() => {
    if (deltaRafIdRef.current !== null && typeof window !== 'undefined') {
      window.cancelAnimationFrame(deltaRafIdRef.current);
      deltaRafIdRef.current = null;
    }
    streamDraftsRef.current.clearPendingDeltas();
  }, []);

  const flushPendingDeltas = useCallback(() => {
    if (deltaRafIdRef.current !== null && typeof window !== 'undefined') {
      window.cancelAnimationFrame(deltaRafIdRef.current);
      deltaRafIdRef.current = null;
    }
    const updatesByTempId = streamDraftsRef.current.drainPendingDeltasByTempId();
    if (updatesByTempId.size === 0) return;

    setMessages((prev) => {
      let changed = false;
      const next = prev.map((m) => {
        const patch = updatesByTempId.get(m.id);
        if (!patch) return m;
        changed = true;
        return {
          ...m,
          thought_content: patch.thought
            ? (m.thought_content ?? '') + patch.thought
            : m.thought_content,
          content: patch.content ? m.content + patch.content : m.content,
        };
      });
      return changed ? next : prev;
    });

    if (canSnapToBottomNow() && typeof window !== 'undefined') {
      window.requestAnimationFrame(() => {
        if (canSnapToBottomNow()) {
          scrollMessageListToBottom('auto');
        }
      });
    }
  }, [canSnapToBottomNow, scrollMessageListToBottom]);

  const clearRoomStreamTracking = useCallback(
    (opts?: { resetClosedDrafts?: boolean }) => {
      clearPendingDeltas();
      if (opts?.resetClosedDrafts) {
        streamDraftsRef.current.reset();
        fallbackNotifiedKeysRef.current.clear();
      } else {
        streamDraftsRef.current.clearActiveAndMarkClosed();
      }
      finalizedMsgIdByCharRef.current.clear();
      activeWsRunIdRef.current = null;
    },
    [clearPendingDeltas],
  );

  const notifyModelFallbackOnce = useCallback(
    (params: {
      draftId?: string | null;
      runId?: string | null;
      cid?: string | null;
      fallbackUsed: boolean;
      fallbackToModel?: string | null;
    }) => {
      if (!params.fallbackUsed) return;
      const dedupKey =
        normalizeDraftId(params.draftId) ??
        `${params.runId?.trim() || 'live'}:${params.cid?.trim() || 'assistant'}:${params.fallbackToModel?.trim() || ''}`;
      if (fallbackNotifiedKeysRef.current.has(dedupKey)) return;
      fallbackNotifiedKeysRef.current.add(dedupKey);
      if (fallbackNotifiedKeysRef.current.size > 128) {
        const oldest = fallbackNotifiedKeysRef.current.values().next().value;
        if (oldest !== undefined) {
          fallbackNotifiedKeysRef.current.delete(oldest);
        }
      }
      const fallbackCid = params.cid?.trim() || null;
      setStreamError((prev) => {
        if (!prev) return null;
        // Preserve an inline error banner belonging to a different concurrent character
        // (e.g. parallel multi-char room where Character A failed while Character B fell back).
        if (prev.cid && prev.cid !== fallbackCid) {
          return prev;
        }
        return null;
      });
      pushToast({
        type: 'info',
        message: formatModelFallbackToast(params.fallbackToModel),
      });
    },
    [pushToast],
  );

  const prunePendingAirStatus = useCallback(
    (excludeIds: Iterable<string>, opts?: { clearGeneric?: boolean }) => {
      setAirStatus((prev) =>
        pruneAirTypingStatus(prev, excludeIds, charMapRef.current, modeRef.current, opts),
      );
    },
    [],
  );

  const enqueueAutoPlayMessage = useCallback((msgId: number) => {
    if (!autoPlayVoiceRef.current || msgId <= 0) return;
    if (activeAutoPlayMsgIdRef.current === msgId || autoPlayQueueRef.current.includes(msgId)) {
      return;
    }
    if (activeAutoPlayMsgIdRef.current === null) {
      activeAutoPlayMsgIdRef.current = msgId;
      setAudioPlaySignalByMsgId((prev) => ({ ...prev, [msgId]: (prev[msgId] ?? 0) + 1 }));
    } else {
      autoPlayQueueRef.current.push(msgId);
    }
  }, []);

  const handleAudioEnded = useCallback((msgId: number) => {
    if (activeAutoPlayMsgIdRef.current === msgId) {
      activeAutoPlayMsgIdRef.current = null;
    }
    if (!autoPlayVoiceRef.current) {
      autoPlayQueueRef.current = [];
      return;
    }
    while (autoPlayQueueRef.current.length > 0) {
      const nextId = autoPlayQueueRef.current.shift()!;
      if (messagesRef.current.some((m) => m.id === nextId)) {
        activeAutoPlayMsgIdRef.current = nextId;
        setAudioPlaySignalByMsgId((prev) => ({ ...prev, [nextId]: (prev[nextId] ?? 0) + 1 }));
        return;
      }
    }
  }, []);

  // Persist auto-play voice preference & clear queue when turned off
  useEffect(() => {
    try {
      localStorage.setItem(AUTOPLAY_VOICE_STORAGE_KEY, autoPlayVoice ? '1' : '0');
    } catch {
      // ignore storage errors
    }
    if (!autoPlayVoice) {
      autoPlayQueueRef.current = [];
      activeAutoPlayMsgIdRef.current = null;
    }
  }, [autoPlayVoice]);

  // Persist room watercolor ambience backdrop preference
  useEffect(() => {
    try {
      localStorage.setItem(ROOM_BG_STORAGE_KEY, showRoomBg ? '1' : '0');
    } catch {
      // ignore storage errors
    }
  }, [showRoomBg]);

  // Lazily fetch today's town digest in in-person rooms for holiday/anniversary micro-badge & weather fallback
  useEffect(() => {
    if (mode !== 'in_person' || authStatus !== 'authenticated') return;
    let cancelled = false;
    void api
      .getTownDigest()
      .then((res) => {
        if (cancelled) return;
        setTownDigest(res);
        if (res.weather) {
          setTownWeather((prev) => prev || res.weather);
          setWeatherLoaded(true);
        }
      })
      .catch(() => {
        // Non-fatal: empty room scene badge degrades gracefully
      });
    return () => {
      cancelled = true;
    };
  }, [mode, authStatus, activeWorldId]);

  // Track max persisted message ID seen near bottom so "scroll to bottom" counts only newly arriving tail messages
  useEffect(() => {
    if (loadingTimeline || hydratedRoomKeyRef.current !== roomKey) return;
    const curMaxId = getMaxPersistedMessageId(messages);
    if (!showScrollBottomBtn) {
      lastSeenNearBottomMaxIdRef.current = Math.max(lastSeenNearBottomMaxIdRef.current, curMaxId);
      setScrolledUpAnchorMaxId((prev) => (prev === null ? prev : null));
    } else {
      setScrolledUpAnchorMaxId((prev) =>
        prev !== null ? prev : lastSeenNearBottomMaxIdRef.current || curMaxId,
      );
    }
  }, [loadingTimeline, roomKey, messages, showScrollBottomBtn]);

  const buildStreamingDraftStub = useCallback(
    (
      cid: string,
      tempId: number,
      opts?: {
        draftId?: string | null;
        content?: string;
        thought_content?: string;
        created_at?: string | null;
        channel?: 'in_person' | 'phone';
        roomKey?: string;
      },
    ): TimelineMessage => {
      const curMode = opts?.channel ?? modeRef.current;
      const curRoomKey = opts?.roomKey ?? activeRoomKeyRef.current;
      return {
        id: tempId,
        seq: 0,
        channel: curMode,
        room_key: curRoomKey,
        room_id: curMode === 'in_person' ? roomIdRef.current ?? null : null,
        sender_type: 'character',
        sender_id: cid,
        visible_char_ids: visibleCharIdsRef.current,
        content: opts?.content ?? '',
        attachments: [],
        thought_content: opts?.thought_content ?? '',
        created_at: opts?.created_at || new Date().toISOString(),
        _streaming: true,
        _draft_id: opts?.draftId ?? undefined,
      };
    },
    [],
  );

  const ensureStreamingBubble = useCallback(
    (
      cid: string,
      opts?: {
        draftId?: string | null;
        replacedDraftId?: string | null;
        content?: string;
        thought_content?: string;
        created_at?: string | null;
        initialDeltaSeq?: number;
      },
    ): { status: 'ignored_stale' | 'existing' | 'created'; tempId: number | null } => {
      const res = streamDraftsRef.current.startDraft(
        cid,
        opts?.draftId,
        () => tempIdCounter.current--,
        opts?.initialDeltaSeq ?? 0,
        opts?.replacedDraftId,
      );
      if (res.status === 'ignored_stale') {
        return { status: 'ignored_stale', tempId: null };
      }

      if (res.status === 'created' || res.evictedTempIds.length > 0) {
        const evicted = res.evictedTempIds.length > 0 ? new Set(res.evictedTempIds) : null;
        const stub =
          res.status === 'created'
            ? buildStreamingDraftStub(res.draft.characterId, res.draft.tempId, {
                draftId: res.draft.draftId,
                content: opts?.content,
                thought_content: opts?.thought_content,
                created_at: opts?.created_at,
              })
            : null;
        setMessages((prev) => {
          const base = evicted ? prev.filter((m) => !evicted.has(m.id)) : prev;
          if (!stub) return base;
          return base.some((m) => m.id === stub.id) ? base : [...base, stub];
        });
      }

      return { status: res.status, tempId: res.draft.tempId };
    },
    [buildStreamingDraftStub],
  );

  const applyStreamDelta = useCallback(
    (
      rawCid: string | undefined,
      kind: 'thought' | 'content',
      delta: string,
      deltaSeq?: number | null,
      rawDraftId?: string,
    ): boolean => {
      if (!delta) return false;
      const res = streamDraftsRef.current.applyDelta({
        rawCid,
        rawDraftId,
        kind,
        delta,
        deltaSeq,
        fallbackCharId: visibleCharIdsRef.current[0] ?? 'assistant',
        allocateTempId: () => tempIdCounter.current--,
      });
      if (res.status === 'ignored_stale') {
        return false;
      }
      if (res.status === 'deduped') {
        return true;
      }

      if (res.created) {
        const stub = buildStreamingDraftStub(res.draft.characterId, res.draft.tempId, {
          draftId: res.draft.draftId,
        });
        setMessages((prev) => (prev.some((m) => m.id === stub.id) ? prev : [...prev, stub]));
        prunePendingAirStatus([res.draft.characterId], { clearGeneric: true });
      }

      if (deltaRafIdRef.current === null && typeof window !== 'undefined') {
        deltaRafIdRef.current = window.requestAnimationFrame(() => {
          flushPendingDeltas();
        });
      }
      return true;
    },
    [buildStreamingDraftStub, flushPendingDeltas, prunePendingAirStatus],
  );

  const syncPhoneReadReceipt = useCallback(
    (
      targetRoomKey: string,
      opts?: {
        seq?: number | null;
        maxCharSeq?: number;
        newCharacterActivity?: boolean;
        forceWithoutSeq?: boolean;
      },
    ) => {
      if (modeRef.current !== 'phone') return;
      if (activeRoomKeyRef.current !== targetRoomKey) return;
      const canonicalKey = normalizePhoneRoomKey(targetRoomKey);
      if (!canonicalKey) return;

      const appState = useAppStore.getState();
      if (appState.authStatus !== 'authenticated') return;

      const storeUnread = appState.unreadPhoneByRoom[canonicalKey] ?? 0;
      const prevAcked = phoneReadAckSeqByRoomRef.current.get(canonicalKey);
      const seqNum =
        typeof opts?.seq === 'number' && Number.isFinite(opts.seq) && opts.seq > 0
          ? Math.floor(opts.seq)
          : undefined;
      const charSeqNum =
        typeof opts?.maxCharSeq === 'number' &&
        Number.isFinite(opts.maxCharSeq) &&
        opts.maxCharSeq > 0
          ? Math.floor(opts.maxCharSeq)
          : opts?.newCharacterActivity && seqNum !== undefined
            ? seqNum
            : 0;

      const hasNewerCharActivity = Boolean(
        opts?.newCharacterActivity &&
          (seqNum !== undefined
            ? prevAcked === undefined || seqNum > prevAcked
            : opts?.forceWithoutSeq),
      );
      const hasNewerTimelineChar = prevAcked !== undefined && charSeqNum > prevAcked;
      const coldLoadHasCharMessages = !appState.phoneUnreadLoaded && charSeqNum > 0;

      const shouldPost =
        storeUnread > 0 ||
        hasNewerCharActivity ||
        hasNewerTimelineChar ||
        coldLoadHasCharMessages;

      if (!shouldPost) {
        if (seqNum !== undefined && (prevAcked === undefined || seqNum > prevAcked)) {
          phoneReadAckSeqByRoomRef.current.set(canonicalKey, seqNum);
        }
        return;
      }

      if (seqNum !== undefined) {
        phoneReadAckSeqByRoomRef.current.set(
          canonicalKey,
          prevAcked !== undefined ? Math.max(prevAcked, seqNum) : seqNum,
        );
      }
      pendingUnseqPhoneCharReplyRef.current = false;
      void markPhoneChannelRead(canonicalKey, seqNum);
    },
    [markPhoneChannelRead],
  );

  const applyCharacterDone = useCallback(
    (
      raw: Record<string, unknown>,
      rawCid?: string,
      silent = false,
      opts?: { skipStreamCleanup?: boolean; draftId?: string },
    ): number | null => {
      const skipCleanup = Boolean(opts?.skipStreamCleanup);
      const draftId = opts?.draftId ?? extractEventDraftId(raw);
      const cid =
        rawCid?.trim() ||
        (draftId ? streamDraftsRef.current.getByDraftId(draftId)?.characterId : undefined) ||
        streamDraftsRef.current.getSingleActiveCharacterId();

      if (silent) {
        if (skipCleanup) {
          if (draftId) {
            streamDraftsRef.current.markClosed(draftId);
          }
          return null;
        }
        const { matched } = streamDraftsRef.current.consumeForCompletion({
          cid,
          rawDraftId: draftId,
        });
        if (matched) {
          prunePendingAirStatus([matched.characterId]);
          setMessages((prev) => prev.filter((m) => m.id !== matched.tempId));
        } else if (cid) {
          prunePendingAirStatus([cid]);
        }
        return null;
      }

      const curMode = modeRef.current;
      const parsed = parsePersistedMessageFromEvent(raw, {
        channel: curMode,
        roomKey: activeRoomKeyRef.current,
        roomId: curMode === 'in_person' ? roomIdRef.current ?? null : null,
        visibleCharIds: visibleCharIdsRef.current,
        fallbackSenderId: cid,
      });

      const realId = parsed?.message.id ?? 0;
      const alreadyPersisted =
        realId > 0 &&
        (persistedCharMsgIdsRef.current.has(realId) ||
          messagesRef.current.some((m) => m.id === realId));

      // Same-character multi-bubble safety (`A -> B -> A`):
      // Match strictly by `draft_id` when present (only falling back to `character_id` for legacy
      // events without `draft_id`), so a late event for `draft_1` NEVER touches `draft_3`.
      const hasDraftToConsume =
        !skipCleanup &&
        (draftId
          ? Boolean(streamDraftsRef.current.getByDraftId(draftId)) ||
            Boolean(
              !alreadyPersisted &&
                cid &&
                streamDraftsRef.current.getActiveByChar(cid)?.draftId === null,
            )
          : !alreadyPersisted && Boolean(cid && streamDraftsRef.current.getActiveByChar(cid)));

      if (hasDraftToConsume) {
        flushPendingDeltas();
      }

      const { matched, replaceTempId } = streamDraftsRef.current.consumeForCompletion({
        cid,
        rawDraftId: draftId,
        alreadyPersisted,
        skipStreamCleanup: skipCleanup,
      });
      if (matched) {
        prunePendingAirStatus([matched.characterId]);
      } else if (cid && !skipCleanup) {
        prunePendingAirStatus([cid]);
      }

      if (!parsed) {
        if (matched && matched.tempId < 0) {
          setMessages((prev) =>
            prev.map((m) => (m.id === matched.tempId ? { ...m, _streaming: false } : m)),
          );
        }
        return null;
      }

      const bufferedAudio = realId > 0 ? pendingAudioByMsgIdRef.current.get(realId) : undefined;
      if (bufferedAudio) {
        parsed.message = applyPendingAudioPatch(parsed.message, bufferedAudio);
        pendingAudioByMsgIdRef.current.delete(realId);
      }

      const resolvedCharId = cid || parsed.message.sender_id;
      if (resolvedCharId && recentlyWokenCharIdsRef.current[resolvedCharId]) {
        setRecentlyWokenCharIds((prev) => {
          if (!prev[resolvedCharId]) return prev;
          const next = { ...prev };
          delete next[resolvedCharId];
          return next;
        });
      }
      if (realId > 0) {
        persistedCharMsgIdsRef.current.add(realId);
        if (resolvedCharId && !alreadyPersisted && !skipCleanup) {
          finalizedMsgIdByCharRef.current.set(resolvedCharId, realId);
        }
      }

      if (!alreadyPersisted && !skipCleanup) {
        const fbMeta = extractStreamFallbackMeta(raw);
        if (fbMeta.fallbackUsed) {
          notifyModelFallbackOnce({
            draftId,
            runId: extractEventRunId(raw),
            cid: resolvedCharId,
            fallbackUsed: true,
            fallbackToModel: fbMeta.fallbackToModel,
          });
        }
      }

      setMessages((prev) => upsertPersistedMessage(prev, parsed, replaceTempId));

      if (
        replaceTempId !== undefined &&
        replaceTempId !== null &&
        realId > 0 &&
        realId !== replaceTempId
      ) {
        setCuratedBadges((prev) =>
          prev.map((b) => (b.anchor_msg_id === replaceTempId ? { ...b, anchor_msg_id: realId } : b)),
        );
      }
      if (realId > 0 && parsed.message.audio_asset_id) {
        enqueueAutoPlayMessage(realId);
      }
      if (
        curMode === 'phone' &&
        parsed.message.sender_type === 'character' &&
        !parsed.message.recalled_at
      ) {
        if (parsed.message.seq > 0) {
          syncPhoneReadReceipt(activeRoomKeyRef.current, {
            seq: parsed.message.seq,
            newCharacterActivity: true,
          });
        } else {
          pendingUnseqPhoneCharReplyRef.current = true;
        }
      }
      return realId > 0 ? realId : null;
    },
    [
      enqueueAutoPlayMessage,
      flushPendingDeltas,
      notifyModelFallbackOnce,
      syncPhoneReadReceipt,
      prunePendingAirStatus,
    ],
  );

  const applyPersistedMessageNew = useCallback(
    (raw: Record<string, unknown>) => {
      const curMode = modeRef.current;
      const draftId = extractEventDraftId(raw);
      const parsed = parsePersistedMessageFromEvent(raw, {
        channel: curMode,
        roomKey: activeRoomKeyRef.current,
        roomId: curMode === 'in_person' ? roomIdRef.current ?? null : null,
        visibleCharIds: visibleCharIdsRef.current,
      });
      if (!parsed || parsed.message.id <= 0 || parsed.message.recalled_at) return;

      let msg = parsed.message;
      const bufferedAudio = pendingAudioByMsgIdRef.current.get(msg.id);
      if (bufferedAudio) {
        msg = applyPendingAudioPatch(msg, bufferedAudio);
        parsed.message = msg;
        pendingAudioByMsgIdRef.current.delete(msg.id);
      }

      const alreadyPersisted =
        persistedCharMsgIdsRef.current.has(msg.id) ||
        messagesRef.current.some((m) => m.id === msg.id);

      let replaceTempId: number | null | undefined = alreadyPersisted ? null : undefined;
      if (msg.sender_type === 'character' && msg.sender_id) {
        persistedCharMsgIdsRef.current.add(msg.id);
        const allowLegacyCharFallback = !msg.is_proactive;
        const hasDraftToConsume = draftId
          ? Boolean(streamDraftsRef.current.getByDraftId(draftId)) ||
            Boolean(
              !alreadyPersisted &&
                streamDraftsRef.current.getActiveByChar(msg.sender_id)?.draftId === null,
            )
          : !alreadyPersisted &&
            allowLegacyCharFallback &&
            Boolean(streamDraftsRef.current.getActiveByChar(msg.sender_id));
        if (hasDraftToConsume) {
          flushPendingDeltas();
        }
        const consumed = streamDraftsRef.current.consumeForCompletion({
          cid: msg.sender_id,
          rawDraftId: draftId,
          alreadyPersisted,
          allowLegacyCharFallback,
        });
        replaceTempId = consumed.replaceTempId;
        if (!alreadyPersisted) {
          finalizedMsgIdByCharRef.current.set(msg.sender_id, msg.id);
        }
        if (consumed.matched) {
          prunePendingAirStatus([msg.sender_id]);
        } else if (!alreadyPersisted && !msg.is_proactive) {
          prunePendingAirStatus([msg.sender_id]);
        }
        setAsleepNotices((prev) =>
          prev.some((item) => item.characterId === msg.sender_id)
            ? prev.filter((item) => item.characterId !== msg.sender_id)
            : prev,
        );
        if (recentlyWokenCharIdsRef.current[msg.sender_id]) {
          setRecentlyWokenCharIds((prev) => {
            if (!prev[msg.sender_id]) return prev;
            const next = { ...prev };
            delete next[msg.sender_id];
            return next;
          });
        }
      }

      setMessages((prev) => upsertPersistedMessage(prev, parsed, replaceTempId));

      if (
        replaceTempId !== undefined &&
        replaceTempId !== null &&
        msg.id > 0 &&
        msg.id !== replaceTempId
      ) {
        setCuratedBadges((prev) =>
          prev.map((b) => (b.anchor_msg_id === replaceTempId ? { ...b, anchor_msg_id: msg.id } : b)),
        );
      }
      if (msg.sender_type === 'character' && msg.audio_asset_id) {
        enqueueAutoPlayMessage(msg.id);
      }
      if (curMode === 'phone' && msg.sender_type === 'character' && !msg.recalled_at) {
        if (msg.seq > 0) {
          syncPhoneReadReceipt(activeRoomKeyRef.current, {
            seq: msg.seq,
            newCharacterActivity: true,
          });
        } else {
          pendingUnseqPhoneCharReplyRef.current = true;
        }
      }
    },
    [enqueueAutoPlayMessage, flushPendingDeltas, syncPhoneReadReceipt, prunePendingAirStatus],
  );

  const applyStreamError = useCallback(
    (params: { cid?: string; draftId?: string; code: string; message: string }) => {
      const cid = params.cid?.trim();
      const did = normalizeDraftId(params.draftId);
      if (did) {
        const wasAlreadyClosed = streamDraftsRef.current.isClosed(did);
        const exactMatch = streamDraftsRef.current.getByDraftId(did);
        const activeForChar = cid ? streamDraftsRef.current.getActiveByChar(cid) : undefined;
        const isMismatchedStaleDraft =
          !exactMatch &&
          (wasAlreadyClosed ||
            Boolean(activeForChar && activeForChar.draftId !== null && activeForChar.draftId !== did));
        streamDraftsRef.current.markClosed(did);
        if (isMismatchedStaleDraft) {
          return;
        }
        const { matched } = streamDraftsRef.current.consumeForCompletion({
          cid,
          rawDraftId: did,
        });
        if (matched && matched.tempId < 0) {
          setMessages((prev) => prev.filter((m) => m.id !== matched.tempId));
        }
        const failedCid = matched?.characterId || cid;
        if (failedCid) {
          prunePendingAirStatus([failedCid]);
        }
      } else if (cid) {
        // Surgical cleanup: remove ONLY the failed character's unpersisted temp bubble;
        // never delete persisted messages or other concurrent characters' bubbles.
        const { matched } = streamDraftsRef.current.consumeForCompletion({ cid });
        if (matched && matched.tempId < 0) {
          setMessages((prev) => prev.filter((m) => m.id !== matched.tempId));
        }
        prunePendingAirStatus([cid]);
      } else {
        clearPendingDeltas();
        const tempIdsToDrop = streamDraftsRef.current.clearActiveAndMarkClosed();
        if (tempIdsToDrop.size > 0) {
          setMessages((prev) => prev.filter((m) => !tempIdsToDrop.has(m.id)));
        }
        setAirStatus(null);
      }

      setStreamError({ code: params.code, message: params.message, cid: cid || null });
      pushToast({ type: 'error', code: params.code, message: params.message });
    },
    [clearPendingDeltas, pushToast, prunePendingAirStatus],
  );

  const applyStreamDone = useCallback(
    (opts?: {
      stopped?: boolean;
      superseded?: boolean;
      clearSending?: boolean;
      keepStopping?: boolean;
    }) => {
      if (opts?.stopped || opts?.superseded) {
        clearPendingDeltas();
      } else {
        flushPendingDeltas();
      }
      const tempIdsToDrop = streamDraftsRef.current.clearActiveAndMarkClosed();
      activeWsRunIdRef.current = null;
      if (!opts?.keepStopping) {
        stoppingRef.current = false;
      }
      setAirStatus(null);
      setRecentlyWokenCharIds({});
      if (opts?.clearSending) {
        setSending(false);
      }

      const dropAllTemp = Boolean(opts?.stopped || opts?.superseded);
      setMessages((prev) => {
        if (dropAllTemp) {
          return prev.filter((m) => !(m.id < 0 && (m._streaming || tempIdsToDrop.has(m.id))));
        }
        return prev
          .filter(
            (m) =>
              !(
                m.id < 0 &&
                m._streaming &&
                !m.content &&
                !(m.thought_content && m.thought_content.trim())
              ),
          )
          .map((m) => (m._streaming ? { ...m, _streaming: false } : m));
      });
    },
    [clearPendingDeltas, flushPendingDeltas],
  );

  const applyWsChatEvent = useCallback(
    (evt: WsMessage) => {
      const inner = unwrapWsPayload(evt);
      const evtRunId = extractEventRunId(evt);
      const evtDraftId = extractEventDraftId(evt);

      switch (evt.type) {
        case 'chat.character_start': {
          if (stoppingRef.current) return;
          const cid = readTrimmedString(evt.character_id ?? inner.character_id);
          if (!cid) return;
          if (evtDraftId && streamDraftsRef.current.isClosed(evtDraftId)) {
            return;
          }
          const fbMeta = extractStreamFallbackMeta(evt, inner);
          const isNewRun = Boolean(
            evtRunId && activeWsRunIdRef.current && evtRunId !== activeWsRunIdRef.current,
          );
          if (isNewRun) {
            // Drop any stale unpersisted streaming placeholders from the superseded run before starting the new run.
            clearPendingDeltas();
            const staleTempIds = streamDraftsRef.current.clearActiveAndMarkClosed();
            if (staleTempIds.size > 0) {
              setMessages((prev) => prev.filter((m) => !staleTempIds.has(m.id)));
            }
          } else if (!fbMeta.replacedDraftId) {
            flushPendingDeltas();
          }
          if (evtRunId) {
            activeWsRunIdRef.current = evtRunId;
          }
          const startedAt = readTrimmedString(evt.started_at ?? inner.started_at) ?? null;
          const startRes = ensureStreamingBubble(cid, {
            draftId: evtDraftId,
            replacedDraftId: fbMeta.replacedDraftId,
            created_at: startedAt,
          });
          if (fbMeta.replacedDraftId && !isNewRun) {
            flushPendingDeltas();
          }
          if (startRes.status === 'ignored_stale') {
            return;
          }
          if (fbMeta.fallbackUsed) {
            notifyModelFallbackOnce({
              draftId: evtDraftId,
              runId: evtRunId,
              cid,
              fallbackUsed: true,
              fallbackToModel: fbMeta.fallbackToModel,
            });
          }
          setSending(true);
          prunePendingAirStatus([cid], { clearGeneric: true });
          break;
        }
        case 'chat.delta': {
          if (stoppingRef.current) return;
          if (evtRunId && activeWsRunIdRef.current && evtRunId !== activeWsRunIdRef.current) {
            return;
          }
          if (evtDraftId && streamDraftsRef.current.isClosed(evtDraftId)) {
            return;
          }
          if (evtRunId && !activeWsRunIdRef.current) {
            activeWsRunIdRef.current = evtRunId;
          }
          const cid = readTrimmedString(evt.character_id ?? inner.character_id);
          const rawDelta = evt.delta ?? inner.delta ?? evt.text ?? inner.text;
          const delta = typeof rawDelta === 'string' ? rawDelta : '';
          if (!cid || !delta) return;
          const kindRaw = readTrimmedString(evt.kind ?? inner.kind);
          const kind: 'thought' | 'content' = kindRaw === 'thought' ? 'thought' : 'content';
          const deltaSeq = readOptionalFiniteNumber(evt.delta_seq ?? inner.delta_seq);
          if (applyStreamDelta(cid, kind, delta, deltaSeq, evtDraftId)) {
            setSending(true);
          }
          break;
        }
        case 'chat.character_done': {
          const cid = readTrimmedString(evt.character_id ?? inner.character_id);
          const silent = Boolean(evt.silent ?? inner.silent);
          const isStaleRun = Boolean(
            evtRunId && activeWsRunIdRef.current && evtRunId !== activeWsRunIdRef.current,
          );
          if (isStaleRun && silent) {
            if (evtDraftId) {
              streamDraftsRef.current.markClosed(evtDraftId);
            }
            return;
          }
          applyCharacterDone(evt, cid, silent, {
            skipStreamCleanup: isStaleRun,
            draftId: evtDraftId,
          });
          break;
        }
        case 'chat.relay_deciding': {
          if (stoppingRef.current) return;
          if (evtRunId && activeWsRunIdRef.current && evtRunId !== activeWsRunIdRef.current) {
            return;
          }
          if (evtRunId && !activeWsRunIdRef.current) {
            activeWsRunIdRef.current = evtRunId;
          }
          setSending(true);
          setAirStatus((prev) =>
            applyAirTypingSseStep(
              prev,
              {
                type: 'relay_deciding',
                hasActiveDrafts: streamDraftsRef.current.hasActiveDrafts(),
              },
              charMapRef.current,
              modeRef.current,
            ),
          );
          break;
        }
        case 'message.new': {
          applyPersistedMessageNew(evt);
          break;
        }
        case 'chat.error': {
          if (evtRunId && activeWsRunIdRef.current && evtRunId !== activeWsRunIdRef.current) {
            return;
          }
          const cid = readTrimmedString(evt.character_id ?? inner.character_id);
          const code = readTrimmedString(evt.code ?? inner.code) ?? 'CHAT_STREAM_ERROR';
          const message = readTrimmedString(evt.message ?? inner.message) ?? '模型回复失败';
          applyStreamError({ cid, draftId: evtDraftId, code, message });
          break;
        }
        case 'chat.done': {
          if (evtRunId) {
            if (completedWsRunIdsRef.current.size >= 32) {
              completedWsRunIdsRef.current.clear();
            }
            completedWsRunIdsRef.current.add(evtRunId);
          }
          if (evtRunId && activeWsRunIdRef.current && evtRunId !== activeWsRunIdRef.current) {
            return;
          }
          const stopped = Boolean(evt.stopped ?? inner.stopped);
          const superseded = Boolean(evt.superseded ?? inner.superseded);
          applyStreamDone({ stopped, superseded, clearSending: true });
          if (modeRef.current === 'phone' && !stopped && !superseded) {
            const { maxSeq, maxCharSeq } = getMaxTimelineSeq(messagesRef.current);
            const hasUnseqCharReply = pendingUnseqPhoneCharReplyRef.current;
            syncPhoneReadReceipt(activeRoomKeyRef.current, {
              seq: hasUnseqCharReply ? undefined : maxSeq > 0 ? maxSeq : undefined,
              maxCharSeq,
              newCharacterActivity: hasUnseqCharReply,
              forceWithoutSeq: hasUnseqCharReply,
            });
          }
          break;
        }
        default:
          break;
      }
    },
    [
      applyCharacterDone,
      applyPersistedMessageNew,
      applyStreamDelta,
      applyStreamDone,
      applyStreamError,
      clearPendingDeltas,
      ensureStreamingBubble,
      flushPendingDeltas,
      notifyModelFallbackOnce,
      syncPhoneReadReceipt,
      prunePendingAirStatus,
    ],
  );

  const applyWsChatEventRef = useRef(applyWsChatEvent);
  applyWsChatEventRef.current = applyWsChatEvent;

  const reconcilePendingSendForRoom = useCallback(
    (targetRoomKey: string) => {
      if (!targetRoomKey || activeRoomKeyRef.current !== targetRoomKey) return;
      const pending = loadPendingSendDraft(targetRoomKey);
      if (!pending) {
        setRecoverableDraftState({ roomKey: targetRoomKey, draft: null });
        return;
      }
      if (pending.status === 'inflight' && inFlightSendAttemptIds.has(pending.attemptId)) {
        setRecoverableDraftState({ roomKey: targetRoomKey, draft: null });
        return;
      }
      const currentDraft = composerHandleRef.current?.getText() ?? loadChatDraft(targetRoomKey);
      if (pending.status === 'failed' && !currentDraft) {
        composerHandleRef.current?.setText(pending.text);
        clearPendingSendDraft(targetRoomKey, pending.attemptId);
        setRecoverableDraftState({ roomKey: targetRoomKey, draft: null });
        pushToast({ type: 'info', message: '上一条未发出的消息已自动恢复到输入框' });
        return;
      }
      setRecoverableDraftState({ roomKey: targetRoomKey, draft: pending });
    },
    [pushToast],
  );

  // Restore any failed/unconfirmed pending-send draft when entering a room or when an async failure settles
  useEffect(() => {
    reconcilePendingSendForRoom(roomKey);
    if (typeof window === 'undefined') return;
    const handlePendingUpdated = (evt: Event) => {
      const detail = (evt as CustomEvent<{ roomKey?: string }>).detail;
      if (detail?.roomKey === roomKey) {
        reconcilePendingSendForRoom(roomKey);
      }
    };
    window.addEventListener(PENDING_SEND_UPDATED_EVENT, handlePendingUpdated);
    return () => {
      window.removeEventListener(PENDING_SEND_UPDATED_EVENT, handlePendingUpdated);
    };
  }, [roomKey, reconcilePendingSendForRoom]);

  // Prefill @mention (2-person room shortcut) or ?draft= (SchedulePage "约她一起" shortcut)
  const mentionParam = searchParams.get('mention');
  const draftParam = searchParams.get('draft');
  const highlightMsgParam = parsePositiveInt(searchParams.get('highlight_msg'));
  highlightMsgParamRef.current = highlightMsgParam;

  useEffect(() => {
    if (!mentionParam && !draftParam) {
      appliedPrefillKeyRef.current = null;
      return;
    }
    const prefillKey = `${roomKey}|${mentionParam ?? ''}|${draftParam ?? ''}`;
    if (appliedPrefillKeyRef.current === prefillKey) return;
    appliedPrefillKeyRef.current = prefillKey;
    const textToFill = draftParam?.trim()
      ? draftParam
      : mentionParam
        ? `@${mentionParam} `
        : '';
    if (!textToFill) return;
    composerHandleRef.current?.setText((prev) => (prev ? prev : textToFill));
  }, [roomKey, mentionParam, draftParam]);

  // Silently merge latest timeline & active background drafts (used by WS onReconnect & visibilitychange)
  const syncLatestRoomStateSilent = useCallback(
    async (targetRoomKey: string, opts?: { bypassThrottle?: boolean }) => {
      if (hasActiveSseRef.current || activeRoomKeyRef.current !== targetRoomKey) return;
      if (useAppStore.getState().authStatus !== 'authenticated') return;
      const now = Date.now();
      if (!opts?.bypassThrottle && now - lastSilentSyncAtRef.current < 1500) return;
      lastSilentSyncAtRef.current = now;

      try {
        const [latestList, activeRes] = await Promise.all([
          api.getTimeline({
            room_key: targetRoomKey,
            channel: modeRef.current,
            character_id: modeRef.current === 'phone' && !isGroup ? target : undefined,
            limit: TIMELINE_PAGE_SIZE,
          }),
          api.getActiveChatGenerations(targetRoomKey).catch(() => null),
        ]);
        if (activeRoomKeyRef.current !== targetRoomKey || hasActiveSseRef.current) return;

        const persistedNow = latestList.filter((m) => !m.recalled_at);
        for (const m of persistedNow) {
          if (m.id > 0) {
            persistedCharMsgIdsRef.current.add(m.id);
          }
        }

        if (activeRes !== null) {
          const reconciled = streamDraftsRef.current.reconcileActiveSnapshot(
            activeRes,
            persistedNow,
            {
              prevRunId: activeWsRunIdRef.current,
              allocateTempId: () => tempIdCounter.current--,
            },
          );
          if (
            !streamDraftsRef.current.hasPendingDeltas() &&
            deltaRafIdRef.current !== null &&
            typeof window !== 'undefined'
          ) {
            window.cancelAnimationFrame(deltaRafIdRef.current);
            deltaRafIdRef.current = null;
          }

          const activeIds = Array.from(streamDraftsRef.current.getActiveCharacterIds());
          const effectiveKeepSending =
            reconciled.shouldKeepSending || hasActiveSnapshotPendingWork(activeRes, activeIds);
          activeWsRunIdRef.current = effectiveKeepSending
            ? (reconciled.runId ?? activeRes.run_id ?? activeWsRunIdRef.current)
            : null;
          setMessages((prev) => {
            const merged = mergeTimelineById(prev, latestList, {
              preserveLocalAudio: true,
              bookmarkedIds: bookmarkedIdsSetRef.current,
            });
            return applyActiveSnapshotToTimeline(merged, reconciled, (draft, record) =>
              buildStreamingDraftStub(record.characterId, record.tempId, {
                draftId: record.draftId,
                content: draft.content ?? '',
                thought_content: draft.thought_content ?? '',
                created_at: draft.started_at ?? null,
                roomKey: targetRoomKey,
              }),
            );
          });

          if (effectiveKeepSending) {
            setSending(true);
            setAirStatus((prev) =>
              resolveAirTypingStatusFromSnapshot({
                snapshot: activeRes,
                shouldKeepSending: true,
                activeStreamingCharIds: activeIds,
                prevAirStatus: prev,
                charMap: charMapRef.current,
                mode: modeRef.current,
                isHydration: false,
              }),
            );
          } else {
            setSending(false);
            setAirStatus(null);
          }
        } else {
          setMessages((prev) =>
            mergeTimelineById(prev, latestList, {
              preserveLocalAudio: true,
              bookmarkedIds: bookmarkedIdsSetRef.current,
            }),
          );
        }

        if (modeRef.current === 'phone') {
          const { maxSeq, maxCharSeq } = getMaxTimelineSeq(latestList);
          syncPhoneReadReceipt(targetRoomKey, {
            seq: maxSeq > 0 ? maxSeq : undefined,
            maxCharSeq,
          });
        }
      } catch (err) {
        console.warn('[ChatRoomPage] silent room sync failed:', err);
      }
    },
    [buildStreamingDraftStub, isGroup, syncPhoneReadReceipt, target],
  );

  // Load timeline + active background generation snapshot + bookmarks concurrently, subscribe to WS chat.* resume,
  // and safely detach (NEVER stop backend generation) on unmount or roomKey switch.
  useEffect(() => {
    let cancelled = false;
    let hydrated = false;
    const bufferedWsEvents: WsMessage[] = [];

    clearRoomStreamTracking({ resetClosedDrafts: true });
    disarmInitialPin();
    cancelPendingSnapRafs();
    cancelPrependAnchorRafs();
    prependAnchorPendingRef.current = false;
    programmaticScrollRef.current = null;
    userScrollIntentUntilRef.current = 0;
    pointerDownInListRef.current = false;
    touchStartYRef.current = null;
    touchMinYRef.current = null;
    lastScrollTopRef.current = 0;
    lastScrollHeightRef.current = 0;
    lastClientHeightRef.current = 0;
    hydratedRoomKeyRef.current = null;
    stoppingRef.current = false;
    pendingUnseqPhoneCharReplyRef.current = false;
    pendingInitialScrollRef.current = true;
    highlightJumpActiveRef.current = Boolean(highlightMsgParamRef.current);
    isNearBottomRef.current = !highlightMsgParamRef.current;
    dragDepthRef.current = 0;
    autoPlayQueueRef.current = [];
    activeAutoPlayMsgIdRef.current = null;
    pendingAudioByMsgIdRef.current.clear();
    persistedCharMsgIdsRef.current.clear();
    activeSendInFlightSessionRef.current = null;
    lastSeenNearBottomMaxIdRef.current = 0;
    roomSearchSeqRef.current += 1;
    roomUploadGenRef.current += 1;
    setPendingAttachmentsState((prev) => {
      prev.items.forEach(revokeAttachmentBlobUrl);
      return { roomKey, items: [] };
    });
    setUploadingState({ roomKey, count: 0 });
    setShowScrollBottomBtn(false);
    setScrolledUpAnchorMaxId(null);
    setHasMoreHistory(false);
    setLoadingOlder(false);
    setSearchOpen(false);
    setHeaderMoreOpen(false);
    setSearchQuery('');
    setSubmittedSearchQuery('');
    setSearchingRoom(false);
    setSearchResults([]);
    setSearchError(null);
    setSearchSubmitted(false);
    setRecallConfirmTarget(null);
    setAudioPlaySignalByMsgId({});
    setLoadingTimeline(true);
    setSending(false);
    setSubmittingSend(false);
    setAirStatus(null);
    setRecentlyWokenCharIds({});
    setStreamError(null);
    setUploadError(null);
    setAsleepNotices([]);
    wakingInPersonRef.current = false;
    setWakingInPerson(false);
    setWakeError(null);
    completedWsRunIdsRef.current.clear();
    setCuratedBadges([]);
    clearScheduleBannerTimers();
    scheduleBannerHoverRef.current = false;
    scheduleBannerFocusRef.current = false;
    setScheduleBannerPaused(false);
    setScheduleBannerFading(false);
    setScheduleBanner(null);
    setDirectedSceneBanner(null);
    setReplyTarget(null);
    setHighlightedMessageId(null);
    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current);
      highlightTimerRef.current = null;
    }
    msgRowRefs.current.clear();
    generatingImageIdsRef.current.clear();
    lastImageFailToastByMsgRef.current.clear();
    setGeneratingImageByMsgId({});

    const unsubscribeChatWs = townWs.subscribeTypes(
      [
        'chat.character_start',
        'chat.delta',
        'chat.character_done',
        'chat.relay_deciding',
        'message.new',
        'chat.error',
        'chat.done',
      ],
      (evt) => {
        if (cancelled) return;
        const evtRoomKey = extractEventRoomKey(evt);
        if (evtRoomKey !== roomKey) return;
        // When this page owns an active foreground SSE reader, SSE drives streaming updates
        // directly so WS never double-appends deltas.
        if (hasActiveSseRef.current) return;

        if (!hydrated) {
          bufferedWsEvents.push(evt);
          return;
        }
        applyWsChatEventRef.current(evt);
      },
    );

    const hydrateRoom = async () => {
      try {
        const [list, activeRes, bookmarksRes] = await Promise.all([
          api.getTimeline({
            room_key: roomKey,
            channel: mode,
            character_id: mode === 'phone' && !isGroup ? target : undefined,
            limit: TIMELINE_PAGE_SIZE,
          }),
          api.getActiveChatGenerations(roomKey).catch((err) => {
            console.warn('[ChatRoomPage] getActiveChatGenerations failed:', err);
            return null;
          }),
          api.getBookmarks({ limit: 100 }).catch(() => null),
        ]);
        if (cancelled) return;

        const nextBookmarkSet = new Set<number>();
        const nextBookmarkMap: Record<number, boolean> = {};
        if (bookmarksRes?.items) {
          for (const bm of bookmarksRes.items) {
            if (bm.message_id > 0) {
              nextBookmarkSet.add(bm.message_id);
              nextBookmarkMap[bm.message_id] = true;
            }
          }
        }
        for (const m of list) {
          if (m.bookmarked && m.id > 0) {
            nextBookmarkSet.add(m.id);
            nextBookmarkMap[m.id] = true;
          }
        }
        bookmarkedIdsSetRef.current = nextBookmarkSet;
        setBookmarkedIds(nextBookmarkMap);

        setHasMoreHistory(list.length >= TIMELINE_PAGE_SIZE);

        const persisted = list
          .filter((m) => !m.recalled_at)
          .map((m) =>
            nextBookmarkSet.has(m.id) && !m.bookmarked ? { ...m, bookmarked: true } : m,
          );
        // Pre-populate persisted IDs BEFORE replaying buffered WS events so delayed
        // `chat.character_done` / `message.new` frames for already-persisted bubbles
        // never misclassify as brand-new and delete an active newer streaming bubble.
        for (const m of persisted) {
          if (m.id > 0) {
            persistedCharMsgIdsRef.current.add(m.id);
          }
        }

        const restoredDrafts: TimelineMessage[] = [];

        if (!hasActiveSseRef.current && activeRes?.active) {
          const reconciled = streamDraftsRef.current.reconcileActiveSnapshot(
            activeRes,
            persisted,
            {
              prevRunId: null,
              allocateTempId: () => tempIdCounter.current--,
            },
          );
          for (const { draft, record } of reconciled.addedDrafts) {
            restoredDrafts.push(
              buildStreamingDraftStub(record.characterId, record.tempId, {
                draftId: record.draftId,
                content: draft.content ?? '',
                thought_content: draft.thought_content ?? '',
                created_at: draft.started_at ?? null,
                channel: mode,
                roomKey,
              }),
            );
          }
          const activeIds = Array.from(streamDraftsRef.current.getActiveCharacterIds());
          const effectiveKeepSending =
            reconciled.shouldKeepSending || hasActiveSnapshotPendingWork(activeRes, activeIds);
          activeWsRunIdRef.current = effectiveKeepSending
            ? (reconciled.runId ?? activeRes.run_id ?? null)
            : null;
          if (effectiveKeepSending) {
            setSending(true);
            setAirStatus(
              resolveAirTypingStatusFromSnapshot({
                snapshot: activeRes,
                shouldKeepSending: true,
                activeStreamingCharIds: activeIds,
                prevAirStatus: null,
                charMap: charMapRef.current,
                mode,
                isHydration: true,
              }),
            );
          }
        }

        const initialMessages =
          restoredDrafts.length > 0 ? [...persisted, ...restoredDrafts] : persisted;

        setMessages((prev) => {
          if (!hasActiveSseRef.current) {
            return initialMessages;
          }
          // Preserve in-flight optimistic/streaming bubbles if user sent a message before hydration settled
          const inflight = prev.filter((m) => (m._streaming || m._pending) && m.id < 0);
          return inflight.length > 0 ? [...persisted, ...inflight] : persisted;
        });

        hydrated = true;
        if (!hasActiveSseRef.current && bufferedWsEvents.length > 0) {
          const toReplay = bufferedWsEvents.splice(0, bufferedWsEvents.length);
          markPreSnapshotClosedDrafts(
            streamDraftsRef.current,
            toReplay,
            persistedCharMsgIdsRef.current,
            activeRes,
          );
          for (const evt of toReplay) {
            applyWsChatEventRef.current(evt);
          }
        } else {
          bufferedWsEvents.length = 0;
        }

        if (mode === 'phone') {
          const { maxSeq, maxCharSeq } = getMaxTimelineSeq(persisted);
          syncPhoneReadReceipt(roomKey, {
            seq: maxSeq > 0 ? maxSeq : undefined,
            maxCharSeq,
          });
        }
      } catch (err) {
        if (!cancelled) {
          hydrated = true;
          bufferedWsEvents.length = 0;
          pushApiError(err, '加载聊天记录失败');
        }
      } finally {
        if (!cancelled) {
          hydratedRoomKeyRef.current = roomKey;
          setLoadingTimeline(false);
        }
      }
    };

    void hydrateRoom();

    return () => {
      cancelled = true;
      roomUploadGenRef.current += 1;
      unsubscribeChatWs();
      // Detach foreground SSE reader cleanly WITHOUT calling api.stopChatGeneration:
      // backend generation is decoupled and keeps running to DB persistence!
      // Only abort the client SSE reader once user_saved has been confirmed so an in-flight
      // send can still clear or preserve its pending-send draft accurately.
      const session = activeSseSessionRef.current;
      if (session) {
        session.detached = true;
        activeSseSessionRef.current = null;
        hasActiveSseRef.current = false;
        if (session.serverAccepted && session.userSaved) {
          session.controller.abort();
        }
      }
      clearRoomStreamTracking({ resetClosedDrafts: true });
    };
  }, [
    roomKey,
    mode,
    isGroup,
    target,
    buildStreamingDraftStub,
    pushApiError,
    clearRoomStreamTracking,
    clearScheduleBannerTimers,
    syncPhoneReadReceipt,
    disarmInitialPin,
    cancelPendingSnapRafs,
    cancelPrependAnchorRafs,
  ]);

  // Silent catch-up on WS reconnect, returning to foreground, & same-path native deep-link tap
  useEffect(() => {
    const unsubReconnect = townWs.onReconnect(() => {
      void syncLatestRoomStateSilent(roomKey);
    });
    const handleVisibility = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'visible') {
        void syncLatestRoomStateSilent(roomKey);
      }
    };
    const handleDeepLinkRefresh = () => {
      if (
        !loadingTimelineRef.current &&
        shouldArmInitialBottomPin({
          hasHighlightMsg: Boolean(highlightMsgParamRef.current),
          messageCount: messagesRef.current.length,
        })
      ) {
        armInitialBottomPinAndSnap();
      }
      void syncLatestRoomStateSilent(roomKey);
    };
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibility);
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('rptown:deeplink-refresh', handleDeepLinkRefresh);
    }
    return () => {
      unsubReconnect();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibility);
      }
      if (typeof window !== 'undefined') {
        window.removeEventListener('rptown:deeplink-refresh', handleDeepLinkRefresh);
      }
    };
  }, [roomKey, syncLatestRoomStateSilent, armInitialBottomPinAndSnap]);

  // Re-arm initial bottom pin when explicitly re-entering the SAME route (e.g. from phone list / map / toast)
  useEffect(() => {
    const isSameRoomReentry =
      prevRoomKeyForLocationRef.current === roomKey &&
      prevLocationKeyRef.current !== location.key;
    prevRoomKeyForLocationRef.current = roomKey;
    prevLocationKeyRef.current = location.key;
    if (!isSameRoomReentry) return;

    highlightJumpActiveRef.current = Boolean(highlightMsgParam);
    if (loadingTimelineRef.current) {
      pendingInitialScrollRef.current = true;
      return;
    }
    if (
      shouldArmInitialBottomPin({
        hasHighlightMsg: Boolean(highlightMsgParam),
        messageCount: messagesRef.current.length,
      })
    ) {
      armInitialBottomPinAndSnap();
    } else {
      disarmInitialPin();
      if (highlightMsgParam) {
        isNearBottomRef.current = false;
      }
    }
  }, [
    location.key,
    roomKey,
    highlightMsgParam,
    armInitialBottomPinAndSnap,
    disarmInitialPin,
  ]);

  const recordMemoryCurated = useCallback(
    (raw: Record<string, unknown>, fallbackAnchorId?: number | null) => {
      const parsed = extractMemoryCuratedPayload(raw);
      if (!parsed) return;

      const currentMsgs = messagesRef.current;
      const matchesMessageId =
        parsed.message_id !== null && currentMsgs.some((m) => m.id === parsed.message_id);

      if (parsed.room_key && parsed.room_key !== roomKey) {
        return;
      }
      if (parsed.character_id && !matchesMessageId && visibleCharIds.length > 0) {
        const isRelevantChar =
          visibleCharIds.includes(parsed.character_id) ||
          currentMsgs.some(
            (m) => m.sender_type === 'character' && m.sender_id === parsed.character_id,
          );
        if (!isRelevantChar) return;
      }

      let anchorId: number | null = parsed.message_id;
      if (anchorId === null && fallbackAnchorId !== undefined && fallbackAnchorId !== null) {
        anchorId = fallbackAnchorId;
      }
      if (anchorId === null && currentMsgs.length > 0) {
        const charMatch = parsed.character_id
          ? currentMsgs.findLast(
              (m) => m.sender_type === 'character' && m.sender_id === parsed.character_id,
            )
          : undefined;
        anchorId = charMatch?.id ?? currentMsgs[currentMsgs.length - 1].id;
      }

      setCuratedBadges((prev) => {
        const idx = prev.findIndex((b) => b.mutation_id === parsed.mutation_id);
        if (idx >= 0) {
          const existing = prev[idx];
          const updated: CuratedBadgeItem = {
            ...existing,
            summary: parsed.summary || existing.summary,
            character_id: parsed.character_id ?? existing.character_id,
            message_id: parsed.message_id ?? existing.message_id,
            action: parsed.action ?? existing.action,
            anchor_msg_id: parsed.message_id ?? existing.anchor_msg_id ?? anchorId,
          };
          const next = prev.slice();
          next[idx] = updated;
          return next;
        }
        return [
          ...prev,
          {
            mutation_id: parsed.mutation_id,
            summary: parsed.summary,
            character_id: parsed.character_id,
            message_id: parsed.message_id,
            action: parsed.action,
            undone: false,
            undoing: false,
            anchor_msg_id: anchorId,
          },
        ];
      });
    },
    [roomKey, visibleCharIds],
  );

  // Listen for real-time memory.curated events over WebSocket
  useEffect(() => {
    return townWs.subscribeTypes(['memory.curated'], (msg) => {
      recordMemoryCurated(msg);
    });
  }, [recordMemoryCurated]);

  const clearJointMoveNavTimer = useCallback(() => {
    if (jointMoveNavTimerRef.current !== null && typeof window !== 'undefined') {
      window.clearTimeout(jointMoveNavTimerRef.current);
      jointMoveNavTimerRef.current = null;
    }
  }, []);

  // Reset pending joint-move transition on room/mode/world change or unmount (prevents stale navigation)
  useEffect(() => {
    clearJointMoveNavTimer();
    pendingJointMoveRef.current = null;
    setPendingJointMove(null);
    return clearJointMoveNavTimer;
  }, [mode, roomId, activeWorldId, clearJointMoveNavTimer]);

  // Listen for 1A joint_move `user.moved` events so in-person shared room moves transition smoothly
  useEffect(() => {
    return townWs.subscribeTypes(['user.moved'], (msg) => {
      const inner = unwrapWsPayload(msg);
      const evtWorldId = readTrimmedString(msg.world_id ?? inner.world_id);
      if (evtWorldId && activeWorldIdRef.current && evtWorldId !== activeWorldIdRef.current) {
        return;
      }

      const source = readTrimmedString(msg.source ?? inner.source);
      const toRoomId = readTrimmedString(
        msg.to_room_id ?? inner.to_room_id ?? msg.user_room_id ?? inner.user_room_id,
      );
      if (source !== 'joint_move') {
        if (
          pendingJointMoveRef.current &&
          toRoomId &&
          toRoomId !== pendingJointMoveRef.current.toRoomId
        ) {
          clearJointMoveNavTimer();
          pendingJointMoveRef.current = null;
          setPendingJointMove(null);
        }
        return;
      }

      const currentRoomId = roomIdRef.current;
      const fromRoomId = readTrimmedString(msg.from_room_id ?? inner.from_room_id);
      if (
        modeRef.current !== 'in_person' ||
        !currentRoomId ||
        fromRoomId !== currentRoomId ||
        !toRoomId ||
        toRoomId === currentRoomId
      ) {
        return;
      }

      const resolvedNames: string[] = [];
      const rawNames = msg.companion_names ?? inner.companion_names;
      if (Array.isArray(rawNames)) {
        for (const item of rawNames) {
          const name = readTrimmedString(item);
          if (name && !resolvedNames.includes(name)) {
            resolvedNames.push(name);
          }
        }
      }
      if (resolvedNames.length === 0) {
        const rawIds = msg.companion_char_ids ?? inner.companion_char_ids;
        if (Array.isArray(rawIds)) {
          for (const item of rawIds) {
            const cid = readTrimmedString(item);
            const name = cid ? charMapRef.current.get(cid)?.name?.trim() : undefined;
            if (name && !resolvedNames.includes(name)) {
              resolvedNames.push(name);
            }
          }
        }
      }

      const roomObj =
        msg.room && typeof msg.room === 'object' && !Array.isArray(msg.room)
          ? (msg.room as Record<string, unknown>)
          : inner.room && typeof inner.room === 'object' && !Array.isArray(inner.room)
            ? (inner.room as Record<string, unknown>)
            : null;
      const toRoomName =
        readTrimmedString(roomObj?.name) ??
        readTrimmedString(msg.to_room_name ?? inner.to_room_name) ??
        findRoomMeta(placesRef.current, toRoomId)?.room.name ??
        toRoomId;

      setPendingJointMove((prev) => {
        let mergedLabel = resolvedNames.join('、');
        if (
          prev &&
          prev.fromRoomId === fromRoomId &&
          prev.toRoomId === toRoomId &&
          prev.companionLabel
        ) {
          const existingNames = prev.companionLabel.split('、').filter(Boolean);
          for (const name of resolvedNames) {
            if (!existingNames.includes(name)) existingNames.push(name);
          }
          mergedLabel = existingNames.join('、');
        }
        const next: PendingJointMoveState = {
          fromRoomId,
          toRoomId,
          toRoomName,
          companionLabel: mergedLabel,
        };
        pendingJointMoveRef.current = next;
        return next;
      });
    });
  }, [clearJointMoveNavTimer]);

  // Once streaming finishes (`!sending`), wait 700ms so the user reads the finished bubble,
  // then toast, clear movedNotice, and smoothly navigate into the destination room.
  useEffect(() => {
    clearJointMoveNavTimer();
    if (!pendingJointMove || sending || typeof window === 'undefined') {
      return clearJointMoveNavTimer;
    }
    if (
      mode !== 'in_person' ||
      !roomId ||
      pendingJointMove.fromRoomId !== roomId ||
      pendingJointMove.toRoomId === roomId
    ) {
      pendingJointMoveRef.current = null;
      setPendingJointMove(null);
      return clearJointMoveNavTimer;
    }

    const targetMove = pendingJointMove;
    jointMoveNavTimerRef.current = window.setTimeout(() => {
      jointMoveNavTimerRef.current = null;
      if (
        !mountedRef.current ||
        sendingRef.current ||
        modeRef.current !== 'in_person' ||
        roomIdRef.current !== targetMove.fromRoomId ||
        pendingJointMoveRef.current?.fromRoomId !== targetMove.fromRoomId ||
        pendingJointMoveRef.current?.toRoomId !== targetMove.toRoomId
      ) {
        return;
      }
      const latest = pendingJointMoveRef.current;
      pendingJointMoveRef.current = null;
      setPendingJointMove(null);

      const activeNotice = useAppStore.getState().movedNotice ?? movedNoticeRef.current;
      if (
        activeNotice &&
        (activeNotice.from_room_id === latest.fromRoomId ||
          activeNotice.to_room_id === latest.toRoomId)
      ) {
        setMovedNotice(null);
      }

      pushToast({
        type: 'info',
        message: latest.companionLabel
          ? `已与 ${latest.companionLabel} 一同前往「${latest.toRoomName}」`
          : `已一同前往「${latest.toRoomName}」`,
      });
      navigate(`/room/${encodeURIComponent(latest.toRoomId)}`);
    }, JOINT_MOVE_NAV_DELAY_MS);

    return clearJointMoveNavTimer;
  }, [
    pendingJointMove,
    sending,
    mode,
    roomId,
    clearJointMoveNavTimer,
    navigate,
    pushToast,
    setMovedNotice,
  ]);

  // Listen for real-time schedule.updated events over WebSocket:
  // Display a gentle non-blocking status banner for current room/phone participants
  // and lightly refresh character presence state (throttled to avoid refresh storms).
  useEffect(() => {
    return townWs.subscribeTypes(['schedule.updated'], (msg) => {
      const parsed = extractScheduleUpdatedBannerPayload(
        msg,
        charMapRef.current,
        placesRef.current,
      );
      if (!parsed) return;

      const isCurrentParticipant =
        visibleCharIdsRef.current.includes(parsed.character_id) ||
        (modeRef.current === 'in_person' &&
          Boolean(roomIdRef.current) &&
          movedNoticeRef.current?.character_id === parsed.character_id &&
          movedNoticeRef.current?.from_room_id === roomIdRef.current);

      if (!isCurrentParticipant) return;

      clearScheduleBannerTimers();
      const bannerEl = scheduleBannerElRef.current;
      const stillFocused = Boolean(
        bannerEl &&
          typeof document !== 'undefined' &&
          document.activeElement &&
          bannerEl.contains(document.activeElement),
      );
      const stillHovered = Boolean(bannerEl && scheduleBannerHoverRef.current);
      scheduleBannerFocusRef.current = stillFocused;
      scheduleBannerHoverRef.current = stillHovered;
      setScheduleBannerPaused(stillFocused || stillHovered);
      setScheduleBannerFading(false);
      setScheduleBanner({
        id: ++scheduleBannerSeqRef.current,
        ...parsed,
      });

      const now = Date.now();
      if (now - lastScheduleWorldRefreshAtRef.current >= SCHEDULE_WORLD_REFRESH_THROTTLE_MS) {
        lastScheduleWorldRefreshAtRef.current = now;
        void refreshWorld();
      }
    });
  }, [clearScheduleBannerTimers, refreshWorld]);

  // Auto-dismiss schedule update banner after 15s (paused while hovered/focused, cleaned up on unmount)
  useEffect(() => {
    clearScheduleBannerTimers();
    if (!scheduleBanner || scheduleBannerPaused) {
      return clearScheduleBannerTimers;
    }

    scheduleBannerTimerRef.current = window.setTimeout(() => {
      scheduleBannerTimerRef.current = null;
      const bannerEl = scheduleBannerElRef.current;
      if (
        bannerEl &&
        typeof document !== 'undefined' &&
        document.activeElement &&
        bannerEl.contains(document.activeElement)
      ) {
        scheduleBannerFocusRef.current = true;
        setScheduleBannerPaused(true);
        return;
      }

      const prefersReducedMotion =
        typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;

      if (prefersReducedMotion) {
        setScheduleBanner(null);
        setScheduleBannerFading(false);
        return;
      }

      setScheduleBannerFading(true);
      scheduleBannerFadeTimerRef.current = window.setTimeout(() => {
        scheduleBannerFadeTimerRef.current = null;
        setScheduleBanner(null);
        setScheduleBannerFading(false);
      }, SCHEDULE_BANNER_FADE_MS);
    }, SCHEDULE_BANNER_AUTO_DISMISS_MS);

    return clearScheduleBannerTimers;
  }, [scheduleBanner, scheduleBannerPaused, clearScheduleBannerTimers]);

  // Persist synthesized audio metadata on local message state so subsequent clicks hit cache directly
  const handleAudioAssetReady = useCallback(
    (messageId: number, assetId: string, meta?: AudioAssetReadyMeta) => {
      if (!assetId) return;
      setMessages((prev) => {
        let changed = false;
        const next = prev.map((m) => {
          if (m.id !== messageId) return m;
          const nextDurationMs =
            meta?.durationMs !== undefined ? meta.durationMs : (m.audio_duration_ms ?? null);
          const nextUsedDefault =
            meta?.usedDefaultVoice !== undefined
              ? Boolean(meta.usedDefaultVoice)
              : m.audio_used_default_voice;
          if (
            m.audio_asset_id === assetId &&
            m.audio_duration_ms === nextDurationMs &&
            m.audio_used_default_voice === nextUsedDefault &&
            !m.audio_generating &&
            !m.audio_error
          ) {
            return m;
          }
          changed = true;
          return {
            ...m,
            audio_asset_id: assetId,
            audio_duration_ms: nextDurationMs,
            audio_used_default_voice: nextUsedDefault,
            audio_generating: false,
            audio_error: null,
          };
        });
        return changed ? next : prev;
      });
    },
    [],
  );

  // Real-time WebSocket sync for TTS lifecycle (`message.audio_generating` / `message.audio_ready` / `message.audio_failed`) + sequential autoplay queue
  useEffect(() => {
    return townWs.subscribeTypes(
      ['message.audio_generating', 'message.audio_ready', 'message.audio_failed'],
      (evt) => {
        const inner = unwrapWsPayload(evt);
        const msgId = parsePositiveInt(evt.message_id ?? inner.message_id);
        if (!msgId) return;

        const evtRoomKey = extractEventRoomKey(evt);
        if (evtRoomKey) {
          if (evtRoomKey !== activeRoomKeyRef.current) return;
        } else if (!messagesRef.current.some((m) => m.id === msgId)) {
          return;
        }

        const scrollIfTail = () => scrollTailMessageIntoView(msgId);

        const existsNow = messagesRef.current.some((m) => m.id === msgId);

        if (evt.type === 'message.audio_generating') {
          const targetSec = readOptionalFiniteNumber(evt.target_sec ?? inner.target_sec);
          if (existsNow) {
            setMessages((prev) => {
              let changed = false;
              const next = prev.map((m) => {
                if (m.id !== msgId || m.audio_asset_id) return m;
                const nextTargetSec = targetSec ?? m.audio_target_sec ?? null;
                if (m.audio_generating && m.audio_target_sec === nextTargetSec && !m.audio_error) {
                  return m;
                }
                changed = true;
                return {
                  ...m,
                  audio_generating: true,
                  audio_target_sec: nextTargetSec,
                  audio_error: null,
                };
              });
              return changed ? next : prev;
            });
            scrollIfTail();
          } else {
            const existingPatch = pendingAudioByMsgIdRef.current.get(msgId);
            if (!existingPatch?.audio_asset_id) {
              pendingAudioByMsgIdRef.current.set(msgId, {
                audio_generating: true,
                audio_target_sec: targetSec ?? null,
                audio_error: null,
              });
            }
          }
          return;
        }

        if (evt.type === 'message.audio_ready') {
          const assetId = readTrimmedString(
            evt.audio_asset_id ?? inner.audio_asset_id ?? evt.asset_id ?? inner.asset_id,
          );
          if (!assetId) return;
          const durationMs = readOptionalFiniteNumber(evt.duration_ms ?? inner.duration_ms);
          const usedDefaultVoice = Boolean(evt.used_default_voice ?? inner.used_default_voice);

          if (existsNow) {
            handleAudioAssetReady(msgId, assetId, {
              durationMs: durationMs ?? null,
              usedDefaultVoice,
            });
            enqueueAutoPlayMessage(msgId);
            scrollIfTail();
          } else {
            pendingAudioByMsgIdRef.current.set(msgId, {
              audio_asset_id: assetId,
              audio_duration_ms: durationMs ?? null,
              audio_used_default_voice: usedDefaultVoice,
              audio_generating: false,
              audio_error: null,
            });
          }
          return;
        }

        if (evt.type === 'message.audio_failed') {
          const errorMsg = extractAudioFailedMessage(evt);
          if (existsNow) {
            setMessages((prev) => {
              let changed = false;
              const next = prev.map((m) => {
                if (m.id !== msgId || m.audio_asset_id) return m;
                if (!m.audio_generating && m.audio_error === errorMsg) return m;
                changed = true;
                return {
                  ...m,
                  audio_generating: false,
                  audio_error: errorMsg,
                };
              });
              return changed ? next : prev;
            });
          } else {
            const existingPatch = pendingAudioByMsgIdRef.current.get(msgId);
            if (!existingPatch?.audio_asset_id) {
              pendingAudioByMsgIdRef.current.set(msgId, {
                audio_generating: false,
                audio_error: errorMsg,
              });
            }
          }
        }
      },
    );
  }, [enqueueAutoPlayMessage, handleAudioAssetReady, scrollTailMessageIntoView]);

  const clearGeneratingImage = useCallback((messageId: number) => {
    generatingImageIdsRef.current.delete(messageId);
    setGeneratingImageByMsgId((prev) => {
      if (!(messageId in prev)) return prev;
      const next = { ...prev };
      delete next[messageId];
      return next;
    });
  }, []);

  const appendAttachmentToMessage = useCallback(
    (messageId: number, attachment: ChatAttachment) => {
      if (!attachment.id) return;
      setMessages((prev) =>
        prev.map((m) => {
          if (m.id !== messageId) return m;
          const existingIdx = m.attachments.findIndex((a) => a.id === attachment.id);
          if (existingIdx >= 0) {
            const existing = m.attachments[existingIdx];
            const merged: ChatAttachment = { ...existing, ...attachment };
            if (
              existing.url === merged.url &&
              existing.mode === merged.mode &&
              existing.source === merged.source &&
              existing.image_prompt === merged.image_prompt
            ) {
              return m;
            }
            const nextAttachments = m.attachments.slice();
            nextAttachments[existingIdx] = merged;
            return { ...m, attachments: nextAttachments };
          }
          return {
            ...m,
            attachments: [...m.attachments, attachment],
          };
        }),
      );
    },
    [],
  );

  const pushImageGenErrorOnce = useCallback(
    (messageId: number, opts: { code?: string; message: string }) => {
      const now = Date.now();
      const prevAt = lastImageFailToastByMsgRef.current.get(messageId) ?? 0;
      if (now - prevAt < 2500) {
        return;
      }
      lastImageFailToastByMsgRef.current.set(messageId, now);
      pushToast({
        type: 'error',
        code: opts.code,
        message: opts.message,
      });
    },
    [pushToast],
  );

  // Clean up any pending quote-jump highlight timer on unmount
  useEffect(() => {
    return () => {
      if (highlightTimerRef.current !== null) {
        window.clearTimeout(highlightTimerRef.current);
        highlightTimerRef.current = null;
      }
    };
  }, []);

  const applyRecalledIdsToRoomState = useCallback((recalledIds: Set<number>) => {
    if (recalledIds.size === 0) return;
    for (const id of recalledIds) {
      generatingImageIdsRef.current.delete(id);
      persistedCharMsgIdsRef.current.delete(id);
      msgRowRefs.current.delete(id);
    }
    setGeneratingImageByMsgId((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const id of recalledIds) {
        if (id in next) {
          delete next[id];
          changed = true;
        }
      }
      return changed ? next : prev;
    });
    setMessages((prev) => applyRecalledMessageIds(prev, recalledIds));
    setCuratedBadges((prev) =>
      prev.filter(
        (b) =>
          !(b.message_id && recalledIds.has(b.message_id)) &&
          !(b.anchor_msg_id !== null && recalledIds.has(b.anchor_msg_id)),
      ),
    );
    setReplyTarget((prev) => (prev && recalledIds.has(prev.id) ? null : prev));
    setRecallConfirmTarget((prev) => (prev && recalledIds.has(prev.id) ? null : prev));
    setHighlightedMessageId((prev) => (prev !== null && recalledIds.has(prev) ? null : prev));
  }, []);

  const captureRegenerateOriginals = useCallback(
    (
      session: ActiveSseSession,
      recalledIds: Iterable<number>,
      opts?: { trustedSse?: boolean },
    ) => {
      if (session.replacementSaved) return;
      const effectiveIds = opts?.trustedSse
        ? recalledIds
        : filterRegenerateRelatedRecalledIds(
            recalledIds,
            session.regenerateTargetMsg,
            session.regenerateSnapshotById,
            messagesRef.current,
          );
      const merged = mergeRegenerateOriginalMessages(
        session.regenerateOriginalMsgs,
        effectiveIds,
        session.regenerateSnapshotById,
        messagesRef.current,
      );
      if (merged.length > 0) {
        session.regenerateOriginalMsgs = merged;
      }
    },
    [],
  );

  const restoreRegenerateOriginalsIfNeeded = useCallback(
    (session: ActiveSseSession, opts?: { toastMessage?: string }): boolean => {
      const originals =
        !session.replacementSaved &&
        session.regenerateOriginalMsgs &&
        session.regenerateOriginalMsgs.length > 0
          ? session.regenerateOriginalMsgs
          : null;
      if (!originals) {
        if (opts?.toastMessage && session.restoredByServer && !session.restoreToastShown) {
          session.restoreToastShown = true;
          pushToast({ type: 'info', message: opts.toastMessage });
        }
        return false;
      }
      session.regenerateOriginalMsgs = undefined;
      session.regenerateSnapshotById = undefined;
      for (const orig of originals) {
        if (orig.id > 0) {
          persistedCharMsgIdsRef.current.add(orig.id);
        }
      }
      setMessages((prev) => restoreMessagesInTimeline(prev, originals));
      if (opts?.toastMessage && !session.restoreToastShown) {
        session.restoreToastShown = true;
        pushToast({ type: 'info', message: opts.toastMessage });
      }
      return true;
    },
    [pushToast],
  );

  const applyRestoredMessagesToRoomState = useCallback(
    (
      raw: Record<string, unknown>,
      opts?: { session?: ActiveSseSession | null },
    ): boolean => {
      const parsed = parseRestoredMessagesFromEvent(raw, activeRoomKeyRef.current);
      if (!parsed) return false;
      const { messages: restoredMsgs, messageIds } = parsed;
      const bookmarkedSet = bookmarkedIdsSetRef.current;
      const normalizedRestored = restoredMsgs.map((m) =>
        bookmarkedSet.has(m.id) && m.bookmarked === undefined
          ? { ...m, bookmarked: true }
          : m,
      );

      if (normalizedRestored.length > 0) {
        for (const m of normalizedRestored) {
          if (m.id > 0) {
            persistedCharMsgIdsRef.current.add(m.id);
          }
        }
        setMessages((prev) =>
          restoreMessagesInTimeline(prev, normalizedRestored, { overwriteExisting: true }),
        );
      }

      const targetSession = opts?.session ?? activeSseSessionRef.current;
      const shouldConsumeSession =
        targetSession &&
        targetSession.roomKey === activeRoomKeyRef.current &&
        shouldConsumeRestoredForActiveRegenerate(messageIds, parsed.runId, targetSession);
      if (shouldConsumeSession) {
        if (normalizedRestored.length > 0) {
          targetSession.restoredByServer = true;
          targetSession.regenerateOriginalMsgs = undefined;
          targetSession.regenerateSnapshotById = undefined;
        } else if (messageIds.size > 0 && targetSession.regenerateOriginalMsgs?.length) {
          const fallbackMsgs = targetSession.regenerateOriginalMsgs.filter((m) =>
            messageIds.has(m.id),
          );
          if (fallbackMsgs.length > 0) {
            targetSession.restoredByServer = true;
            targetSession.regenerateOriginalMsgs = undefined;
            targetSession.regenerateSnapshotById = undefined;
            for (const m of fallbackMsgs) {
              if (m.id > 0) {
                persistedCharMsgIdsRef.current.add(m.id);
              }
            }
            setMessages((prev) => restoreMessagesInTimeline(prev, fallbackMsgs));
          }
        }
      }
      return normalizedRestored.length > 0 || messageIds.size > 0;
    },
    [],
  );

  // Real-time WebSocket sync for message recalls (removes recalled rows & degrades quote blocks in-place)
  useEffect(() => {
    return townWs.subscribeTypes(['message.recalled'], (evt) => {
      const inner = unwrapWsPayload(evt);
      const evtRoomKey = extractEventRoomKey(evt);
      if (evtRoomKey && evtRoomKey !== activeRoomKeyRef.current) return;
      const rawIds = evt.recalled_ids ?? inner.recalled_ids;
      if (!Array.isArray(rawIds) || rawIds.length === 0) return;
      const recalledSet = new Set<number>();
      for (const rawId of rawIds) {
        const parsedId = parsePositiveInt(rawId);
        if (parsedId) recalledSet.add(parsedId);
      }
      if (recalledSet.size > 0) {
        const activeSession = activeSseSessionRef.current;
        if (
          activeSession &&
          activeSession.roomKey === activeRoomKeyRef.current &&
          !activeSession.replacementSaved &&
          activeSession.regenerateTargetMsg &&
          (activeSession.regenerateSnapshotById || activeSession.regenerateOriginalMsgs)
        ) {
          captureRegenerateOriginals(activeSession, recalledSet, { trustedSse: false });
        }
        applyRecalledIdsToRoomState(recalledSet);
      }
    });
  }, [applyRecalledIdsToRoomState, captureRegenerateOriginals]);

  // Real-time WebSocket sync for authoritative DB restores (e.g. regenerate failure/stop rollback)
  useEffect(() => {
    return townWs.subscribeTypes(['message.restored'], (evt) => {
      applyRestoredMessagesToRoomState(evt);
    });
  }, [applyRestoredMessagesToRoomState]);

  // Real-time WebSocket sync for per-message scene/selfie image generation
  useEffect(() => {
    return townWs.subscribeTypes(
      ['message.image_generating', 'message.image_ready', 'message.image_failed'],
      (evt) => {
        const inner = unwrapWsPayload(evt);
        const msgId = parsePositiveInt(evt.message_id ?? inner.message_id);
        if (!msgId) return;

        const evtRoomKey = extractEventRoomKey(evt);
        if (evtRoomKey) {
          if (evtRoomKey !== activeRoomKeyRef.current) return;
        } else if (!messagesRef.current.some((m) => m.id === msgId)) {
          return;
        }

        const scrollIfTail = () => scrollTailMessageIntoView(msgId);

        if (evt.type === 'message.image_generating') {
          const imgMode = normalizeChatImageMode(evt.mode ?? inner.mode);
          lastImageFailToastByMsgRef.current.delete(msgId);
          generatingImageIdsRef.current.add(msgId);
          setGeneratingImageByMsgId((prev) =>
            prev[msgId] === imgMode ? prev : { ...prev, [msgId]: imgMode },
          );
          scrollIfTail();
          return;
        }

        if (evt.type === 'message.image_ready') {
          clearGeneratingImage(msgId);
          const rawAtt = evt.attachment ?? inner.attachment;
          const normalized = normalizeChatAttachment(rawAtt);
          if (normalized) {
            const resolvedMode =
              readTrimmedString(evt.mode ?? inner.mode) ?? normalized.mode;
            const finalPrompt =
              readTrimmedString(evt.final_prompt ?? inner.final_prompt) ??
              normalized.image_prompt;
            appendAttachmentToMessage(msgId, {
              ...normalized,
              source: normalized.source ?? 'generated',
              mode: normalized.mode ?? resolvedMode,
              image_prompt: normalized.image_prompt ?? finalPrompt,
            });
            scrollIfTail();
          }
          return;
        }

        if (evt.type === 'message.image_failed') {
          clearGeneratingImage(msgId);
          const errInfo = extractImageFailedError(evt);
          pushImageGenErrorOnce(msgId, errInfo);
        }
      },
    );
  }, [
    appendAttachmentToMessage,
    clearGeneratingImage,
    pushImageGenErrorOnce,
    scrollTailMessageIntoView,
  ]);

  // Register active phone room (`phone:dm:<charId>` and `phone:group`) with proactiveBridge so
  // incoming messages on the currently open channel suppress toasts/unread increments, and sync
  // live proactive.push timeline updates + persisted read receipts to backend.
  useEffect(() => {
    const isValidPhoneRoom = mode === 'phone' && (isGroup || Boolean(target));
    const canonicalKey = isValidPhoneRoom ? normalizePhoneRoomKey(roomKey) : '';
    const unregisterPhoneRoom = canonicalKey ? registerActivePhoneRoom(canonicalKey) : null;

    let cancelled = false;
    const unsubscribe = townWs.subscribeTypes(['proactive.push'], (msg) => {
      if (!isValidPhoneRoom || !canonicalKey) return;
      const parsed = extractProactivePushPayload(msg);
      if (!parsed || isTestOnlyProactivePush(parsed)) return;
      if (normalizePhoneRoomKey(parsed.room_key) !== canonicalKey) return;

      const reqSeq = ++proactiveRefreshSeqRef.current;
      void (async () => {
        try {
          const refreshed = await api.getTimeline({
            room_key: roomKey,
            channel: 'phone',
            character_id: !isGroup ? target : undefined,
            limit: TIMELINE_PAGE_SIZE,
          });
          if (cancelled || reqSeq !== proactiveRefreshSeqRef.current) return;
          setMessages((prev) =>
            mergeTimelineById(prev, refreshed, {
              preserveLocalAudio: true,
              bookmarkedIds: bookmarkedIdsSetRef.current,
            }),
          );
          const { maxSeq, maxCharSeq } = getMaxTimelineSeq(refreshed);
          syncPhoneReadReceipt(roomKey, {
            seq: maxSeq > 0 ? maxSeq : undefined,
            maxCharSeq,
            newCharacterActivity: true,
            forceWithoutSeq: maxSeq <= 0,
          });
        } catch (err) {
          if (!cancelled) {
            pushApiError(err, '刷新新到的主动消息失败');
          }
        }
      })();
    });

    return () => {
      cancelled = true;
      unregisterPhoneRoom?.();
      unsubscribe();
    };
  }, [mode, isGroup, target, roomKey, syncPhoneReadReceipt, pushApiError]);

  // Register active in-person room with proactiveBridge so proactive room encounters / TV video
  // shares arriving in the room currently open on screen do not duplicate in-app toasts.
  useEffect(() => {
    if (mode !== 'in_person' || !roomId) return;
    return registerActiveInPersonRoom(roomId);
  }, [mode, roomId]);

  const handleUndoMemoryCuration = async (mutationId: string) => {
    const existing = curatedBadges.find((b) => b.mutation_id === mutationId);
    if (!existing || existing.undoing || existing.undone) return;

    setCuratedBadges((prev) =>
      prev.map((b) => (b.mutation_id === mutationId ? { ...b, undoing: true } : b)),
    );

    try {
      await api.undoMemoryCuration(mutationId);
      setCuratedBadges((prev) =>
        prev.map((b) =>
          b.mutation_id === mutationId ? { ...b, undoing: false, undone: true } : b,
        ),
      );
      pushToast({ type: 'success', message: '已撤销本次记忆更正' });
    } catch (err) {
      setCuratedBadges((prev) =>
        prev.map((b) => (b.mutation_id === mutationId ? { ...b, undoing: false } : b)),
      );
      pushApiError(err, '撤销记忆更正失败');
    }
  };

  const { badgesByMsgId, orphanBadges } = useMemo(() => {
    const byId = new Map<number, CuratedBadgeItem[]>();
    const orphans: CuratedBadgeItem[] = [];
    const msgIds = new Set(messages.map((m) => m.id));

    for (const badge of curatedBadges) {
      let targetId: number | null = null;
      if (badge.message_id && msgIds.has(badge.message_id)) {
        targetId = badge.message_id;
      } else if (badge.anchor_msg_id !== null && msgIds.has(badge.anchor_msg_id)) {
        targetId = badge.anchor_msg_id;
      } else if (messages.length > 0) {
        const charMatch = badge.character_id
          ? messages.findLast(
              (m) => m.sender_type === 'character' && m.sender_id === badge.character_id,
            )
          : undefined;
        targetId = charMatch?.id ?? messages[messages.length - 1].id;
      }

      if (targetId !== null) {
        const list = byId.get(targetId) ?? [];
        list.push(badge);
        byId.set(targetId, list);
      } else {
        orphans.push(badge);
      }
    }

    return { badgesByMsgId: byId, orphanBadges: orphans };
  }, [curatedBadges, messages]);

  // Keep local clock fresh for room scene time-of-day badge
  useEffect(() => {
    const id = window.setInterval(() => setClockTick((t) => t + 1), 60_000);
    return () => window.clearInterval(id);
  }, []);

  const tz = systemConfig?.system_timezone || 'Asia/Shanghai';
  const clockInfo = useMemo(() => {
    void clockTick;
    return getLocalRoomClockInfo(tz);
  }, [tz, clockTick]);

  const tailHistoryGapLabel = useMemo(() => {
    void clockTick;
    if (loadingTimeline || messages.length === 0) return null;
    const lastMsg = messages[messages.length - 1];
    if (!lastMsg || lastMsg._streaming || lastMsg._pending) return null;
    const lastMs = parseTimestampMs(lastMsg.created_at);
    if (lastMs === null) return null;
    return formatHistoryGapLabel(Date.now() - lastMs);
  }, [loadingTimeline, messages, clockTick]);

  const effectiveTod: TimeOfDay = readEffectiveTodChoice() ?? clockInfo.autoTod;

  // Resolve watercolor room banner using the same /api/map/assets/room_{roomId} convention as PlaceRoomsView
  const roomBannerRawUrl =
    mode === 'in_person'
      ? roomMeta
        ? 'bg_image_url' in roomMeta.room
          ? roomMeta.room.bg_image_url || null
          : roomId
            ? `/api/map/assets/room_${encodeURIComponent(roomId)}`
            : null
        : null
      : null;
  const roomBannerUrl = roomBannerRawUrl ? buildApiUrl(roomBannerRawUrl) : null;
  const showRoomBannerArt = Boolean(roomBannerUrl && !failedBannerUrls[roomBannerUrl]);

  const getEffectiveOutfit = useCallback(
    (char: Character | undefined): CurrentOutfit | null => {
      if (!char) return null;
      if (Object.prototype.hasOwnProperty.call(outfitOverrides, char.id)) {
        return outfitOverrides[char.id] ?? null;
      }
      if (!char.current_outfit) return null;
      return {
        ...char.current_outfit,
        image_url: resolveWardrobeImageUrl(char.current_outfit),
      };
    },
    [outfitOverrides],
  );

  const fetchCharacterOutfit = useCallback(async (charId: string): Promise<void> => {
    if (!charId) return;
    try {
      const res = await wardrobeApi.getCurrentOutfit(charId);
      setOutfitOverrides((prev) => ({ ...prev, [charId]: res.current_outfit }));
      if (res.weather) {
        setTownWeather(res.weather);
      }
      setWeatherLoaded(true);
    } catch (err) {
      console.warn('[ChatRoomPage] getCurrentOutfit failed:', charId, err);
    }
  }, []);

  const loadWardrobeForChar = useCallback(async (charId: string, silent = false): Promise<void> => {
    if (!charId) return;
    const reqSeq = (wardrobeFetchSeqByCharRef.current.get(charId) ?? 0) + 1;
    wardrobeFetchSeqByCharRef.current.set(charId, reqSeq);
    if (!silent) {
      setLoadingWardrobeCharId(charId);
      setWardrobeLoadError(null);
    }
    try {
      const [outfitRes, itemsRes] = await Promise.all([
        wardrobeApi.getCurrentOutfit(charId),
        wardrobeApi.listWardrobeItems(charId),
      ]);
      if (wardrobeFetchSeqByCharRef.current.get(charId) !== reqSeq) return;
      setOutfitOverrides((prev) => ({ ...prev, [charId]: outfitRes.current_outfit }));
      if (outfitRes.weather) {
        setTownWeather(outfitRes.weather);
      }
      setWeatherLoaded(true);
      setWardrobeItemsByChar((prev) => ({ ...prev, [charId]: itemsRes }));
      setWardrobeLoadError(null);
    } catch (err) {
      if (wardrobeFetchSeqByCharRef.current.get(charId) !== reqSeq) return;
      console.warn('[ChatRoomPage] loadWardrobeForChar failed:', charId, err);
      if (!silent) {
        setWardrobeLoadError('衣橱列表加载失败，请重试');
      }
    } finally {
      if (wardrobeFetchSeqByCharRef.current.get(charId) === reqSeq && !silent) {
        setLoadingWardrobeCharId((cur) => (cur === charId ? null : cur));
      }
    }
  }, []);

  const presentCharIdsKey = useMemo(
    () => presentChars.map((c) => c.id).join(','),
    [presentChars],
  );
  const firstEnabledCharId = enabledChars[0]?.id ?? '';

  // Hydrate current outfits for present characters (and town weather even when room is empty)
  useEffect(() => {
    let cancelled = false;
    const reqSeq = ++outfitFetchSeqRef.current;
    const idsToFetch = presentCharIdsKey
      ? presentCharIdsKey.split(',').filter(Boolean)
      : firstEnabledCharId
        ? [firstEnabledCharId]
        : [];
    if (idsToFetch.length === 0) {
      return;
    }

    void (async () => {
      const results = await Promise.allSettled(
        idsToFetch.map(async (cid) => ({
          cid,
          res: await wardrobeApi.getCurrentOutfit(cid),
        })),
      );
      if (cancelled || reqSeq !== outfitFetchSeqRef.current) return;
      const nextOutfits: Record<string, CurrentOutfit | null> = {};
      let latestWeather = '';
      for (const r of results) {
        if (r.status === 'fulfilled') {
          nextOutfits[r.value.cid] = r.value.res.current_outfit;
          if (!latestWeather && r.value.res.weather) {
            latestWeather = r.value.res.weather;
          }
        }
      }
      if (Object.keys(nextOutfits).length > 0) {
        setOutfitOverrides((prev) => ({ ...prev, ...nextOutfits }));
      }
      if (latestWeather) {
        setTownWeather(latestWeather);
      }
      setWeatherLoaded(true);
    })();

    return () => {
      cancelled = true;
    };
  }, [presentCharIdsKey, firstEnabledCharId, roomKey]);

  // Reset room-scoped wardrobe UI & hydrate unresolved Scheme B pending gifts on room entry
  useEffect(() => {
    let cancelled = false;
    setActivePopoverCharId(null);
    setGiftUndoBanners([]);
    setPendingGifts([]);
    setPendingWearNowMap({});
    setBusyPendingGiftId(null);
    setWardrobeLoadError(null);

    void (async () => {
      try {
        const list = await wardrobeApi.listPendingGifts(roomKey);
        if (cancelled) return;
        const active = list.filter((g) => !g.status || g.status === 'pending');
        setPendingGifts(active);
        const wearMap: Record<string, boolean> = {};
        for (const g of active) {
          wearMap[g.id] = Boolean(g.wear_immediately);
        }
        setPendingWearNowMap(wearMap);
      } catch (err) {
        if (!cancelled) {
          console.warn('[ChatRoomPage] listPendingGifts failed:', roomKey, err);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [roomKey]);

  // Real-time WebSocket sync for outfit changes, 3A gift-added undo banners, and Scheme B pending gifts
  useEffect(() => {
    return townWs.subscribeTypes(
      ['outfit.updated', 'wardrobe.updated', 'wardrobe.gift_pending'],
      (msg) => {
        if (msg.type === 'outfit.updated') {
          const meta = extractWardrobeEventMeta(msg);
          if (meta.weather) {
            setTownWeather(meta.weather);
            setWeatherLoaded(true);
          }
          if (meta.characterId) {
            if (meta.currentOutfit) {
              setOutfitOverrides((prev) => ({
                ...prev,
                [meta.characterId!]: meta.currentOutfit,
              }));
            }
            if (
              visibleCharIdsRef.current.includes(meta.characterId) ||
              activePopoverCharIdRef.current === meta.characterId
            ) {
              void fetchCharacterOutfit(meta.characterId);
            }
          } else {
            for (const cid of visibleCharIdsRef.current) {
              void fetchCharacterOutfit(cid);
            }
          }
          return;
        }

        if (msg.type === 'wardrobe.gift_pending') {
          const parsed = extractPendingGiftFromWs(msg);
          if (!parsed) return;
          if (parsed.room_key && parsed.room_key !== activeRoomKeyRef.current) return;
          if (parsed.status && parsed.status !== 'pending') {
            setPendingGifts((prev) => prev.filter((g) => g.id !== parsed.id));
            return;
          }
          setPendingGifts((prev) => {
            const idx = prev.findIndex((g) => g.id === parsed.id);
            if (idx >= 0) {
              const next = prev.slice();
              next[idx] = parsed;
              return next;
            }
            return [...prev, parsed];
          });
          setPendingWearNowMap((prev) =>
            parsed.id in prev ? prev : { ...prev, [parsed.id]: Boolean(parsed.wear_immediately) },
          );
          return;
        }

        if (msg.type === 'wardrobe.updated') {
          const giftAdded = extractWardrobeGiftAddedPayload(msg, charMapRef.current);
          if (giftAdded) {
            const matchesCurrentRoom = giftAdded.room_key
              ? giftAdded.room_key === activeRoomKeyRef.current
              : Boolean(
                  giftAdded.character_id &&
                    visibleCharIdsRef.current.includes(giftAdded.character_id),
                );
            if (matchesCurrentRoom) {
              setGiftUndoBanners((prev) => {
                const idx = prev.findIndex((b) => b.id === giftAdded.id);
                if (idx >= 0) {
                  const next = prev.slice();
                  next[idx] = { ...prev[idx], ...giftAdded, undoing: prev[idx].undoing };
                  return next;
                }
                return [...prev, giftAdded];
              });
            }
          }

          const meta = extractWardrobeEventMeta(msg);
          if (
            meta.itemId &&
            (meta.action === 'gift_undone' ||
              meta.action === 'item_deleted' ||
              meta.action === 'deleted')
          ) {
            setGiftUndoBanners((prev) => prev.filter((b) => b.id !== meta.itemId));
          }
          if (
            meta.pendingId &&
            meta.action &&
            (meta.action.includes('claim') || meta.action.includes('dismiss'))
          ) {
            setPendingGifts((prev) => prev.filter((g) => g.id !== meta.pendingId));
          }
          if (meta.characterId) {
            if (visibleCharIdsRef.current.includes(meta.characterId)) {
              void fetchCharacterOutfit(meta.characterId);
            }
            if (activePopoverCharIdRef.current === meta.characterId) {
              void loadWardrobeForChar(meta.characterId, true);
            }
          }
        }
      },
    );
  }, [fetchCharacterOutfit, loadWardrobeForChar]);

  // Responsive viewport matchMedia listener for TV split/stacked layout
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mql = window.matchMedia('(max-width: 1023px)');
    const handleChange = (ev: MediaQueryListEvent) => {
      setIsMobileViewport(ev.matches);
    };
    setIsMobileViewport(mql.matches);
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', handleChange);
      return () => mql.removeEventListener('change', handleChange);
    }
    mql.addListener(handleChange);
    return () => mql.removeListener(handleChange);
  }, []);

  // Track component mount lifecycle and invalidate in-flight cross-route async ops on unmount
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      tvConfigFetchSeqRef.current += 1;
      watchShareSeqRef.current += 1;
      transitNavSeqRef.current += 1;
    };
  }, []);

  // Invalidate pending watch-share / transit-navigation operations whenever route changes or world switches
  useEffect(() => {
    const nextRouteKey = `${mode}:${roomKey}:${location.pathname}`;
    const prev = prevRouteOrWorldRef.current;
    const routeChanged = prev.routeKey !== nextRouteKey;
    const worldSwitched = prev.worldId !== null && prev.worldId !== activeWorldId;
    prevRouteOrWorldRef.current = {
      routeKey: nextRouteKey,
      worldId: activeWorldId,
    };
    if (!routeChanged && !worldSwitched) return;
    watchShareSeqRef.current += 1;
    transitNavSeqRef.current += 1;
    watchingTvShareRef.current = null;
    setWatchingTvShareMessageId(null);
    movingToTransitRoomRef.current = null;
    setMovingToTransitRoomId(null);
  }, [mode, roomKey, location.pathname, activeWorldId]);

  const refreshTvConfig = useCallback(async (): Promise<TvConfigResponse | null> => {
    if (useAppStore.getState().authStatus !== 'authenticated') {
      return null;
    }
    const fetchSeq = ++tvConfigFetchSeqRef.current;
    try {
      const res = await getTvConfig();
      if (mountedRef.current && tvConfigFetchSeqRef.current === fetchSeq) {
        setTvConfigResp(res);
      }
      return res;
    } catch (err) {
      console.warn('[ChatRoomPage] getTvConfig failed:', err);
      return null;
    }
  }, []);

  // Fetch & maintain authoritative TV config across ALL conversation modes (in_person, phone_dm, phone_group),
  // staying synchronized on world switches, `tv.state_updated`, WS reconnects, and tab resume.
  useEffect(() => {
    const unsubConfig = subscribeTvConfig((next) => {
      if (mountedRef.current && useAppStore.getState().authStatus === 'authenticated') {
        setTvConfigResp(next);
      }
    });
    if (authStatus !== 'authenticated') {
      setTvConfigResp(null);
      return unsubConfig;
    }

    void refreshTvConfig();

    const unsubWs = townWs.subscribeTypes(
      ['tv.state_updated', 'world.switched', 'world.updated'],
      (msg) => {
        if (msg.type === 'world.switched' || msg.type === 'world.updated') {
          void refreshTvConfig();
          return;
        }
        const incoming = extractTvSessionFromWs(msg);
        const cur = tvConfigRespRef.current;
        if (
          !incoming ||
          !incoming.is_open ||
          !cur ||
          !cur.config.enabled ||
          (incoming.room_id && incoming.room_id !== cur.active_room_id) ||
          (incoming.world_id && incoming.world_id !== cur.active_world_id)
        ) {
          void refreshTvConfig();
        }
      },
    );

    const unsubReconnect = townWs.onReconnect(() => {
      void refreshTvConfig();
    });

    const handleVisibility = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'visible') {
        void refreshTvConfig();
      }
    };
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibility);
    }

    return () => {
      unsubConfig();
      unsubWs();
      unsubReconnect();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibility);
      }
    };
  }, [mode, roomKey, authStatus, activeWorldId, refreshTvConfig]);

  // Hydrate TV room session & subscribe to real-time `tv.state_updated` WS events ONLY in active TV room
  useEffect(() => {
    tvPanelUserToggledRef.current = false;
    lastSentTvSubtitleRef.current = null;
    tvOpeningRef.current = false;
    setTvSession(null);
    setTvPanelOpen(false);

    if (!isTvRoom || !roomId || authStatus !== 'authenticated') {
      tvTimeReportRef.current = null;
      return;
    }

    let cancelled = false;
    const expectedRoomId = roomId;
    const expectedWorldId = tvTargetWorldId;
    const fetchStartSeq = tvSessionMutationSeqRef.current;

    const unsubscribeTvWs = townWs.subscribeTypes(['tv.state_updated'], (msg) => {
      if (cancelled) return;
      const incoming = extractTvSessionFromWs(msg);
      if (!incoming) return;
      if (incoming.room_id !== expectedRoomId) return;
      if (expectedWorldId && incoming.world_id !== expectedWorldId) return;
      tvSessionMutationSeqRef.current += 1;
      setTvSession(incoming);
    });

    void getTvSession(expectedRoomId, expectedWorldId ?? undefined)
      .then((sess) => {
        if (cancelled) return;
        if (tvSessionMutationSeqRef.current === fetchStartSeq) {
          setTvSession(sess);
        }
        if (sess.is_open && !tvPanelUserToggledRef.current) {
          setTvPanelOpen(true);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          console.warn('[ChatRoomPage] getTvSession failed:', expectedRoomId, err);
        }
      });

    return () => {
      cancelled = true;
      unsubscribeTvWs();
    };
  }, [isTvRoom, roomId, tvTargetWorldId, authStatus]);

  const handleTvSessionChange = useCallback((next: TvRoomSession) => {
    tvSessionMutationSeqRef.current += 1;
    setTvSession(next);
  }, []);

  const handleCloseTvPanel = useCallback(() => {
    tvPanelUserToggledRef.current = true;
    setTvPanelOpen(false);
  }, []);

  const handleToggleTvPanel = useCallback(async () => {
    if (!isTvRoom || !roomId) return;
    setHeaderMoreOpen(false);
    tvPanelUserToggledRef.current = true;

    if (tvPanelOpen) {
      setTvPanelOpen(false);
      return;
    }

    setTvPanelOpen(true);
    if (tvSessionRef.current?.is_open || tvOpeningRef.current) {
      return;
    }

    const targetKey = activeTvTargetKeyRef.current;
    const targetWorldId = tvTargetWorldIdRef.current;
    tvOpeningRef.current = true;
    try {
      const opened = await openTv(roomId, targetWorldId ?? undefined);
      if (activeTvTargetKeyRef.current === targetKey) {
        tvSessionMutationSeqRef.current += 1;
        setTvSession(opened);
      }
    } catch (err) {
      if (activeTvTargetKeyRef.current === targetKey) {
        console.warn('[ChatRoomPage] openTv failed:', err);
        pushApiError(err, '打开房间电视失败');
      }
    } finally {
      if (activeTvTargetKeyRef.current === targetKey) {
        tvOpeningRef.current = false;
      }
    }
  }, [isTvRoom, roomId, tvPanelOpen, pushApiError]);

  const captureRouteOpGuard = useCallback((seqRef: { current: number }) => {
    const opSeq = ++seqRef.current;
    const originWorldId =
      useAppStore.getState().activeWorld?.id ?? activeWorldIdRef.current ?? null;
    const originRouteKey = routeKeyRef.current;
    const originRoomKey = activeRoomKeyRef.current;
    const originPathname =
      typeof window !== 'undefined' ? window.location.pathname : null;

    return {
      opSeq,
      originWorldId,
      isCurrent(expectedWorldId: string | null = originWorldId): boolean {
        if (!mountedRef.current) return false;
        if (seqRef.current !== opSeq) return false;
        if (routeKeyRef.current !== originRouteKey) return false;
        if (activeRoomKeyRef.current !== originRoomKey) return false;
        if (
          originPathname !== null &&
          typeof window !== 'undefined' &&
          window.location.pathname !== originPathname
        ) {
          return false;
        }
        const latestStore = useAppStore.getState();
        if (latestStore.authStatus !== 'authenticated') return false;
        const currentWorldId =
          latestStore.activeWorld?.id ?? activeWorldIdRef.current ?? null;
        if (originWorldId !== null && currentWorldId !== originWorldId) return false;
        if (
          expectedWorldId !== null &&
          currentWorldId !== null &&
          currentWorldId !== expectedWorldId
        ) {
          return false;
        }
        return true;
      },
    };
  }, []);

  const handleWatchTvShare = useCallback(
    async (share: TvShareMetadata, messageId: number) => {
      if (watchingTvShareRef.current !== null) return;
      const rawUrl = typeof share.source_url === 'string' ? share.source_url.trim() : '';
      const cleanBvid = typeof share.bvid === 'string' ? share.bvid.trim() : '';
      const cleanSourceUrl =
        rawUrl || (cleanBvid ? `https://www.bilibili.com/video/${cleanBvid}` : '');
      if (!cleanSourceUrl) {
        pushToast({
          type: 'error',
          message: '该分享卡片缺少有效的视频链接，无法投放到电视',
        });
        return;
      }

      const opGuard = captureRouteOpGuard(watchShareSeqRef);
      let expectedWorldId: string | null = opGuard.originWorldId;
      watchingTvShareRef.current = messageId;
      setWatchingTvShareMessageId(messageId);
      try {
        // Always fetch authoritative server TV config before moving the user or mutating sessions
        const cfgResp = await getTvConfig();
        if (!opGuard.isCurrent(expectedWorldId)) return;
        setTvConfigResp(cfgResp);

        if (
          opGuard.originWorldId !== null &&
          cfgResp.active_world_id &&
          cfgResp.active_world_id !== opGuard.originWorldId
        ) {
          return;
        }
        expectedWorldId = opGuard.originWorldId ?? cfgResp.active_world_id ?? null;
        if (!opGuard.isCurrent(expectedWorldId)) return;

        if (!cfgResp.config.enabled) {
          pushToast({
            type: 'info',
            message: '请先在“模型与设置 → 电视扩展”开启电视功能',
            actionLabel: '去设置',
            actionTo: '/settings',
          });
          return;
        }

        const targetRoomId = cfgResp.active_room_id?.trim() || '';
        if (!cfgResp.active_room_valid || !targetRoomId) {
          pushToast({
            type: 'info',
            message:
              cfgResp.missing_room_warning ||
              '当前世界尚未配置有效的电视房间，请先在“模型与设置 → 电视扩展”选择房间',
            actionLabel: '去设置',
            actionTo: '/settings',
          });
          return;
        }

        const resolvedWorldId = expectedWorldId ?? cfgResp.active_world_id ?? undefined;
        const durationSec =
          typeof share.duration_sec === 'number' &&
          Number.isFinite(share.duration_sec) &&
          share.duration_sec > 0
            ? Math.round(share.duration_sec)
            : undefined;
        const loadPayload = {
          room_id: targetRoomId,
          world_id: resolvedWorldId,
          url: cleanSourceUrl,
          title: share.title?.trim() || undefined,
          duration_sec: durationSec,
          source_kind: 'bilibili' as const,
          enqueue_only: false,
        };

        const isSameTargetRoom =
          modeRef.current === 'in_person' && roomIdRef.current === targetRoomId;
        if (isSameTargetRoom) {
          const expectedTvTargetKey = `${resolvedWorldId ?? ''}:${targetRoomId}`;
          if (!tvSessionRef.current?.is_open) {
            const opened = await openTv(targetRoomId, resolvedWorldId);
            if (!opGuard.isCurrent(expectedWorldId)) return;
            if (
              modeRef.current === 'in_person' &&
              roomIdRef.current === targetRoomId &&
              (!activeTvTargetKeyRef.current || activeTvTargetKeyRef.current === expectedTvTargetKey)
            ) {
              tvSessionMutationSeqRef.current += 1;
              setTvSession(opened);
            }
          }
          const loaded = await loadTvMedia(loadPayload);
          if (!opGuard.isCurrent(expectedWorldId)) return;
          if (
            modeRef.current === 'in_person' &&
            roomIdRef.current === targetRoomId &&
            (!activeTvTargetKeyRef.current || activeTvTargetKeyRef.current === expectedTvTargetKey)
          ) {
            tvSessionMutationSeqRef.current += 1;
            setTvSession(loaded);
            tvPanelUserToggledRef.current = true;
            setTvPanelOpen(true);
          }
        } else {
          if (useAppStore.getState().userRoomId !== targetRoomId) {
            await moveUserToRoom(targetRoomId);
            if (!opGuard.isCurrent(expectedWorldId)) return;
            await refreshWorld({ immediate: true });
            if (!opGuard.isCurrent(expectedWorldId)) return;
          }
          await openTv(targetRoomId, resolvedWorldId);
          if (!opGuard.isCurrent(expectedWorldId)) return;
          await loadTvMedia(loadPayload);
          if (!opGuard.isCurrent(expectedWorldId)) return;
          navigate(`/room/${encodeURIComponent(targetRoomId)}`);
        }

        const latestState = useAppStore.getState();
        const sharedByCharId = share.shared_by_char_id?.trim() || '';
        const sharedChar = sharedByCharId
          ? latestState.characters.find((c) => c.id === sharedByCharId)
          : undefined;
        const sharedCharTransit = sharedByCharId
          ? (latestState.transitsByChar[sharedByCharId] ?? null)
          : null;
        const isSharedCharComing = Boolean(
          sharedCharTransit &&
            sharedCharTransit.to_room_id === targetRoomId &&
            !isCharacterTransitExpired(sharedCharTransit),
        );
        const targetRoomLabel =
          cfgResp.active_room_label ||
          findRoomMeta(latestState.places, targetRoomId)?.room.name ||
          share.tv_room_name?.trim() ||
          '电视房';
        const tvRoomChanged = Boolean(
          share.tv_room_id?.trim() && share.tv_room_id.trim() !== targetRoomId,
        );
        const rawTitle = share.title?.trim() || '';
        const shortTitle =
          rawTitle.length > 24 ? `${rawTitle.slice(0, 24)}…` : rawTitle;

        if (sharedChar && sharedChar.room_id !== targetRoomId && !isSharedCharComing) {
          const charRoomLabel =
            sharedChar.room_name?.trim() ||
            (sharedChar.room_id
              ? findRoomMeta(latestState.places, sharedChar.room_id)?.room.name?.trim()
              : '') ||
            '其他房间';
          pushToast({
            type: 'info',
            message: tvRoomChanged
              ? `电视房已变更，已为你把视频放上${targetRoomLabel}电视；${sharedChar.name}现在在${charRoomLabel}，可以顺手约她过来一起看`
              : `已为你把视频放上电视；${sharedChar.name}现在在${charRoomLabel}，可以顺手约她过来一起看`,
          });
        } else if (tvRoomChanged) {
          pushToast({
            type: 'success',
            message: `电视房已变更，已为你把视频放到${targetRoomLabel}的电视上`,
          });
        } else {
          pushToast({
            type: 'success',
            message: shortTitle
              ? `已把「${shortTitle}」放上电视，准备一起看吧`
              : '已为你把视频放上电视',
          });
        }
      } catch (err) {
        if (opGuard.isCurrent(expectedWorldId)) {
          console.warn('[ChatRoomPage] handleWatchTvShare failed:', err);
          pushApiError(err, '将视频放上电视失败，请稍后重试');
        }
      } finally {
        if (watchShareSeqRef.current === opGuard.opSeq) {
          watchingTvShareRef.current = null;
          if (mountedRef.current) {
            setWatchingTvShareMessageId(null);
          }
        }
      }
    },
    [
      captureRouteOpGuard,
      moveUserToRoom,
      refreshWorld,
      navigate,
      pushToast,
      pushApiError,
    ],
  );

  const handleGoWaitForTransit = useCallback(
    async (targetRoomId: string, targetRoomLabel: string) => {
      if (!targetRoomId || movingToTransitRoomRef.current !== null) return;
      const opGuard = captureRouteOpGuard(transitNavSeqRef);
      movingToTransitRoomRef.current = targetRoomId;
      setMovingToTransitRoomId(targetRoomId);
      try {
        if (useAppStore.getState().userRoomId !== targetRoomId) {
          await moveUserToRoom(targetRoomId);
          if (!opGuard.isCurrent()) return;
        }
        if (!opGuard.isCurrent()) return;
        navigate(`/room/${encodeURIComponent(targetRoomId)}`);
      } catch (err) {
        if (opGuard.isCurrent()) {
          pushApiError(err, `前往${targetRoomLabel}失败`);
        }
      } finally {
        if (transitNavSeqRef.current === opGuard.opSeq) {
          movingToTransitRoomRef.current = null;
          if (mountedRef.current) {
            setMovingToTransitRoomId(null);
          }
        }
      }
    },
    [captureRouteOpGuard, moveUserToRoom, navigate, pushApiError],
  );

  const handleGoToCharacter = async (char: Character) => {
    if (!char.room_id || movingToCharId) return;
    setMovingToCharId(char.id);
    try {
      await moveUserToRoom(char.room_id);
      navigate(`/room/${encodeURIComponent(char.room_id)}`);
    } catch (err) {
      pushApiError(err, `前往 ${char.name} 所在房间失败`);
    } finally {
      setMovingToCharId(null);
    }
  };

  const handleToggleOutfitPopover = (charId: string) => {
    setHeaderMoreOpen(false);
    if (isArchivedDm || charMap.get(charId)?.enabled === false) {
      pushToast({
        type: 'info',
        message: '该角色当前已停用封存，私聊页为只读模式；可在角色页查看衣橱或重新启用',
      });
      return;
    }
    if (activePopoverCharId === charId) {
      setActivePopoverCharId(null);
      return;
    }
    setActivePopoverCharId(charId);
    const hasCached = Object.prototype.hasOwnProperty.call(wardrobeItemsByChar, charId);
    void loadWardrobeForChar(charId, hasCached);
  };

  const handleOpenOutfitPopover = (charId: string) => {
    setHeaderMoreOpen(false);
    if (isArchivedDm || charMap.get(charId)?.enabled === false) {
      pushToast({
        type: 'info',
        message: '该角色当前已停用封存，私聊页为只读模式；可在角色页查看衣橱或重新启用',
      });
      return;
    }
    setActivePopoverCharId(charId);
    const hasCached = Object.prototype.hasOwnProperty.call(wardrobeItemsByChar, charId);
    void loadWardrobeForChar(charId, hasCached);
  };

  const handleToggleOutfitLock = async (char: Character) => {
    if (lockingCharId) return;
    if (isArchivedDm || !char.enabled) {
      pushToast({
        type: 'info',
        message: '该角色当前已停用封存，重新启用后即可调整今日穿搭',
      });
      return;
    }
    const current = getEffectiveOutfit(char);
    const nextLocked = !Boolean(current?.locked_by_user);
    setLockingCharId(char.id);
    try {
      const updated = await wardrobeApi.setOutfitLock(char.id, nextLocked);
      if (updated) {
        setOutfitOverrides((prev) => ({ ...prev, [char.id]: updated }));
      } else {
        await fetchCharacterOutfit(char.id);
      }
      pushToast({
        type: 'success',
        message: nextLocked
          ? `已锁定${char.name}的今日穿搭，日程重生成不会覆盖`
          : `已解除${char.name}的今日穿搭锁定`,
      });
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '更新穿搭锁定状态失败');
    } finally {
      setLockingCharId(null);
    }
  };

  const handleQuickWearItem = async (char: Character, item: WardrobeItem) => {
    if (wearingItemId) return;
    if (isArchivedDm || !char.enabled) {
      pushToast({
        type: 'info',
        message: '该角色当前已停用封存，重新启用后即可更换穿搭',
      });
      return;
    }
    setWearingItemId(item.id);
    try {
      const res = await wardrobeApi.wearOutfit({
        character_id: char.id,
        wardrobe_item_id: item.id,
        source: 'manual',
      });
      if (res.current_outfit) {
        setOutfitOverrides((prev) => ({ ...prev, [char.id]: res.current_outfit }));
      }
      if (res.weather) {
        setTownWeather(res.weather);
      }
      pushToast({
        type: 'success',
        message: `${char.name}已换上「${item.name}」`,
      });
      await Promise.all([loadWardrobeForChar(char.id, true), refreshWorld()]);
    } catch (err) {
      pushApiError(err, '换装失败');
    } finally {
      setWearingItemId(null);
    }
  };

  const handleUndoGiftBanner = async (banner: GiftUndoBannerItem) => {
    if (banner.undoing) return;
    setGiftUndoBanners((prev) =>
      prev.map((b) => (b.id === banner.id ? { ...b, undoing: true } : b)),
    );
    try {
      const res = await wardrobeApi.undoGiftItem(banner.id);
      setGiftUndoBanners((prev) => prev.filter((b) => b.id !== banner.id));
      if (banner.character_id) {
        if (res.restored_outfit) {
          setOutfitOverrides((prev) => ({
            ...prev,
            [banner.character_id]: res.restored_outfit,
          }));
        } else {
          void fetchCharacterOutfit(banner.character_id);
        }
        if (Object.prototype.hasOwnProperty.call(wardrobeItemsByChar, banner.character_id)) {
          void loadWardrobeForChar(banner.character_id, true);
        }
      }
      void refreshWorld();
      pushToast({
        type: 'success',
        message: `已撤销为 ${banner.character_name} 收入的「${banner.item_name}」`,
      });
    } catch (err) {
      setGiftUndoBanners((prev) =>
        prev.map((b) => (b.id === banner.id ? { ...b, undoing: false } : b)),
      );
      pushApiError(err, '撤销赠衣入库失败');
    }
  };

  const handleClaimPendingGift = async (
    gift: WardrobePendingGift,
    targetIds: string[],
    targetNames: string[],
  ) => {
    if (busyPendingGiftId || targetIds.length === 0) return;
    const wearNow = Boolean(pendingWearNowMap[gift.id] ?? gift.wear_immediately);
    setBusyPendingGiftId(gift.id);
    try {
      await wardrobeApi.claimPendingGift(gift.id, targetIds, wearNow);
      setPendingGifts((prev) => prev.filter((g) => g.id !== gift.id));
      setPendingWearNowMap((prev) => {
        const next = { ...prev };
        delete next[gift.id];
        return next;
      });
      const namesLabel =
        targetNames.length <= 2 ? targetNames.join('和') : targetNames.join('、');
      pushToast({
        type: 'success',
        message: `已将「${gift.item.name}」收入${namesLabel}的衣橱${wearNow ? '并立即换上' : ''}`,
      });
      await Promise.all([
        ...targetIds.map((cid) =>
          activePopoverCharIdRef.current === cid ||
          Object.prototype.hasOwnProperty.call(wardrobeItemsByChar, cid)
            ? loadWardrobeForChar(cid, true)
            : fetchCharacterOutfit(cid),
        ),
        refreshWorld(),
      ]);
    } catch (err) {
      pushApiError(err, '收入待确认赠衣失败');
    } finally {
      setBusyPendingGiftId(null);
    }
  };

  const handleDismissPendingGift = async (gift: WardrobePendingGift) => {
    if (busyPendingGiftId) return;
    setBusyPendingGiftId(gift.id);
    try {
      await wardrobeApi.dismissPendingGift(gift.id);
      setPendingGifts((prev) => prev.filter((g) => g.id !== gift.id));
      setPendingWearNowMap((prev) => {
        const next = { ...prev };
        delete next[gift.id];
        return next;
      });
      pushToast({
        type: 'info',
        message: `已忽略待确认赠衣「${gift.item.name}」`,
      });
    } catch (err) {
      pushApiError(err, '忽略待确认赠衣失败');
    } finally {
      setBusyPendingGiftId(null);
    }
  };

  // Track async content growth (content-visibility: auto, lazy <img>, AudioBubble, gift cards)
  // and user-initiated upward scroll gestures so initial entry lands cleanly at the bottom
  // without ever fighting the user's scrollbar.
  useEffect(() => {
    const scrollEl = messageListRef.current;
    const contentEl = messageListContentRef.current;
    if (!scrollEl || !contentEl) return;

    const markUserUpwardIntentAndDisarm = () => {
      programmaticScrollRef.current = null;
      userScrollIntentUntilRef.current = Date.now() + USER_SCROLL_INTENT_WINDOW_MS;
      if (initialPinActiveRef.current) {
        disarmInitialPin();
      }
    };

    const handleWheel = (e: WheelEvent) => {
      if (e.deltaY < 0) {
        markUserUpwardIntentAndDisarm();
      }
    };

    const handleTouchStart = (e: TouchEvent) => {
      if (e.touches.length === 0) return;
      const y = e.touches[0].clientY;
      touchStartYRef.current = y;
      touchMinYRef.current = y;
    };

    const handleTouchMove = (e: TouchEvent) => {
      if (touchStartYRef.current === null || e.touches.length === 0) return;
      const currentY = e.touches[0].clientY;
      const minY =
        touchMinYRef.current === null ? currentY : Math.min(touchMinYRef.current, currentY);
      touchMinYRef.current = minY;
      // Dragging a finger downward scrolls the message list UP toward older history.
      if (currentY - minY >= TOUCH_SCROLL_UP_THRESHOLD_PX) {
        markUserUpwardIntentAndDisarm();
      }
    };

    const handleTouchEnd = () => {
      touchStartYRef.current = null;
      touchMinYRef.current = null;
    };

    const handlePointerDown = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      pointerDownInListRef.current = true;
      userScrollIntentUntilRef.current = Date.now() + USER_SCROLL_INTENT_WINDOW_MS;
    };

    const handleWindowPointerUp = () => {
      if (!pointerDownInListRef.current) return;
      pointerDownInListRef.current = false;
      userScrollIntentUntilRef.current = Date.now() + USER_SCROLL_INTENT_WINDOW_MS;
    };

    const handleWindowKeyDown = (e: globalThis.KeyboardEvent) => {
      const targetEl = e.target as HTMLElement | null;
      const tag = targetEl?.tagName?.toUpperCase() ?? '';
      const isEditableTarget = Boolean(
        tag === 'INPUT' ||
          tag === 'TEXTAREA' ||
          tag === 'SELECT' ||
          targetEl?.isContentEditable,
      );
      if (
        isUpwardScrollKeyEvent({
          key: e.key,
          shiftKey: e.shiftKey,
          isEditableTarget,
        })
      ) {
        markUserUpwardIntentAndDisarm();
      }
    };

    const handleCaptureLoad = (e: Event) => {
      const targetEl = e.target as HTMLElement | null;
      if (!targetEl || targetEl.tagName !== 'IMG') return;
      snapDuringContentGrowth({ scheduleFollowUpFrame: true });
    };

    scrollEl.addEventListener('wheel', handleWheel, { passive: true });
    scrollEl.addEventListener('touchstart', handleTouchStart, { passive: true });
    scrollEl.addEventListener('touchmove', handleTouchMove, { passive: true });
    scrollEl.addEventListener('touchend', handleTouchEnd, { passive: true });
    scrollEl.addEventListener('touchcancel', handleTouchEnd, { passive: true });
    scrollEl.addEventListener('pointerdown', handlePointerDown, { passive: true });
    scrollEl.addEventListener('load', handleCaptureLoad, true);
    window.addEventListener('pointerup', handleWindowPointerUp, { passive: true });
    window.addEventListener('pointercancel', handleWindowPointerUp, { passive: true });
    window.addEventListener('keydown', handleWindowKeyDown, { passive: true });

    let lastContentHeight = contentEl.getBoundingClientRect().height;
    let lastViewportHeight = scrollEl.clientHeight;
    let resizeObserver: ResizeObserver | null = null;

    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver((entries) => {
        let shouldSnap = false;
        for (const entry of entries) {
          const nextHeight = entry.contentRect.height;
          if (entry.target === contentEl) {
            if (Math.abs(nextHeight - lastContentHeight) > SNAP_BOTTOM_EPSILON_PX) {
              const grew = nextHeight > lastContentHeight + SNAP_BOTTOM_EPSILON_PX;
              lastContentHeight = nextHeight;
              if (grew || initialPinActiveRef.current) {
                shouldSnap = true;
              }
            }
          } else if (entry.target === scrollEl) {
            if (Math.abs(nextHeight - lastViewportHeight) > SNAP_BOTTOM_EPSILON_PX) {
              const shrank = nextHeight < lastViewportHeight - SNAP_BOTTOM_EPSILON_PX;
              lastViewportHeight = nextHeight;
              if (shrank || initialPinActiveRef.current) {
                shouldSnap = true;
              }
            }
          }
        }
        if (shouldSnap) {
          snapDuringContentGrowth({ scheduleFollowUpFrame: true });
        }
      });
      resizeObserver.observe(contentEl);
      resizeObserver.observe(scrollEl);
    }

    return () => {
      scrollEl.removeEventListener('wheel', handleWheel);
      scrollEl.removeEventListener('touchstart', handleTouchStart);
      scrollEl.removeEventListener('touchmove', handleTouchMove);
      scrollEl.removeEventListener('touchend', handleTouchEnd);
      scrollEl.removeEventListener('touchcancel', handleTouchEnd);
      scrollEl.removeEventListener('pointerdown', handlePointerDown);
      scrollEl.removeEventListener('load', handleCaptureLoad, true);
      window.removeEventListener('pointerup', handleWindowPointerUp);
      window.removeEventListener('pointercancel', handleWindowPointerUp);
      window.removeEventListener('keydown', handleWindowKeyDown);
      resizeObserver?.disconnect();
      disarmInitialPin();
      cancelPendingSnapRafs();
      cancelPrependAnchorRafs();
    };
  }, [
    cancelPendingSnapRafs,
    cancelPrependAnchorRafs,
    disarmInitialPin,
    snapDuringContentGrowth,
  ]);

  // Instant scroll to bottom on initial room load (before paint, pinned across async height growth),
  // and sticky-bottom auto-scroll on subsequent arrivals ONLY while user stays near bottom.
  useLayoutEffect(() => {
    if (loadingTimeline || hydratedRoomKeyRef.current !== roomKey) return;
    if (pendingInitialScrollRef.current) {
      pendingInitialScrollRef.current = false;
      if (
        shouldArmInitialBottomPin({
          hasHighlightMsg: Boolean(highlightMsgParam),
          messageCount: messages.length,
        })
      ) {
        armInitialBottomPinAndSnap();
      } else {
        disarmInitialPin();
        if (highlightMsgParam) {
          isNearBottomRef.current = false;
        }
      }
      return;
    }
    if (
      loadingOlderRef.current ||
      prependAnchorPendingRef.current ||
      highlightJumpActiveRef.current
    ) {
      return;
    }
    if (
      (initialPinActiveRef.current || isNearBottomRef.current) &&
      (messages.length > 0 ||
        sending ||
        curatedBadges.length > 0 ||
        pendingGifts.length > 0 ||
        asleepNoticeLines.length > 0)
    ) {
      if (initialPinActiveRef.current) {
        snapDuringContentGrowth();
      } else {
        scrollMessageListToBottom('smooth');
      }
    }
  }, [
    roomKey,
    loadingTimeline,
    highlightMsgParam,
    messages.length,
    sending,
    curatedBadges.length,
    pendingGifts.length,
    asleepNoticeLines.length,
    armInitialBottomPinAndSnap,
    disarmInitialPin,
    snapDuringContentGrowth,
    scrollMessageListToBottom,
  ]);

  const handleUploadFiles = useCallback(
    async (files: FileList | File[]) => {
      if (isArchivedDm) return;
      const fileList = Array.from(files);
      if (fileList.length === 0) return;

      const uploadGen = roomUploadGenRef.current;
      const originRoomKey = activeRoomKeyRef.current;
      const isStillOriginRoom = () =>
        roomUploadGenRef.current === uploadGen && activeRoomKeyRef.current === originRoomKey;

      setUploadError(null);
      setUploadingState((prev) => ({
        roomKey: originRoomKey,
        count: (prev.roomKey === originRoomKey ? prev.count : 0) + fileList.length,
      }));

      for (const file of fileList) {
        if (!isStillOriginRoom()) {
          break;
        }
        try {
          const uploaded = await api.uploadImage(file);
          if (!isStillOriginRoom()) {
            revokeAttachmentBlobUrl(uploaded);
            break;
          }
          setPendingAttachmentsState((prev) =>
            prev.roomKey === originRoomKey
              ? { roomKey: originRoomKey, items: [...prev.items, uploaded] }
              : { roomKey: originRoomKey, items: [uploaded] },
          );
        } catch (err) {
          if (!isStillOriginRoom()) {
            break;
          }
          const code = err instanceof ApiError ? err.code : 'UPLOAD_FAILED';
          const message =
            err instanceof ApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : '图片上传失败';
          // Strict zero-silent-drop: show both inline red alert and toast-error
          setUploadError({ code, message: `${file.name}: ${message}` });
          pushToast({ type: 'error', code, message: `图片上传失败 (${file.name})：${message}` });
        } finally {
          if (isStillOriginRoom()) {
            setUploadingState((prev) =>
              prev.roomKey === originRoomKey
                ? { roomKey: originRoomKey, count: Math.max(0, prev.count - 1) }
                : prev,
            );
          }
        }
      }
    },
    [isArchivedDm, pushToast],
  );

  const handleDragEnter = (e: DragEvent<HTMLDivElement>) => {
    if (isInputBlocked) return;
    if (!e.dataTransfer?.types?.includes('Files')) return;
    e.preventDefault();
    dragDepthRef.current += 1;
    setIsDragging(true);
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    if (isInputBlocked) return;
    if (!e.dataTransfer?.types?.includes('Files')) return;
    e.preventDefault();
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (dragDepthRef.current === 0) return;
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDragging(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragDepthRef.current = 0;
    setIsDragging(false);
    if (isInputBlocked) return;
    if (e.dataTransfer?.files?.length) {
      const dropped = Array.from(e.dataTransfer.files);
      const dropGen = roomUploadGenRef.current;
      const dropRoomKey = activeRoomKeyRef.current;
      void compressImageFilesForUpload(dropped).then((compressed) => {
        if (
          roomUploadGenRef.current !== dropGen ||
          activeRoomKeyRef.current !== dropRoomKey
        ) {
          return;
        }
        if (compressed.length > 0) {
          void handleUploadFiles(compressed);
        }
      });
    }
  };

  const handleRegisterRow = useCallback((msgId: number, el: HTMLDivElement | null) => {
    if (el) {
      msgRowRefs.current.set(msgId, el);
    } else {
      msgRowRefs.current.delete(msgId);
    }
  }, []);

  const handleLoadOlderHistory = useCallback(async (): Promise<{
    loadedCount: number;
    hasMore: boolean;
    merged: TimelineMessage[];
  }> => {
    const targetRoomKey = activeRoomKeyRef.current;
    if (loadingOlderRef.current || !hasMoreHistoryRef.current) {
      return { loadedCount: 0, hasMore: hasMoreHistoryRef.current, merged: messagesRef.current };
    }
    const persistedSeqs = messagesRef.current
      .filter((m) => m.id > 0 && m.seq > 0)
      .map((m) => m.seq);
    if (persistedSeqs.length === 0) {
      setHasMoreHistory(false);
      hasMoreHistoryRef.current = false;
      return { loadedCount: 0, hasMore: false, merged: messagesRef.current };
    }
    const minSeq = Math.min(...persistedSeqs);
    disarmInitialPin();

    loadingOlderRef.current = true;
    prependAnchorPendingRef.current = true;
    setLoadingOlder(true);
    let scheduledAnchorRestore = false;
    try {
      const olderList = await api.getTimeline({
        room_key: targetRoomKey,
        channel: modeRef.current,
        character_id: modeRef.current === 'phone' && !isGroup ? target : undefined,
        before_seq: minSeq,
        limit: TIMELINE_PAGE_SIZE,
      });
      if (activeRoomKeyRef.current !== targetRoomKey) {
        return { loadedCount: 0, hasMore: false, merged: messagesRef.current };
      }

      const nextHasMore = olderList.length >= TIMELINE_PAGE_SIZE;
      hasMoreHistoryRef.current = nextHasMore;
      setHasMoreHistory(nextHasMore);

      const container = messageListRef.current;
      const prevScrollHeight = container?.scrollHeight ?? 0;
      const prevScrollTop = container?.scrollTop ?? 0;

      const nextMerged = mergeTimelineById(messagesRef.current, olderList, {
        preserveLocalAudio: true,
        bookmarkedIds: bookmarkedIdsSetRef.current,
      });
      messagesRef.current = nextMerged;
      setMessages(nextMerged);

      if (container && olderList.length > 0) {
        scheduledAnchorRestore = true;
        cancelPrependAnchorRafs();
        prependAnchorRaf1Ref.current = window.requestAnimationFrame(() => {
          prependAnchorRaf1Ref.current = null;
          if (activeRoomKeyRef.current !== targetRoomKey) {
            prependAnchorPendingRef.current = false;
            return;
          }
          const delta = container.scrollHeight - prevScrollHeight;
          if (delta > 0) {
            container.scrollTop = prevScrollTop + delta;
            const landedTop = container.scrollTop;
            programmaticScrollRef.current = {
              mode: 'auto',
              targetTop: landedTop,
              untilMs: Date.now() + PROGRAMMATIC_AUTO_SCROLL_GRACE_MS,
            };
          }
          lastScrollTopRef.current = container.scrollTop;
          lastScrollHeightRef.current = container.scrollHeight;
          lastClientHeightRef.current = container.clientHeight;
          const nearAfterPrepend = isWithinBottomThreshold(
            container.scrollHeight,
            container.scrollTop,
            container.clientHeight,
            NEAR_BOTTOM_THRESHOLD_PX,
          );
          isNearBottomRef.current = nearAfterPrepend;
          setShowScrollBottomBtn((prev) =>
            prev === !nearAfterPrepend ? prev : !nearAfterPrepend,
          );
          prependAnchorRaf2Ref.current = window.requestAnimationFrame(() => {
            prependAnchorRaf2Ref.current = null;
            prependAnchorPendingRef.current = false;
          });
        });
      }
      return { loadedCount: olderList.length, hasMore: nextHasMore, merged: nextMerged };
    } catch (err) {
      pushApiError(err, '加载更早消息失败');
      return { loadedCount: 0, hasMore: hasMoreHistoryRef.current, merged: messagesRef.current };
    } finally {
      loadingOlderRef.current = false;
      setLoadingOlder(false);
      if (!scheduledAnchorRestore) {
        prependAnchorPendingRef.current = false;
      }
    }
  }, [cancelPrependAnchorRafs, disarmInitialPin, isGroup, pushApiError, target]);

  const scrollAndHighlightRow = useCallback((targetId: number): boolean => {
    const container = messageListRef.current;
    const targetEl = msgRowRefs.current.get(targetId);
    if (!container || !targetEl) return false;

    disarmInitialPin();

    const containerRect = container.getBoundingClientRect();
    const targetRect = targetEl.getBoundingClientRect();
    const targetOffsetInContainer = targetRect.top - containerRect.top + container.scrollTop;
    const centeredTop =
      targetRect.height >= container.clientHeight
        ? Math.max(0, targetOffsetInContainer - 16)
        : Math.max(0, targetOffsetInContainer - (container.clientHeight - targetRect.height) / 2);
    const maxScrollTop = Math.max(0, container.scrollHeight - container.clientHeight);
    const clampedTop = Math.min(centeredTop, maxScrollTop);
    const reducedMotion = prefersReducedMotion();

    const nearAfterJump = isWithinBottomThreshold(
      container.scrollHeight,
      clampedTop,
      container.clientHeight,
      NEAR_BOTTOM_THRESHOLD_PX,
    );
    isNearBottomRef.current = nearAfterJump;
    setShowScrollBottomBtn((prev) => (prev === !nearAfterJump ? prev : !nearAfterJump));
    programmaticScrollRef.current = {
      mode: reducedMotion ? 'auto' : 'smooth',
      targetTop: clampedTop,
      untilMs:
        Date.now() +
        (reducedMotion
          ? PROGRAMMATIC_AUTO_SCROLL_GRACE_MS
          : PROGRAMMATIC_SMOOTH_SCROLL_GRACE_MS),
    };

    if (typeof container.scrollTo === 'function') {
      container.scrollTo({
        top: clampedTop,
        behavior: reducedMotion ? 'auto' : 'smooth',
      });
    } else {
      container.scrollTop = clampedTop;
    }
    if (reducedMotion || typeof container.scrollTo !== 'function') {
      lastScrollTopRef.current = container.scrollTop;
    }
    lastScrollHeightRef.current = container.scrollHeight;
    lastClientHeightRef.current = container.clientHeight;

    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current);
    }
    setHighlightedMessageId(null);
    window.requestAnimationFrame(() => {
      setHighlightedMessageId(targetId);
    });
    highlightTimerRef.current = window.setTimeout(() => {
      setHighlightedMessageId((cur) => (cur === targetId ? null : cur));
      highlightTimerRef.current = null;
    }, 1800);
    return true;
  }, [disarmInitialPin]);

  const handleJumpToMessage = useCallback(
    async (targetId: number) => {
      disarmInitialPin();
      if (scrollAndHighlightRow(targetId)) return;

      // Auto-paginate backward up to MAX_JUMP_FETCH_PAGES (4 pages) to locate older referenced/search messages
      const startRoomKey = activeRoomKeyRef.current;
      let found = messagesRef.current.some((m) => m.id === targetId);
      let pagesFetched = 0;
      while (!found && pagesFetched < MAX_JUMP_FETCH_PAGES && hasMoreHistoryRef.current) {
        if (activeRoomKeyRef.current !== startRoomKey) return;
        const { loadedCount, hasMore, merged } = await handleLoadOlderHistory();
        pagesFetched += 1;
        found = merged.some((m) => m.id === targetId);
        if (found || loadedCount === 0 || !hasMore) break;
      }

      if (activeRoomKeyRef.current !== startRoomKey) return;
      if (found) {
        await new Promise<void>((resolve) => {
          window.requestAnimationFrame(() => {
            window.requestAnimationFrame(() => resolve());
          });
        });
        if (activeRoomKeyRef.current === startRoomKey && scrollAndHighlightRow(targetId)) {
          return;
        }
      }

      pushToast({
        type: 'info',
        message: hasMoreHistoryRef.current
          ? '目标消息较早（已自动向前查找 4 页），可继续点击顶部「加载更早消息」'
          : '原消息较早或已被撤回，不在当前历史窗口内',
      });
    },
    [disarmInitialPin, handleLoadOlderHistory, pushToast, scrollAndHighlightRow],
  );

  // Auto-jump to ?highlight_msg=<id> (from Gallery / Memoir / Phone Global Search)
  useEffect(() => {
    if (loadingTimeline || !highlightMsgParam) return;
    const key = `${roomKey}:${highlightMsgParam}`;
    if (handledHighlightKeyRef.current === key) return;
    handledHighlightKeyRef.current = key;
    const rafId = window.requestAnimationFrame(() => {
      void handleJumpToMessage(highlightMsgParam);
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [loadingTimeline, highlightMsgParam, roomKey, handleJumpToMessage]);

  const handleToggleBookmark = useCallback(
    async (msg: TimelineMessage) => {
      if (msg.id <= 0 || msg._streaming) return;
      const msgId = msg.id;
      const currentlyBookmarked = Boolean(bookmarkedIdsSetRef.current.has(msgId) || msg.bookmarked);
      const nextBookmarked = !currentlyBookmarked;

      setBookmarkBusyByMsgId((prev) => ({ ...prev, [msgId]: true }));
      if (nextBookmarked) {
        bookmarkedIdsSetRef.current.add(msgId);
      } else {
        bookmarkedIdsSetRef.current.delete(msgId);
      }
      setBookmarkedIds((prev) => ({ ...prev, [msgId]: nextBookmarked }));
      setMessages((prev) =>
        prev.map((m) => (m.id === msgId ? { ...m, bookmarked: nextBookmarked } : m)),
      );

      try {
        if (nextBookmarked) {
          await api.bookmarkMessage(msgId);
          pushToast({ type: 'success', message: '已收藏为金句（写入回忆录）' });
        } else {
          await api.unbookmarkMessage(msgId);
          pushToast({ type: 'info', message: '已取消金句收藏' });
        }
      } catch (err) {
        // Revert optimistic update on failure
        if (currentlyBookmarked) {
          bookmarkedIdsSetRef.current.add(msgId);
        } else {
          bookmarkedIdsSetRef.current.delete(msgId);
        }
        setBookmarkedIds((prev) => ({ ...prev, [msgId]: currentlyBookmarked }));
        setMessages((prev) =>
          prev.map((m) => (m.id === msgId ? { ...m, bookmarked: currentlyBookmarked } : m)),
        );
        pushApiError(err, nextBookmarked ? '收藏金句失败' : '取消收藏失败');
      } finally {
        setBookmarkBusyByMsgId((prev) => {
          const next = { ...prev };
          delete next[msgId];
          return next;
        });
      }
    },
    [pushApiError, pushToast],
  );

  // Focus search input when opening in-room search bar
  useEffect(() => {
    if (searchOpen) {
      window.requestAnimationFrame(() => {
        searchInputRef.current?.focus();
      });
    }
  }, [searchOpen]);

  // Dismiss header overflow menu on outside click, focus leave, or Escape; focus first item on keyboard open
  useEffect(() => {
    if (!headerMoreOpen) return;
    if (moreMenuEnterFocusRef.current) {
      moreMenuEnterFocusRef.current = false;
      window.requestAnimationFrame(() => {
        moreMenuPanelRef.current
          ?.querySelector<HTMLButtonElement>(
            '[role="menuitem"]:not([disabled]), [role="menuitemcheckbox"]:not([disabled])',
          )
          ?.focus();
      });
    }
    const closeIfOutside = (target: EventTarget | null) => {
      if (moreMenuContainerRef.current && !moreMenuContainerRef.current.contains(target as Node)) {
        setHeaderMoreOpen(false);
      }
    };
    const onPointerDown = (e: PointerEvent) => closeIfOutside(e.target);
    const onFocusIn = (e: FocusEvent) => closeIfOutside(e.target);
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setHeaderMoreOpen(false);
        moreMenuTriggerRef.current?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('focusin', onFocusIn);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('focusin', onFocusIn);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [headerMoreOpen]);

  const handleHeaderMoreMenuKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(
      e.currentTarget.querySelectorAll<HTMLButtonElement>(
        '[role="menuitem"]:not([disabled]), [role="menuitemcheckbox"]:not([disabled])',
      ),
    );
    if (items.length === 0) return;
    const idx = items.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      items[(idx + 1 + items.length) % items.length]?.focus();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      items[(idx - 1 + items.length) % items.length]?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      items[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      items[items.length - 1]?.focus();
    } else if (e.key === 'Tab') {
      setHeaderMoreOpen(false);
    }
  };

  const handleClearRoomSearch = useCallback(() => {
    roomSearchSeqRef.current += 1;
    setSearchQuery('');
    setSubmittedSearchQuery('');
    setSearchResults([]);
    setSearchError(null);
    setSearchSubmitted(false);
    setSearchingRoom(false);
    searchInputRef.current?.focus();
  }, []);

  const executeRoomSearch = useCallback(
    async (rawQuery: string) => {
      const q = rawQuery.trim();
      if (!q) {
        roomSearchSeqRef.current += 1;
        setSubmittedSearchQuery('');
        setSearchResults([]);
        setSearchError(null);
        setSearchSubmitted(false);
        setSearchingRoom(false);
        return;
      }
      const targetRoomKey = activeRoomKeyRef.current;
      const seq = ++roomSearchSeqRef.current;
      setSearchingRoom(true);
      setSearchError(null);
      setSearchSubmitted(true);
      setSubmittedSearchQuery(q);
      try {
        const res = await api.searchChatMessages({ q, room_key: targetRoomKey, limit: 30 });
        if (activeRoomKeyRef.current !== targetRoomKey || seq !== roomSearchSeqRef.current) return;
        setSearchResults(res.items);
      } catch (err) {
        if (activeRoomKeyRef.current !== targetRoomKey || seq !== roomSearchSeqRef.current) return;
        const msg = err instanceof Error ? err.message : '搜索失败，请稍后重试';
        setSearchError(msg);
      } finally {
        if (activeRoomKeyRef.current === targetRoomKey && seq === roomSearchSeqRef.current) {
          setSearchingRoom(false);
        }
      }
    },
    [],
  );

  const handleRoomSearchSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    void executeRoomSearch(searchQuery);
  };

  const handleSearchInputKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (
      e.nativeEvent.isComposing ||
      searchComposingRef.current ||
      e.keyCode === 229 ||
      (searchLastCompEndRef.current !== null &&
        Math.abs(e.timeStamp - searchLastCompEndRef.current) < 50)
    ) {
      return;
    }
    if (e.key === 'Escape') {
      e.preventDefault();
      setSearchOpen(false);
      return;
    }
    if (e.key === 'Enter') {
      e.preventDefault();
      void executeRoomSearch(searchQuery);
    }
  };

  const handleStartReply = useCallback(
    (msg: TimelineMessage) => {
      if (isArchivedDm) {
        pushToast({ type: 'info', message: '该角色当前已停用封存，重新启用后即可引用回复' });
        return;
      }
      if (msg.id <= 0 || msg._streaming || msg.sender_type === 'system_event') return;
      const isUser = msg.sender_type === 'user';
      const senderName = isUser
        ? systemConfig?.user_persona?.name?.trim() || '我'
        : charMapRef.current.get(msg.sender_id)?.name ?? msg.sender_id;
      const attCount = Array.isArray(msg.attachments) ? msg.attachments.length : 0;
      setReplyTarget({
        id: msg.id,
        seq: msg.seq > 0 ? msg.seq : undefined,
        sender_type: msg.sender_type,
        sender_id: msg.sender_id,
        sender_name: senderName,
        excerpt: makeReplyExcerpt(msg.content),
        has_attachments: attCount > 0,
        attachment_count: attCount,
        recalled: false,
        created_at: msg.created_at || undefined,
      });
      window.requestAnimationFrame(() => {
        composerInputRef.current?.focus();
      });
    },
    [isArchivedDm, pushToast, systemConfig?.user_persona?.name],
  );

  const handleCancelReply = useCallback(() => {
    setReplyTarget(null);
  }, []);

  const handleGotoGuardRoom = useCallback(
    (targetRoomId: string) => {
      navigate(`/room/${encodeURIComponent(targetRoomId)}`);
    },
    [navigate],
  );

  const handleRemovePendingAttachment = useCallback((attId: string) => {
    const currentRoomKey = activeRoomKeyRef.current;
    setPendingAttachmentsState((prev) => {
      if (prev.roomKey !== currentRoomKey) return prev;
      const targetItem = prev.items.find((p) => p.id === attId);
      revokeAttachmentBlobUrl(targetItem);
      return {
        roomKey: currentRoomKey,
        items: prev.items.filter((p) => p.id !== attId),
      };
    });
  }, []);

  const handleRestoreRecoveredDraft = useCallback(() => {
    if (!recoverableDraft) return;
    const currentText = composerHandleRef.current?.getText() ?? loadChatDraft(roomKey);
    const merged = mergeRecoveredDraft(recoverableDraft.text, currentText);
    composerHandleRef.current?.setText(merged);
    composerHandleRef.current?.focus();
    clearPendingSendDraft(roomKey, recoverableDraft.attemptId);
    setRecoverableDraftState({ roomKey, draft: null });
  }, [recoverableDraft, roomKey]);

  const handleDismissRecoveredDraft = useCallback(() => {
    if (!recoverableDraft) return;
    clearPendingSendDraft(roomKey, recoverableDraft.attemptId);
    setRecoverableDraftState({ roomKey, draft: null });
  }, [recoverableDraft, roomKey]);

  const handleScrollToBottomClick = useCallback(() => {
    highlightJumpActiveRef.current = false;
    isNearBottomRef.current = true;
    lastSeenNearBottomMaxIdRef.current = Math.max(
      lastSeenNearBottomMaxIdRef.current,
      getMaxPersistedMessageId(messagesRef.current),
    );
    setScrolledUpAnchorMaxId(null);
    setShowScrollBottomBtn(false);
    scrollMessageListToBottom('smooth', { force: true });
  }, [scrollMessageListToBottom]);

  const handleToggleThought = useCallback(
    (msgId: number) => {
      const thoughtKey = String(msgId);
      setExpandedThoughts((prev) => {
        const currentOpen =
          thoughtKey in prev ? prev[thoughtKey] : defaultExpandThought;
        return { ...prev, [thoughtKey]: !currentOpen };
      });
    },
    [defaultExpandThought],
  );

  const handleInspectPrompt = useCallback(
    (traceId?: string | null) => {
      navigate(traceId ? `/prompt?traceId=${encodeURIComponent(traceId)}` : '/prompt');
    },
    [navigate],
  );

  const handleSseEventFactory = (
    optimisticUserId: number | null,
    session: ActiveSseSession,
  ) => {
    let savedUserMsgId: number | null = optimisticUserId;

    return (evt: SseEvent) => {
      session.serverAccepted = true;
      if (evt.type === 'user_saved') {
        session.userSaved = true;
        if (session.sendAttemptId) {
          inFlightSendAttemptIds.delete(session.sendAttemptId);
          clearPendingSendDraft(session.roomKey, session.sendAttemptId);
          notifyPendingSendUpdated(session.roomKey);
        }
      }
      if (session.userSaved) {
        releaseSendInFlight(session);
      }
      if (session.detached || activeRoomKeyRef.current !== session.roomKey) {
        // Page navigated away before the first SSE frame arrived: once user_saved is
        // confirmed (or for regenerate sessions where userSaved starts true), safely
        // close the client SSE reader without mutating UI or cancelling backend!
        if (session.userSaved) {
          session.controller.abort();
        }
        return;
      }

      const d = evt.data;
      const evtRunId = readTrimmedString(d.run_id);
      if (evtRunId && !session.runId) {
        session.runId = evtRunId;
      }
      switch (evt.type) {
        case 'regenerating':
        case 'recalled': {
          const rawIds = d.recalled_ids;
          if (Array.isArray(rawIds) && rawIds.length > 0) {
            const recalledSet = new Set<number>();
            for (const rawId of rawIds) {
              const parsedId = parsePositiveInt(rawId);
              if (parsedId) recalledSet.add(parsedId);
            }
            if (recalledSet.size > 0) {
              captureRegenerateOriginals(session, recalledSet, { trustedSse: true });
              applyRecalledIdsToRoomState(recalledSet);
            }
          }
          break;
        }
        case 'restored':
        case 'message.restored': {
          applyRestoredMessagesToRoomState(d, { session });
          break;
        }
        case 'user_saved': {
          session.userSaved = true;
          const savedMsg = d.message as Record<string, unknown> | undefined;
          const savedId = Number(d.message_id ?? d.id ?? savedMsg?.id ?? 0);
          const savedSeq = Number(d.seq ?? savedMsg?.seq ?? 0);
          const savedReplyTo = normalizeMessageReplyTo(d.reply_to ?? savedMsg?.reply_to);
          const savedReplyToId =
            parsePositiveInt(d.reply_to_message_id ?? savedMsg?.reply_to_message_id) ??
            savedReplyTo?.id ??
            null;
          if (savedId > 0) {
            savedUserMsgId = savedId;
          }
          if (optimisticUserId !== null && savedId > 0) {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === optimisticUserId
                  ? {
                      ...m,
                      id: savedId,
                      seq: savedSeq || m.seq,
                      reply_to_message_id: savedReplyToId ?? m.reply_to_message_id ?? null,
                      reply_to: savedReplyTo ?? m.reply_to ?? null,
                      _pending: false,
                    }
                  : m,
              ),
            );
            setCuratedBadges((prev) =>
              prev.map((b) =>
                b.anchor_msg_id === optimisticUserId ? { ...b, anchor_msg_id: savedId } : b,
              ),
            );
          }
          break;
        }
        case 'air_decision': {
          const targets = Array.isArray(d.targets) ? (d.targets as string[]) : [];
          session.expectingFollowup = Boolean(d.followup);
          setAirStatus((prev) =>
            applyAirTypingSseStep(
              prev,
              { type: 'air_decision', targets },
              charMapRef.current,
              modeRef.current,
            ),
          );
          break;
        }
        case 'relay_deciding': {
          setAirStatus((prev) =>
            applyAirTypingSseStep(
              prev,
              {
                type: 'relay_deciding',
                hasActiveDrafts: streamDraftsRef.current.hasActiveDrafts(),
              },
              charMapRef.current,
              modeRef.current,
            ),
          );
          break;
        }
        case 'character_start': {
          const cid =
            readTrimmedString(d.character_id) ?? visibleCharIdsRef.current[0] ?? 'assistant';
          const draftId = readTrimmedString(d.draft_id);
          const startedAt = readTrimmedString(d.started_at) ?? null;
          const fbMeta = extractStreamFallbackMeta(d);
          if (!fbMeta.replacedDraftId) {
            flushPendingDeltas();
          }
          const startRes = ensureStreamingBubble(cid, {
            draftId,
            replacedDraftId: fbMeta.replacedDraftId,
            created_at: startedAt,
          });
          if (fbMeta.replacedDraftId) {
            flushPendingDeltas();
          }
          if (startRes.status === 'ignored_stale') {
            break;
          }
          if (fbMeta.fallbackUsed) {
            notifyModelFallbackOnce({
              draftId,
              runId: readTrimmedString(d.run_id),
              cid,
              fallbackUsed: true,
              fallbackToModel: fbMeta.fallbackToModel,
            });
          }
          prunePendingAirStatus([cid], { clearGeneric: true });
          break;
        }
        case 'thought_delta': {
          const cid = readTrimmedString(d.character_id);
          const draftId = readTrimmedString(d.draft_id);
          const deltaSeq = readOptionalFiniteNumber(d.delta_seq);
          const delta = String(d.delta ?? d.text ?? d.content ?? '');
          applyStreamDelta(cid, 'thought', delta, deltaSeq, draftId);
          break;
        }
        case 'content_delta': {
          const cid = readTrimmedString(d.character_id);
          const draftId = readTrimmedString(d.draft_id);
          const deltaSeq = readOptionalFiniteNumber(d.delta_seq);
          const delta = String(d.delta ?? d.text ?? d.content ?? '');
          applyStreamDelta(cid, 'content', delta, deltaSeq, draftId);
          break;
        }
        case 'character_done': {
          const cid = readTrimmedString(d.character_id);
          const draftId = readTrimmedString(d.draft_id);
          const silent = Boolean(d.silent);
          const persistedId = applyCharacterDone(d, cid, silent, { draftId });
          if (persistedId && persistedId > 0) {
            session.replacementSaved = true;
            session.regenerateOriginalMsgs = undefined;
            session.regenerateSnapshotById = undefined;
          }
          if (session.expectingFollowup && !streamDraftsRef.current.hasActiveDrafts()) {
            session.expectingFollowup = false;
            setAirStatus((prev) =>
              applyAirTypingSseStep(
                prev,
                {
                  type: 'character_done',
                  characterId: cid,
                  expectingFollowup: true,
                  hasActiveDrafts: false,
                },
                charMapRef.current,
                modeRef.current,
              ),
            );
          }
          break;
        }
        case 'memory.curated': {
          const cid = readTrimmedString(d.character_id);
          const fallbackAnchor =
            (cid ? finalizedMsgIdByCharRef.current.get(cid) : undefined) ??
            (cid ? streamDraftsRef.current.getTempIdForChar(cid) : undefined) ??
            savedUserMsgId;
          recordMemoryCurated(d, fallbackAnchor);
          break;
        }
        case 'stopped': {
          session.streamEndedNormally = true;
          applyStreamDone({ stopped: true });
          restoreRegenerateOriginalsIfNeeded(session, {
            toastMessage: '已停止重新生成，已为你恢复原消息显示',
          });
          break;
        }
        case 'superseded': {
          session.streamEndedNormally = true;
          session.needsSupersededSync = true;
          applyStreamDone({ superseded: true });
          restoreRegenerateOriginalsIfNeeded(session);
          break;
        }
        case 'defer_asleep': {
          const item = normalizeAsleepNoticeItem(d, charMapRef.current, savedUserMsgId);
          setWakeError(null);
          setAsleepNotices((prev) => {
            const idx = prev.findIndex((existing) => existing.key === item.key);
            if (idx >= 0) {
              const next = [...prev];
              next[idx] = item;
              return next;
            }
            return [...prev, item];
          });
          if (item.characterId) {
            prunePendingAirStatus([item.characterId]);
          }
          break;
        }
        case 'error': {
          const errObj = (d.error as Record<string, unknown> | undefined) ?? d;
          const cid = readTrimmedString(d.character_id ?? errObj.character_id);
          const draftId = readTrimmedString(d.draft_id ?? errObj.draft_id);
          const code = String(errObj.code ?? 'CHAT_STREAM_ERROR');
          const msg = String(errObj.message ?? d.message ?? '模型回复失败');
          applyStreamError({ cid, draftId, code, message: msg });
          break;
        }
        case 'directed_scene': {
          const parsed = parseDirectedSceneSsePayload(d);
          if (parsed) {
            session.needsDirectedSceneSync = true;
            const initiatorName =
              parsed.initiatorName ||
              charMapRef.current.get(parsed.scene.initiator_id)?.name ||
              '角色';
            const targetName =
              parsed.targetName ||
              charMapRef.current.get(parsed.scene.target_id)?.name ||
              '同伴';
            const sceneRoomId = parsed.scene.room_id;
            const resolvedRoomName =
              parsed.roomName ||
              (sceneRoomId
                ? findRoomMeta(placesRef.current, sceneRoomId)?.room.name ?? null
                : null);
            setDirectedSceneBanner({
              id: ++directedSceneBannerSeqRef.current,
              sceneId: parsed.scene.scene_id,
              initiatorName,
              targetName,
              transport: parsed.scene.transport,
              roomId: sceneRoomId,
              roomName: resolvedRoomName,
            });
          }
          break;
        }
        case 'done': {
          session.streamEndedNormally = true;
          const stopped = Boolean(d.stopped);
          const superseded = Boolean(d.superseded);
          const directedSceneId = readTrimmedString(d.directed_scene_id);
          if (superseded) {
            session.needsSupersededSync = true;
          }
          applyStreamDone({ stopped, superseded });
          if (directedSceneId && !stopped && !superseded) {
            session.needsDirectedSceneSync = false;
            if (activeSseSessionRef.current === session) {
              hasActiveSseRef.current = false;
            }
            void syncLatestRoomStateSilent(activeRoomKeyRef.current, { bypassThrottle: true });
          }
          if (modeRef.current === 'phone' && !stopped && !superseded) {
            const { maxSeq, maxCharSeq } = getMaxTimelineSeq(messagesRef.current);
            const hasUnseqCharReply = pendingUnseqPhoneCharReplyRef.current;
            syncPhoneReadReceipt(activeRoomKeyRef.current, {
              seq: hasUnseqCharReply ? undefined : maxSeq > 0 ? maxSeq : undefined,
              maxCharSeq,
              newCharacterActivity: hasUnseqCharReply,
              forceWithoutSeq: hasUnseqCharReply,
            });
          }
          if (stopped) {
            restoreRegenerateOriginalsIfNeeded(session, {
              toastMessage: '已停止重新生成，已为你恢复原消息显示',
            });
          } else if (superseded) {
            restoreRegenerateOriginalsIfNeeded(session);
          }
          break;
        }
        default:
          break;
      }
    };
  };

  const allowInterruptSend =
    !isInputBlocked &&
    busyMsgId === null &&
    (mode === 'phone' ||
      (mode === 'in_person' && (presentChars.length >= 2 || visibleCharIds.length >= 2)));

  useEffect(() => {
    if (!isArchivedDm) return;
    setReplyTarget(null);
    setRecallConfirmTarget(null);
    setActivePopoverCharId(null);
    setIsDragging(false);
    dragDepthRef.current = 0;
  }, [isArchivedDm]);

  const handleReenableDmChar = useCallback(async () => {
    if (!dmChar || dmChar.enabled || reenablingDmCharId) return;
    const targetId = dmChar.id;
    const targetName = dmChar.name;
    setReenablingDmCharId(targetId);
    try {
      await api.setCharacterEnabled(targetId, true);
      await refreshWorld({ immediate: true });
      pushToast({
        type: 'success',
        message: formatToggleEnabledToast(targetName, true),
      });
    } catch (err) {
      pushApiError(err, '重新启用角色失败');
    } finally {
      setReenablingDmCharId((cur) => (cur === targetId ? null : cur));
    }
  }, [dmChar, reenablingDmCharId, refreshWorld, pushToast, pushApiError]);

  const handleWakeInPerson = useCallback(async () => {
    if (modeRef.current !== 'in_person') return;
    if (wakingInPersonRef.current) return;
    const targetRoomId = roomIdRef.current?.trim();
    const targetRoomKey = activeRoomKeyRef.current;
    if (!targetRoomId) {
      const msg = '当前房间信息缺失，暂时无法叫醒她';
      setWakeError(msg);
      pushToast({ type: 'error', message: msg });
      return;
    }

    const noticeCharIds = Array.from(
      new Set(
        asleepNotices
          .map((item) => item.characterId?.trim())
          .filter((id): id is string => Boolean(id)),
      ),
    );
    const fallbackAsleepIds = presentChars
      .filter((c) => c.sleep_state === 'asleep')
      .map((c) => c.id);
    const asleepCharIds = noticeCharIds.length > 0 ? noticeCharIds : fallbackAsleepIds;

    let latestDeferredMsgId: number | null = null;
    for (const item of asleepNotices) {
      if (
        typeof item.messageId === 'number' &&
        Number.isInteger(item.messageId) &&
        item.messageId > 0 &&
        (latestDeferredMsgId === null || item.messageId > latestDeferredMsgId)
      ) {
        latestDeferredMsgId = item.messageId;
      }
    }

    wakingInPersonRef.current = true;
    stoppingRef.current = false;
    setWakingInPerson(true);
    setWakeError(null);

    try {
      const res = await wakeInPersonRoom({
        room_id: targetRoomId,
        room_key: targetRoomKey,
        character_ids: asleepCharIds.length > 0 ? asleepCharIds : undefined,
        message_id: latestDeferredMsgId,
      });

      if (!res.ok) {
        const msg = '叫醒操作未生效，请稍后重试';
        if (activeRoomKeyRef.current === targetRoomKey) {
          setWakeError(msg);
        }
        pushToast({ type: 'error', message: msg });
        return;
      }

      const wokenIds =
        res.woken_character_ids.length > 0 ? res.woken_character_ids : asleepCharIds;
      if (wokenIds.length > 0) {
        const wokenSet = new Set(wokenIds);
        useAppStore.setState((prev) => {
          let changed = false;
          const nextCharacters = prev.characters.map((ch) => {
            if (wokenSet.has(ch.id) && ch.sleep_state !== 'awake') {
              changed = true;
              return { ...ch, sleep_state: 'awake' as const };
            }
            return ch;
          });
          return changed ? { characters: nextCharacters } : prev;
        });
      }

      if (activeRoomKeyRef.current !== targetRoomKey) {
        return;
      }

      setAsleepNotices([]);
      setWakeError(null);

      const alreadyCompletedRun = Boolean(
        res.run_id && completedWsRunIdsRef.current.has(res.run_id),
      );
      if (res.replied && !alreadyCompletedRun && !streamDraftsRef.current.hasActiveDrafts()) {
        if (res.run_id) {
          activeWsRunIdRef.current = res.run_id;
        }
        setSending(true);
        if (wokenIds.length > 0) {
          const nextWoken: Record<string, boolean> = {};
          for (const cid of wokenIds) {
            nextWoken[cid] = true;
          }
          setRecentlyWokenCharIds(nextWoken);
        }
        setAirStatus(
          formatTypingStatus(wokenIds, charMapRef.current, 'in_person', 'waking') ?? {
            charIds: wokenIds,
            label: '揉揉眼睛醒来中…',
            kind: 'waking',
          },
        );
      }

      void refreshWorld();
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error && err.message.trim()
            ? err.message.trim()
            : '叫醒失败，请稍后重试';
      if (activeRoomKeyRef.current === targetRoomKey) {
        setWakeError(msg);
      }
      pushApiError(err, '叫醒失败，请稍后重试');
    } finally {
      wakingInPersonRef.current = false;
      if (activeRoomKeyRef.current === targetRoomKey) {
        setWakingInPerson(false);
      }
    }
  }, [asleepNotices, presentChars, pushApiError, pushToast, refreshWorld]);

  const handleStopGeneration = useCallback(async () => {
    const targetRoomKey = activeRoomKeyRef.current;
    stoppingRef.current = true;
    activeSendInFlightSessionRef.current = null;
    setSubmittingSend(false);

    const session = activeSseSessionRef.current;
    const sessionToRestore =
      session && !session.replacementSaved && session.regenerateOriginalMsgs?.length
        ? session
        : null;
    if (session) {
      session.userStopped = true;
      session.detached = true;
      activeSseSessionRef.current = null;
      hasActiveSseRef.current = false;
      session.controller.abort();
    }

    // Immediately clean up unpersisted streaming bubbles & reset UI controls,
    // keeping stoppingRef=true until POST /api/chat/stop settles so stale in-flight WS deltas cannot flicker back.
    applyStreamDone({ stopped: true, clearSending: true, keepStopping: true });
    setBusyMsgId(null);

    if (sessionToRestore) {
      restoreRegenerateOriginalsIfNeeded(sessionToRestore, {
        toastMessage: '已停止重新生成，已为你恢复原消息显示',
      });
    }

    try {
      await api.stopChatGeneration(targetRoomKey);
    } catch (err) {
      pushApiError(err, '停止生成失败');
    } finally {
      if (activeRoomKeyRef.current === targetRoomKey) {
        stoppingRef.current = false;
      }
    }
  }, [applyStreamDone, pushApiError, restoreRegenerateOriginalsIfNeeded]);

  const handleSendText = useCallback(
    (rawContent: string): boolean => {
      if (isInputBlocked || uploadingCount > 0 || activeSendInFlightSessionRef.current !== null) {
        return false;
      }
      if (sending && !allowInterruptSend) return false;
      if (!rawContent.trim() && pendingAttachments.length === 0) return false;

      const targetRoomKey = roomKey;
      const targetMode = mode;
      const targetRoomId = roomId;
      const targetVisibleCharIds = visibleCharIds;
      const sendAttemptId = `${Date.now()}-${++sendAttemptSeqRef.current}`;
      const hasRawText = rawContent.length > 0;

      // Persist an isolated per-room pending-send snapshot BEFORE the composer clears
      // its textarea/draft so failed sends or mid-send room switches can never lose text.
      if (hasRawText) {
        inFlightSendAttemptIds.add(sendAttemptId);
        savePendingSendDraft(targetRoomKey, {
          attemptId: sendAttemptId,
          text: rawContent,
          status: 'inflight',
          savedAt: Date.now(),
        });
        setRecoverableDraftState((prev) =>
          prev.roomKey === targetRoomKey ? { roomKey: targetRoomKey, draft: null } : prev,
        );
      }

      const prevSession = activeSseSessionRef.current;
      const hadDiscardedStreamingDraft = streamDraftsRef.current.hasActiveDrafts();

      // Interrupt / barge-in send: cleanly detach & abort previous SSE reader and clear
      // unpersisted streaming drafts while keeping every already-persisted bubble intact.
      if (prevSession) {
        prevSession.detached = true;
        prevSession.userStopped = true;
        activeSseSessionRef.current = null;
        hasActiveSseRef.current = false;
        prevSession.controller.abort();
      }

      clearRoomStreamTracking();
      // Reset any stale paused voice queue so the new turn can autoplay cleanly
      autoPlayQueueRef.current = [];
      activeAutoPlayMsgIdRef.current = null;
      stoppingRef.current = false;
      highlightJumpActiveRef.current = false;
      isNearBottomRef.current = true;
      setShowScrollBottomBtn(false);
      setStreamError(null);
      setUploadError(null);
      setAsleepNotices([]);
      setWakeError(null);
      const hasAwakeTarget =
        targetMode === 'phone'
          ? targetVisibleCharIds.length > 0
          : targetVisibleCharIds.some((id) => charMapRef.current.get(id)?.sleep_state !== 'asleep');
      setAirStatus(
        applyAirTypingSseStep(
          null,
          { type: 'send_start', hasAwakeTarget },
          charMapRef.current,
          targetMode,
        ),
      );
      setSending(true);

      const attachmentsToSend = [...pendingAttachments];
      const replyToSend = replyTarget;
      const optimisticId = tempIdCounter.current--;
      const optimisticUserMsg: TimelineMessage = {
        id: optimisticId,
        seq: 0,
        channel: targetMode,
        room_key: targetRoomKey,
        room_id: targetMode === 'in_person' ? targetRoomId ?? null : null,
        sender_type: 'user',
        sender_id: 'user',
        visible_char_ids: targetVisibleCharIds,
        content: rawContent,
        attachments: attachmentsToSend,
        reply_to_message_id: replyToSend?.id ?? null,
        reply_to: replyToSend ?? null,
        created_at: new Date().toISOString(),
        _pending: true,
      };

      setMessages((prev) => prepareTimelineForInterruptSend(prev, optimisticUserMsg));
      setPendingAttachmentsState((prev) =>
        prev.roomKey === targetRoomKey ? { roomKey: targetRoomKey, items: [] } : prev,
      );
      setReplyTarget(null);

      const controller = new AbortController();
      const session: ActiveSseSession = {
        roomKey: targetRoomKey,
        controller,
        detached: false,
        serverAccepted: false,
        userStopped: false,
        userSaved: false,
        sendAttemptId: hasRawText ? sendAttemptId : undefined,
        sendRawContent: hasRawText ? rawContent : undefined,
      };
      activeSendInFlightSessionRef.current = session;
      setSubmittingSend(true);
      activeSseSessionRef.current = session;
      hasActiveSseRef.current = true;

      const preserveUnsavedDraft = (reason: string, isDetachedOrOtherRoom: boolean) => {
        if (session.userSaved) return;
        if (session.sendAttemptId) {
          inFlightSendAttemptIds.delete(session.sendAttemptId);
        }
        if (isDetachedOrOtherRoom) {
          if (session.sendAttemptId && session.sendRawContent) {
            savePendingSendDraft(session.roomKey, {
              attemptId: session.sendAttemptId,
              text: session.sendRawContent,
              status: 'failed',
              errorMessage: reason,
              savedAt: Date.now(),
            });
            notifyPendingSendUpdated(session.roomKey);
          }
          return;
        }

        if (session.sendRawContent) {
          const currentComposerText = composerHandleRef.current?.getText() ?? '';
          if (!currentComposerText) {
            composerHandleRef.current?.setText(session.sendRawContent);
            if (session.sendAttemptId) {
              clearPendingSendDraft(session.roomKey, session.sendAttemptId);
            }
            setRecoverableDraftState({ roomKey: session.roomKey, draft: null });
          } else if (session.sendAttemptId) {
            const failedSnap: PendingSendDraft = {
              attemptId: session.sendAttemptId,
              text: session.sendRawContent,
              status: 'failed',
              errorMessage: reason,
              savedAt: Date.now(),
            };
            savePendingSendDraft(session.roomKey, failedSnap);
            setRecoverableDraftState({ roomKey: session.roomKey, draft: failedSnap });
          }
        }
        if (attachmentsToSend.length > 0) {
          setPendingAttachmentsState((prev) => {
            if (prev.roomKey !== session.roomKey) return prev;
            if (prev.items.length === 0) {
              return { roomKey: session.roomKey, items: attachmentsToSend };
            }
            const existingIds = new Set(prev.items.map((a) => a.id));
            const toRestore = attachmentsToSend.filter((a) => !existingIds.has(a.id));
            return { roomKey: session.roomKey, items: [...toRestore, ...prev.items] };
          });
        }
        if (replyToSend) {
          setReplyTarget((prev) => prev ?? replyToSend);
        }
      };

      void (async () => {
        try {
          if (
            isTvRoomRef.current &&
            tvSessionRef.current?.is_open &&
            targetRoomId &&
            tvTimeReportRef.current
          ) {
            try {
              const snap = tvTimeReportRef.current();
              const currentSess = tvSessionRef.current;
              const timeDiff = Math.abs(snap.currentTimeSec - (currentSess.current_time_sec ?? 0));
              const playingChanged = snap.isPlaying !== Boolean(currentSess.is_playing);
              const subtitleTrimmed = snap.subtitleExcerpt?.trim() || null;
              const subtitleChanged =
                Boolean(subtitleTrimmed) && subtitleTrimmed !== lastSentTvSubtitleRef.current;

              if (timeDiff >= 0.5 || playingChanged || subtitleChanged) {
                lastSentTvSubtitleRef.current = subtitleTrimmed;
                const targetKey = activeTvTargetKeyRef.current;
                const syncPromise = syncTvState({
                  room_id: targetRoomId,
                  world_id: tvTargetWorldIdRef.current ?? undefined,
                  current_time_sec: snap.currentTimeSec,
                  is_playing: snap.isPlaying,
                  subtitle_excerpt: subtitleTrimmed,
                  user_typing: true,
                })
                  .then((updated) => {
                    if (activeTvTargetKeyRef.current === targetKey) {
                      handleTvSessionChange(updated);
                    }
                  })
                  .catch((err) => {
                    console.warn('[ChatRoomPage] pre-send syncTvState failed:', err);
                  });

                let timerId: number | null = null;
                await Promise.race([
                  syncPromise,
                  new Promise<void>((resolve) => {
                    timerId = window.setTimeout(resolve, TV_PRE_SEND_SYNC_TIMEOUT_MS);
                  }),
                ]);
                if (timerId !== null) {
                  window.clearTimeout(timerId);
                }
              }

              if (
                snap.isPlaying &&
                !session.detached &&
                !session.userStopped &&
                activeRoomKeyRef.current === session.roomKey
              ) {
                const flushPromise = tvTimeReportRef.current?.()?.flushLiveFrameIfStale?.();
                if (flushPromise) {
                  let flushTimerId: number | null = null;
                  await Promise.race([
                    flushPromise.catch(() => {}),
                    new Promise<void>((resolve) => {
                      flushTimerId = window.setTimeout(resolve, TV_PRE_SEND_FLUSH_FRAME_TIMEOUT_MS);
                    }),
                  ]);
                  if (flushTimerId !== null) {
                    window.clearTimeout(flushTimerId);
                  }
                }
              }
            } catch (err) {
              console.warn('[ChatRoomPage] pre-send TV snapshot read failed:', err);
            }
            if (
              session.detached ||
              session.userStopped ||
              activeRoomKeyRef.current !== session.roomKey
            ) {
              preserveUnsavedDraft(
                session.userStopped
                  ? '发送在发出前已中止，已为你保留草稿'
                  : '切换房间时消息尚未发出，已为你保留草稿',
                true,
              );
              return;
            }
          }

          await api.sendChatStream(
            {
              channel: targetMode,
              room_key: targetRoomKey,
              room_id: targetMode === 'in_person' ? targetRoomId ?? null : null,
              content: rawContent,
              attachment_ids: attachmentsToSend.map((a) => a.id),
              visible_char_ids: targetVisibleCharIds,
              reply_to_message_id: replyToSend?.id ?? null,
            },
            handleSseEventFactory(optimisticId, session),
            controller.signal,
          );

          if (!session.userSaved) {
            const unconfirmedReason = '服务器未确认收到该消息，已为你保留草稿';
            const detachedOrOther =
              session.detached ||
              session.userStopped ||
              activeRoomKeyRef.current !== session.roomKey;
            if (!detachedOrOther) {
              setMessages((prev) => prev.filter((m) => !(m.id === optimisticId && m._pending)));
              preserveUnsavedDraft(unconfirmedReason, false);
              applyStreamError({ code: 'SEND_UNCONFIRMED', message: unconfirmedReason });
            } else {
              preserveUnsavedDraft(unconfirmedReason, true);
            }
          }
        } catch (err) {
          const code = err instanceof ApiError ? err.code : 'SEND_FAILED';
          const message =
            err instanceof ApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : '发送消息失败';
          const detachedOrOther =
            session.detached ||
            session.userStopped ||
            activeRoomKeyRef.current !== session.roomKey;

          if (detachedOrOther) {
            if (!session.userSaved) {
              const reason = session.userStopped
                ? '发送在确认前已中止，如未发出可点击恢复草稿'
                : message;
              preserveUnsavedDraft(reason, true);
              if (!session.userStopped) {
                pushToast({
                  type: 'error',
                  code,
                  message: session.sendRawContent
                    ? activeRoomKeyRef.current === session.roomKey
                      ? `消息发送失败，已为你保留草稿：${message}`
                      : `消息发送失败，已为原对话保留草稿：${message}`
                    : `消息发送失败：${message}`,
                });
              }
            }
            return;
          }

          // Remove unsaved optimistic user message if request failed before user_saved
          setMessages((prev) => prev.filter((m) => !(m.id === optimisticId && m._pending)));
          preserveUnsavedDraft(message, false);
          applyStreamError({ code, message });
        } finally {
          releaseSendInFlight(session);
          if (session.sendAttemptId) {
            inFlightSendAttemptIds.delete(session.sendAttemptId);
          }
          if (activeSseSessionRef.current === session) {
            activeSseSessionRef.current = null;
            hasActiveSseRef.current = false;
          }
          if (!session.detached && activeRoomKeyRef.current === session.roomKey) {
            const syncDecision = shouldSyncRoomAfterSseEnd({
              detached: session.detached,
              isSameRoom: true,
              userSaved: session.userSaved,
              userStopped: session.userStopped,
              streamEndedNormally: Boolean(session.streamEndedNormally),
              hadDiscardedStreamingDraft,
              needsDirectedSceneSync: Boolean(session.needsDirectedSceneSync),
            });
            const needsSupersededSync = Boolean(session.needsSupersededSync);
            applyStreamDone({ clearSending: true });
            if (syncDecision.shouldSync || needsSupersededSync) {
              session.needsDirectedSceneSync = false;
              session.needsSupersededSync = false;
              void syncLatestRoomStateSilent(session.roomKey, {
                bypassThrottle: syncDecision.bypassThrottle || needsSupersededSync,
              });
            }
          }
        }
      })();

      return true;
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      isInputBlocked,
      sending,
      allowInterruptSend,
      uploadingCount,
      pendingAttachments,
      replyTarget,
      mode,
      roomKey,
      roomId,
      visibleCharIds,
      clearRoomStreamTracking,
      releaseSendInFlight,
      applyStreamError,
      applyStreamDone,
      syncLatestRoomStateSilent,
      handleTvSessionChange,
      pushToast,
    ],
  );

  const handleGenerateMessageImage = useCallback(
    async (msg: TimelineMessage, requestedMode: GenerateImageRequestMode = 'auto') => {
      if (isArchivedDm) {
        pushToast({ type: 'info', message: '该角色当前已停用封存，重新启用后即可生成图片' });
        return;
      }
      if (msg.id <= 0 || msg._streaming || msg.sender_type === 'system_event') return;
      if (generatingImageIdsRef.current.has(msg.id)) return;

      const targetRoomKey = activeRoomKeyRef.current;
      const msgId = msg.id;
      lastImageFailToastByMsgRef.current.delete(msgId);
      generatingImageIdsRef.current.add(msgId);
      setGeneratingImageByMsgId((prev) => ({ ...prev, [msgId]: requestedMode }));

      try {
        const res = await api.generateMessageImage(msgId, requestedMode);
        if (activeRoomKeyRef.current !== targetRoomKey) return;
        if (res.attachment) {
          appendAttachmentToMessage(msgId, res.attachment);
        }
        clearGeneratingImage(msgId);
      } catch (err) {
        if (activeRoomKeyRef.current !== targetRoomKey) return;
        clearGeneratingImage(msgId);
        const code = err instanceof ApiError ? err.code : 'IMAGE_GEN_FAILED';
        const rawMessage =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '生成图片失败';
        const message =
          code === 'ERR_IMAGE_GEN_DISABLED'
            ? rawMessage || '请先在「设置 → 生图引擎」开启生图引擎开关'
            : rawMessage;
        pushImageGenErrorOnce(msgId, { code, message });
      }
    },
    [appendAttachmentToMessage, clearGeneratingImage, isArchivedDm, pushImageGenErrorOnce, pushToast],
  );

  const executeRecall = useCallback(
    async (msg: TimelineMessage) => {
      if (isArchivedDm) {
        pushToast({
          type: 'info',
          message: '该角色当前已停用封存，历史聊天记录处于只读保护，暂不可撤回',
        });
        return;
      }
      if (msg.id <= 0 || busyMsgId !== null) return;
      setBusyMsgId(msg.id);
      try {
        const res = await api.recallMessage(msg.id, true);
        if (Array.isArray(res?.recalled_ids) && res.recalled_ids.length > 0) {
          applyRecalledIdsToRoomState(new Set(res.recalled_ids));
        } else {
          applyRecalledIdsToRoomState(new Set([msg.id]));
          const refreshed = await api.getTimeline({
            room_key: roomKey,
            channel: mode,
            character_id: mode === 'phone' && !isGroup ? target : undefined,
            limit: TIMELINE_PAGE_SIZE,
          });
          setMessages((prev) =>
            mergeTimelineById(
              prev.filter((m) => m.id !== msg.id),
              refreshed,
              { preserveLocalAudio: true, bookmarkedIds: bookmarkedIdsSetRef.current },
            ),
          );
        }
        pushToast({ type: 'success', message: '已撤回该轮消息' });
      } catch (err) {
        pushApiError(err, '撤回消息失败');
      } finally {
        setBusyMsgId(null);
      }
    },
    [
      applyRecalledIdsToRoomState,
      busyMsgId,
      isArchivedDm,
      isGroup,
      mode,
      pushApiError,
      pushToast,
      roomKey,
      target,
    ],
  );

  const handleRequestRecall = useCallback(
    (msg: TimelineMessage) => {
      if (isArchivedDm) {
        pushToast({
          type: 'info',
          message: '该角色当前已停用封存，历史聊天记录处于只读保护，暂不可撤回',
        });
        return;
      }
      if (msg.id <= 0 || busyMsgId !== null || sending) return;
      setRecallConfirmTarget(msg);
    },
    [busyMsgId, isArchivedDm, pushToast, sending],
  );

  const handleMentionSender = useCallback((name: string) => {
    if (!name) return;
    composerHandleRef.current?.appendMention(name);
  }, []);

  const handleRegenerate = useCallback(
    async (msg: TimelineMessage) => {
      if (isArchivedDm) {
        pushToast({ type: 'info', message: '该角色当前已停用封存，重新启用后即可重新生成回复' });
        return;
      }
      if (msg.id <= 0 || sending || busyMsgId !== null) return;
      clearRoomStreamTracking();
      stoppingRef.current = false;
      setStreamError(null);
      setBusyMsgId(msg.id);

      const preRegenMessages = messagesRef.current;
      const snapshotById = new Map<number, TimelineMessage>();
      for (const existing of preRegenMessages) {
        if (existing.id > 0) {
          snapshotById.set(existing.id, existing);
        }
      }
      snapshotById.set(msg.id, msg);

      const initialOriginals =
        msg.sender_type === 'character'
          ? collectBurstSiblingMessages(preRegenMessages, msg)
          : [];
      const initialRemoveIds = new Set(initialOriginals.map((m) => m.id));
      if (initialRemoveIds.size > 0) {
        for (const id of initialRemoveIds) {
          clearGeneratingImage(id);
        }
      } else {
        clearGeneratingImage(msg.id);
      }

      setAirStatus(
        formatTypingStatus([msg.sender_id], charMapRef.current, modeRef.current) ??
          createSelectingAirTypingStatus(modeRef.current),
      );
      setSending(true);
      if (initialRemoveIds.size > 0) {
        setMessages((prev) => prev.filter((m) => !initialRemoveIds.has(m.id)));
      }

      const controller = new AbortController();
      const session: ActiveSseSession = {
        roomKey,
        controller,
        detached: false,
        serverAccepted: false,
        userStopped: false,
        userSaved: true,
        regenerateTargetMsg: msg,
        regenerateOriginalMsgs: initialOriginals,
        regenerateSnapshotById: snapshotById,
        replacementSaved: false,
      };
      activeSseSessionRef.current = session;
      hasActiveSseRef.current = true;

      try {
        await api.regenerateMessageStream(
          msg.id,
          handleSseEventFactory(null, session),
          controller.signal,
        );
      } catch (err) {
        if (session.detached || session.userStopped || activeRoomKeyRef.current !== session.roomKey) {
          return;
        }
        restoreRegenerateOriginalsIfNeeded(session);
        const code = err instanceof ApiError ? err.code : 'REGEN_FAILED';
        const message =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '重新生成失败';
        setStreamError({ code, message, cid: msg.sender_id || null });
        pushToast({ type: 'error', code, message });
      } finally {
        if (activeSseSessionRef.current === session) {
          activeSseSessionRef.current = null;
          hasActiveSseRef.current = false;
        }
        if (!session.detached && activeRoomKeyRef.current === session.roomKey) {
          const syncDecision = shouldSyncRoomAfterSseEnd({
            detached: session.detached,
            isSameRoom: true,
            userSaved: session.userSaved,
            userStopped: session.userStopped,
            streamEndedNormally: Boolean(session.streamEndedNormally),
            needsDirectedSceneSync: Boolean(session.needsDirectedSceneSync),
          });
          restoreRegenerateOriginalsIfNeeded(session);
          const needsSupersededSync = Boolean(session.needsSupersededSync);
          applyStreamDone({ clearSending: true });
          if (syncDecision.shouldSync || needsSupersededSync) {
            session.needsDirectedSceneSync = false;
            session.needsSupersededSync = false;
            void syncLatestRoomStateSilent(session.roomKey, {
              bypassThrottle: syncDecision.bypassThrottle || needsSupersededSync,
            });
          }
          setBusyMsgId(null);
        }
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      isArchivedDm,
      sending,
      busyMsgId,
      roomKey,
      clearRoomStreamTracking,
      clearGeneratingImage,
      restoreRegenerateOriginalsIfNeeded,
      applyStreamDone,
      syncLatestRoomStateSilent,
      pushToast,
    ],
  );

  const handleFollowMovedCharacter = async () => {
    if (!movedNotice) return;
    try {
      await moveUserToRoom(movedNotice.to_room_id);
      navigate(`/room/${encodeURIComponent(movedNotice.to_room_id)}`);
    } catch (err) {
      pushApiError(err, '跟随切换房间失败');
    }
  };

  const assistPresetLabel = useMemo(
    () => getChatAssistPresetMeta(systemConfig?.chat_assist_prompt_preset).shortLabel,
    [systemConfig?.chat_assist_prompt_preset],
  );

  const handleAssistDraft = useCallback(
    async ({
      draft,
      signal,
    }: {
      draft: string;
      signal: AbortSignal;
    }): Promise<{ text: string; mode: 'compose' | 'expand'; preset?: string } | null> => {
      if (isInputBlocked || !roomKey) return null;
      const targetRoomKey = roomKey;
      const originWorldEpoch = worldStateEpochRef.current;
      const replyId = replyTarget?.id && replyTarget.id > 0 ? replyTarget.id : null;
      try {
        const res = await api.chatAssist(
          {
            room_key: targetRoomKey,
            draft,
            reply_to_message_id: replyId,
          },
          signal,
        );
        if (
          signal.aborted ||
          activeRoomKeyRef.current !== targetRoomKey ||
          worldStateEpochRef.current !== originWorldEpoch
        ) {
          return null;
        }
        return {
          text: res.text,
          mode: res.mode,
          preset: res.preset,
        };
      } catch (err) {
        if (
          signal.aborted ||
          activeRoomKeyRef.current !== targetRoomKey ||
          worldStateEpochRef.current !== originWorldEpoch ||
          (err instanceof DOMException && err.name === 'AbortError') ||
          (err instanceof Error && err.name === 'AbortError')
        ) {
          return null;
        }
        pushApiError(err, draft.trim() ? 'AI 扩写失败' : 'AI 帮写失败');
        return null;
      }
    },
    [isInputBlocked, pushApiError, replyTarget?.id, roomKey],
  );

  const renderCuratedBadge = (badge: CuratedBadgeItem) => (
    <div
      key={badge.mutation_id}
      data-testid="memory-curated-badge"
      data-mutation-id={badge.mutation_id}
      className={`mt-1.5 inline-flex flex-wrap items-center gap-1.5 max-w-[88%] sm:max-w-[78%] px-2.5 py-1 rounded-full border text-[11px] leading-snug transition-colors ${
        badge.undone
          ? 'bg-[#F5F1EA] border-[#E6DDD0] text-[#8C7F74]'
          : 'bg-[#F3F8F4] border-[#D5E6DA] text-[#3F6851]'
      }`}
    >
      {badge.undone ? (
        <>
          <Check className="w-3 h-3 shrink-0 opacity-75" />
          <span>已撤销本次记忆更正</span>
        </>
      ) : (
        <>
          <Brain className="w-3 h-3 shrink-0 text-[#5E836D]" />
          <span className="break-words">已更正记忆 · {badge.summary}</span>
          <button
            type="button"
            data-testid="memory-curate-undo-btn"
            disabled={badge.undoing}
            onClick={() => void handleUndoMemoryCuration(badge.mutation_id)}
            className="ml-0.5 px-1.5 py-0.5 rounded-full bg-white/85 hover:bg-white border border-[#C6DEC9] text-[#2F5B43] hover:text-[#B35B3D] disabled:opacity-50 font-medium transition-colors cursor-pointer shrink-0"
          >
            {badge.undoing ? '撤销中…' : '撤销'}
          </button>
        </>
      )}
    </div>
  );

  const titleText =
    mode === 'in_person'
      ? roomMeta
        ? `${roomMeta.place.name} · ${roomMeta.room.name}`
        : `房间 (${roomId ?? ''})`
      : isGroup
        ? `手机 · ${worldShortName}群聊`
        : `手机 · ${dmChar?.name ?? target ?? '私聊'}`;

  const userDisplayName = systemConfig?.user_persona?.name || '我';

  const activePopoverChar = activePopoverCharId ? charMap.get(activePopoverCharId) ?? null : null;
  const activePopoverOutfit = activePopoverChar ? getEffectiveOutfit(activePopoverChar) : null;
  const dmOutfit = mode === 'phone' && !isGroup && dmChar ? getEffectiveOutfit(dmChar) : null;
  const dmOutfitLabel =
    mode === 'phone' && !isGroup && dmChar
      ? formatOutfitShortLabel(dmOutfit, dmChar.default_routine?.default_outfit)
      : '';
  const dmOutfitLocked = Boolean(dmOutfit?.locked_by_user);

  const activeHeaderToggleNames: string[] = [];
  if (autoPlayVoice) activeHeaderToggleNames.push('语音连播');
  if (defaultExpandThought) activeHeaderToggleNames.push('内心戏默认展开');
  const hasActiveHeaderToggles = activeHeaderToggleNames.length > 0;
  const headerMoreAriaLabel = hasActiveHeaderToggles
    ? `更多聊天选项（已开启：${activeHeaderToggleNames.join('、')}）`
    : '更多聊天选项';

  const TodIcon = effectiveTod === 'night' ? Moon : effectiveTod === 'dusk' ? Sunset : Sun;
  const bannerWeatherLabel = townWeather
    ? townWeather
    : weatherLoaded
      ? '天气待设定'
      : '天气同步中…';

  const composerMentionCandidates = useMemo<ChatMentionCandidate[]>(() => {
    if (mode === 'phone' && !isGroup) return EMPTY_MENTION_CANDIDATES;
    const source = mode === 'in_person' ? presentChars : enabledChars;
    if (source.length === 0) return EMPTY_MENTION_CANDIDATES;
    return source.map((c) => ({
      id: c.id,
      name: c.name,
      aliases: c.aliases,
      avatar_url: c.avatar_url,
      sleep_state: c.sleep_state,
    }));
  }, [mode, isGroup, presentChars, enabledChars]);

  const bookmarkNowDate = useMemo(() => {
    void clockTick;
    return new Date();
  }, [clockTick]);

  const todaySpecialBadges = useMemo(() => {
    if (!townDigest) return [];
    const items: Array<{ key: string; label: string; title?: string }> = [];
    const seen = new Set<string>();
    for (const u of townDigest.upcoming_dates ?? []) {
      if (u.is_today && u.title?.trim()) {
        const clean = u.title.trim();
        if (!seen.has(clean)) {
          seen.add(clean);
          items.push({
            key: `anniv:${u.id || clean}`,
            label: `今天 · ${clean}`,
            title: u.note?.trim() ? `${clean}：${u.note.trim()}` : clean,
          });
        }
      }
    }
    if (townDigest.festival?.trim()) {
      const fest = townDigest.festival.trim();
      if (!seen.has(fest)) {
        seen.add(fest);
        items.push({ key: `fest:${fest}`, label: fest, title: `今日节日 · ${fest}` });
      }
    }
    if (townDigest.solar_term?.trim()) {
      const term = townDigest.solar_term.trim();
      if (!seen.has(term)) {
        seen.add(term);
        items.push({ key: `term:${term}`, label: term, title: `今日节气 · ${term}` });
      }
    }
    return items.slice(0, 2);
  }, [townDigest]);

  const newMessagesBelowCount = useMemo(() => {
    if (!showScrollBottomBtn || scrolledUpAnchorMaxId === null) return 0;
    let count = 0;
    for (const m of messages) {
      if (m.id > scrolledUpAnchorMaxId && !m.recalled_at) {
        count += 1;
      }
    }
    return count;
  }, [showScrollBottomBtn, scrolledUpAnchorMaxId, messages]);

  const hasActiveStreamingBelow = useMemo(
    () => Boolean(sending || messages.some((m) => m._streaming)),
    [sending, messages],
  );

  const showRoomAmbienceBackdrop = Boolean(
    mode === 'in_person' && showRoomBg && showRoomBannerArt && roomBannerUrl,
  );

  return (
    <div
      className={`chat-room-root flex flex-col flex-1 h-full w-full min-w-0 min-h-0 overflow-hidden bg-[#FAF7F2] relative ${
        isDragging ? 'ring-2 ring-inset ring-[#C86D4E]' : ''
      }`}
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {/* Crisp Drag-and-Drop Overlay (pointer-events-none + drag-counter prevents child flicker) */}
      {isDragging && !isInputBlocked && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-2 z-40 rounded-2xl border-2 border-dashed border-[#C86D4E] bg-[#FFFDFA]/90 backdrop-blur-xs flex flex-col items-center justify-center gap-2 text-[#B35B3D] shadow-lg"
        >
          <div className="w-12 h-12 rounded-2xl bg-[#FCEEE8] border border-[#F0D5C8] flex items-center justify-center">
            <ImagePlus className="w-6 h-6" />
          </div>
          <p className="text-sm font-semibold">松开即可添加图片</p>
          <p className="text-xs text-[#8C7F74]">超大图片会自动等比轻量化压缩后上传</p>
        </div>
      )}

      {/* Top Chat Header */}
      <header
        className="relative shrink-0 bg-[#FFFDFA]/95 backdrop-blur border-b border-[#E8E0D5] px-3 sm:px-5 pb-2 z-30"
        style={{ paddingTop: 'max(0.6rem, var(--sat))' }}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <button
              type="button"
              data-testid="chat-back"
              onClick={() =>
                navigate(
                  mode === 'phone' ? '/phone' : roomMeta ? `/town/${roomMeta.place.id}` : '/town',
                )
              }
              aria-label="返回"
              className={`p-2 rounded-xl text-[#6E6259] hover:bg-[#FAF7F2] hover:text-[#2C2520] shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <ArrowLeft className="w-5 h-5" />
            </button>

            {mode === 'phone' && !isGroup && dmChar && (
              isArchivedDm ? (
                <div
                  data-testid={`chat-header-char-pill-${dmChar.id}`}
                  aria-label={`${dmChar.name}（已停用封存）`}
                  className="relative shrink-0 rounded-full opacity-85 grayscale-[20%]"
                >
                  <StorybookAvatar
                    char={dmChar}
                    size={34}
                    showMoodDot={false}
                  />
                </div>
              ) : (
                <button
                  type="button"
                  data-testid={`chat-header-char-pill-${dmChar.id}`}
                  data-outfit-popover-trigger="true"
                  aria-expanded={activePopoverCharId === dmChar.id}
                  aria-haspopup="dialog"
                  aria-label={`查看 ${dmChar.name} 今日穿搭（${dmOutfitLabel}${dmOutfitLocked ? '，已锁定' : ''}）`}
                  onClick={() => handleToggleOutfitPopover(dmChar.id)}
                  title={`${dmChar.name}今日穿搭：${dmOutfitLabel}${dmOutfitLocked ? '（已锁定）' : ''} — 点击查看/换装`}
                  className={`relative shrink-0 cursor-pointer rounded-full transition-shadow ${FOCUS_RING} ${
                    activePopoverCharId === dmChar.id
                      ? 'ring-2 ring-[#C86D4E] ring-offset-1 ring-offset-[#FFFDFA]'
                      : ''
                  }`}
                >
                  <StorybookAvatar
                    char={dmChar}
                    size={34}
                    moodWhisper={dmChar.mood_whisper}
                    showMoodDot={false}
                  />
                  <span
                    aria-hidden="true"
                    className={`pointer-events-none absolute -bottom-0.5 -right-0.5 w-4 h-4 rounded-full border flex items-center justify-center shadow-2xs transition-colors ${
                      activePopoverCharId === dmChar.id
                        ? 'bg-[#C86D4E] border-[#C86D4E] text-white'
                        : dmOutfitLocked
                          ? 'bg-[#EEF2F7] border-[#BFD0E2] text-[#3F5872]'
                          : 'bg-[#FFFDFA] border-[#E8D5C5] text-[#B35B3D]'
                    }`}
                  >
                    <Shirt className="w-2.5 h-2.5" />
                  </span>
                </button>
              )
            )}

            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5 min-w-0">
                {mode === 'in_person' ? (
                  <MapPin className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
                ) : (
                  <Smartphone className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                )}
                <h1
                  data-testid="chat-title"
                  className="text-sm sm:text-base font-semibold text-[#2C2520] truncate"
                >
                  {titleText}
                </h1>
                {mode === 'in_person' && (
                  <span
                    data-testid="chat-header-ambience-pill"
                    title={`${TOD_LABELS[effectiveTod]}${clockInfo.timeText ? ` · ${clockInfo.timeText}` : ''}${townWeather ? ` · ${townWeather}` : ''}`}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FAF5EC] border border-[#E8DEC9] text-[10.5px] font-medium text-[#6B5D51] shrink min-w-0 max-w-[92px] sm:max-w-[180px]"
                  >
                    <TodIcon className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span className="hidden sm:inline shrink-0">{TOD_LABELS[effectiveTod]}</span>
                    {townWeather ? (
                      <>
                        <span className="hidden sm:inline text-[#C9BAA9] shrink-0" aria-hidden="true">·</span>
                        <span className="truncate">{townWeather}</span>
                      </>
                    ) : (
                      <span className="truncate sm:hidden">{TOD_LABELS[effectiveTod]}</span>
                    )}
                  </span>
                )}
              </div>

              {mode === 'phone' && !isGroup && dmChar && (() => {
                if (!dmChar.enabled) {
                  return (
                    <div
                      data-testid="chat-header-presence"
                      className="flex items-center gap-1.5 mt-0.5 text-[11px] text-[#6E6259] min-w-0"
                    >
                      <span
                        className="w-2 h-2 rounded-full shrink-0 bg-[#9C8F84]"
                        aria-hidden="true"
                      />
                      <span className="truncate">
                        {CHARACTER_ARCHIVE_COPY.archivedDmPresenceLabel}
                      </span>
                    </div>
                  );
                }
                const dmSleep = getSleepBadgeMeta(dmChar.sleep_state);
                const dmLoc = `${dmChar.place_name || worldName}${dmChar.room_name ? ` · ${dmChar.room_name}` : ''}`;
                const dmMood = dmChar.mood_whisper?.trim() || '';
                const dmTransitTargetLabel = dmActiveTransit
                  ? dmActiveTransit.to_room_name?.trim() ||
                    findRoomMeta(places, dmActiveTransit.to_room_id)?.room.name?.trim() ||
                    dmActiveTransit.to_room_id
                  : '';
                const dmTransitRemSec = dmActiveTransit
                  ? computeTransitRemainingSec(
                      dmActiveTransit.arrive_at,
                      walkNowMs,
                      dmActiveTransit.duration_ms,
                    )
                  : null;
                const dmTransitIsDressing = isTransitDressing(
                  dmActiveTransit,
                  walkNowMs > 0 ? walkNowMs : Date.now(),
                );
                return (
                  <div
                    data-testid="chat-header-presence"
                    className="flex items-center gap-1.5 mt-0.5 text-[11px] text-[#6E6259] min-w-0"
                  >
                    {dmActiveTransit ? (
                      <>
                        {dmTransitIsDressing ? (
                          <Shirt
                            className="w-3 h-3 text-[#C86D4E] shrink-0"
                            aria-hidden="true"
                          />
                        ) : (
                          <Footprints
                            className="w-3 h-3 text-[#C86D4E] shrink-0"
                            aria-hidden="true"
                          />
                        )}
                        <span className="truncate font-medium text-[#9E4F34] tabular-nums">
                          {formatTransitHeadingVerb(
                            [dmActiveTransit],
                            dmTransitTargetLabel,
                            walkNowMs,
                            '正赶往',
                          )}{' '}
                          · 约 {dmTransitRemSec} 秒
                        </span>
                      </>
                    ) : (
                      <>
                        <span
                          className={`w-2 h-2 rounded-full shrink-0 ${dmSleep.dotCls}`}
                          title={dmSleep.label}
                        />
                        <span className="truncate">
                          {dmLoc}
                          {dmChar.activity_text ? ` · ${dmChar.activity_text}` : ''}
                        </span>
                      </>
                    )}
                    {dmMood && (
                      <span
                        data-testid="chat-header-mood-whisper"
                        title={dmMood}
                        className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-[#FDF3EC] border border-[#F0D9C8] text-[10px] text-[#9E5238] truncate max-w-[120px] sm:max-w-[200px] shrink-0"
                      >
                        {dmMood}
                      </span>
                    )}
                  </div>
                );
              })()}
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {isTvRoom && (
              <button
                type="button"
                data-testid="chat-tv-toggle"
                aria-pressed={tvPanelOpen}
                aria-label={
                  tvPanelOpen
                    ? '收起电视面板'
                    : tvSession?.is_open
                      ? '展开电视面板（电视开着）'
                      : '打开房间电视'
                }
                title={
                  tvPanelOpen
                    ? '收起电视面板（保持电视开启）'
                    : tvSession?.is_open
                      ? '展开电视面板（电视开着）'
                      : '打开房间电视'
                }
                onClick={() => void handleToggleTvPanel()}
                className={`relative min-w-9 min-h-9 px-2 sm:px-2.5 py-2 inline-flex items-center justify-center gap-1 rounded-xl border transition-colors cursor-pointer ${FOCUS_RING} ${
                  tvPanelOpen
                    ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
                    : tvSession?.is_open
                      ? 'bg-[#FDF4EE] hover:bg-[#FCEEE8] border-[#E8B8A2] text-[#B35B3D]'
                      : 'bg-[#FAF7F2] hover:bg-[#FCEEE8] border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D]'
                }`}
              >
                <Tv className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="hidden sm:inline text-xs font-medium whitespace-nowrap">电视</span>
                {tvSession?.is_open && !tvPanelOpen && (
                  <span
                    data-testid="chat-tv-open-indicator"
                    aria-hidden="true"
                    className="pointer-events-none absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-[#C86D4E] ring-2 ring-[#FDF4EE]"
                  />
                )}
              </button>
            )}

            <button
              type="button"
              data-testid="chat-search-toggle"
              aria-expanded={searchOpen}
              aria-label="搜索本房间聊天记录"
              title="搜索本房间聊天记录"
              onClick={() => {
                setHeaderMoreOpen(false);
                setSearchOpen((v) => !v);
              }}
              className={`min-w-9 min-h-9 p-2 inline-flex items-center justify-center rounded-xl border transition-colors cursor-pointer ${FOCUS_RING} ${
                searchOpen
                  ? 'bg-[#FCEEE8] border-[#F0D5C8] text-[#B35B3D]'
                  : 'bg-[#FAF7F2] hover:bg-[#FCEEE8] border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D]'
              }`}
            >
              <Search className="w-4 h-4" aria-hidden="true" />
            </button>

            <div ref={moreMenuContainerRef} className="relative">
              <button
                ref={moreMenuTriggerRef}
                id={moreMenuTriggerId}
                type="button"
                data-testid="chat-header-more-btn"
                aria-haspopup="menu"
                aria-expanded={headerMoreOpen}
                aria-controls={headerMoreOpen ? moreMenuId : undefined}
                aria-label={headerMoreAriaLabel}
                title={headerMoreAriaLabel}
                onClick={() => setHeaderMoreOpen((v) => !v)}
                onKeyDown={(e) => {
                  if (
                    (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') &&
                    !headerMoreOpen
                  ) {
                    e.preventDefault();
                    moreMenuEnterFocusRef.current = true;
                    setHeaderMoreOpen(true);
                  }
                }}
                className={`relative min-w-9 min-h-9 p-2 inline-flex items-center justify-center rounded-xl border transition-colors cursor-pointer ${FOCUS_RING} ${
                  headerMoreOpen
                    ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
                    : 'bg-[#FAF7F2] hover:bg-[#FCEEE8] border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D]'
                }`}
              >
                <MoreHorizontal className="w-4 h-4" aria-hidden="true" />
                {hasActiveHeaderToggles && (
                  <span
                    data-testid="chat-header-more-indicator"
                    aria-hidden="true"
                    className={`pointer-events-none absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-[#C86D4E] ring-2 ${
                      headerMoreOpen ? 'ring-[#FCEEE8]' : 'ring-[#FAF7F2]'
                    }`}
                  />
                )}
              </button>

              {headerMoreOpen && (
                <div
                  ref={moreMenuPanelRef}
                  id={moreMenuId}
                  role="menu"
                  aria-labelledby={moreMenuTriggerId}
                  data-testid="chat-header-more-menu"
                  onKeyDown={handleHeaderMoreMenuKeyDown}
                  className="absolute right-0 top-full mt-1.5 z-30 w-64 max-w-[calc(100vw-1.5rem)] rounded-2xl bg-[#FFFDFA] border border-[#E6DDD0] shadow-[0_12px_36px_rgba(44,37,32,0.14)] p-1.5 space-y-0.5"
                >
                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={autoPlayVoice}
                    data-testid="chat-autoplay-voice-toggle"
                    onClick={() => setAutoPlayVoice((v) => !v)}
                    className={`w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl text-left transition-colors cursor-pointer ${FOCUS_RING} ${
                      autoPlayVoice
                        ? 'bg-[#FDF4EE] hover:bg-[#FAE9DF]'
                        : 'hover:bg-[#FAF5EC]'
                    }`}
                  >
                    <div className="flex items-start gap-2.5 min-w-0">
                      <Volume2
                        className={`w-4 h-4 shrink-0 mt-0.5 ${
                          autoPlayVoice ? 'text-[#C86D4E]' : 'text-[#8C7F74]'
                        }`}
                        aria-hidden="true"
                      />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-[#2C2520]">语音连播</div>
                        <div className="text-[11px] text-[#8C7F74] leading-snug">
                          {autoPlayVoice
                            ? '已开启 · 语音就绪后自动依次播报'
                            : '已关闭 · 连续回复时自动播报语音'}
                        </div>
                      </div>
                    </div>
                    <span
                      aria-hidden="true"
                      className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                        autoPlayVoice
                          ? 'bg-[#C86D4E] border-[#B95F40]'
                          : 'bg-[#EDE6DC] border-[#DDD2C4]'
                      }`}
                    >
                      <span
                        className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow-2xs transition-transform ${
                          autoPlayVoice ? 'translate-x-[18px]' : 'translate-x-0.5'
                        }`}
                      />
                    </span>
                  </button>

                  <button
                    type="button"
                    role="menuitemcheckbox"
                    aria-checked={defaultExpandThought}
                    data-testid="chat-thought-default-toggle"
                    onClick={() => setDefaultExpandThought((v) => !v)}
                    className={`w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl text-left transition-colors cursor-pointer ${FOCUS_RING} ${
                      defaultExpandThought
                        ? 'bg-[#FDF4EE] hover:bg-[#FAE9DF]'
                        : 'hover:bg-[#FAF5EC]'
                    }`}
                  >
                    <div className="flex items-start gap-2.5 min-w-0">
                      <Sparkles
                        className={`w-4 h-4 shrink-0 mt-0.5 ${
                          defaultExpandThought ? 'text-[#C86D4E]' : 'text-[#8C7F74]'
                        }`}
                        aria-hidden="true"
                      />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-[#2C2520]">内心戏默认展开</div>
                        <div className="text-[11px] text-[#8C7F74] leading-snug">
                          {defaultExpandThought
                            ? '已开启 · 默认展开每条内心独白'
                            : '已折叠 · 可在每条消息按需点开'}
                        </div>
                      </div>
                    </div>
                    <span
                      aria-hidden="true"
                      className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                        defaultExpandThought
                          ? 'bg-[#C86D4E] border-[#B95F40]'
                          : 'bg-[#EDE6DC] border-[#DDD2C4]'
                      }`}
                    >
                      <span
                        className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow-2xs transition-transform ${
                          defaultExpandThought ? 'translate-x-[18px]' : 'translate-x-0.5'
                        }`}
                      />
                    </span>
                  </button>

                  {mode === 'in_person' && (
                    <button
                      type="button"
                      role="menuitemcheckbox"
                      aria-checked={showRoomBg}
                      data-testid="chat-room-bg-toggle"
                      onClick={() => setShowRoomBg((v) => !v)}
                      className={`w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl text-left transition-colors cursor-pointer ${FOCUS_RING} ${
                        showRoomBg
                          ? 'bg-[#FDF4EE] hover:bg-[#FAE9DF]'
                          : 'hover:bg-[#FAF5EC]'
                      }`}
                    >
                      <div className="flex items-start gap-2.5 min-w-0">
                        <ImageIcon
                          className={`w-4 h-4 shrink-0 mt-0.5 ${
                            showRoomBg ? 'text-[#C86D4E]' : 'text-[#8C7F74]'
                          }`}
                          aria-hidden="true"
                        />
                        <div className="min-w-0">
                          <div className="text-xs font-semibold text-[#2C2520]">房间氛围底纹</div>
                          <div className="text-[11px] text-[#8C7F74] leading-snug">
                            {showRoomBg
                              ? '已开启 · 消息区顶部柔和水彩底纹'
                              : '已关闭 · 纯净暖纸对话背景'}
                          </div>
                        </div>
                      </div>
                      <span
                        aria-hidden="true"
                        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                          showRoomBg
                            ? 'bg-[#C86D4E] border-[#B95F40]'
                            : 'bg-[#EDE6DC] border-[#DDD2C4]'
                        }`}
                      >
                        <span
                          className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow-2xs transition-transform ${
                            showRoomBg ? 'translate-x-[18px]' : 'translate-x-0.5'
                          }`}
                        />
                      </span>
                    </button>
                  )}

                  <div role="separator" className="my-1 border-t border-[#EFE8DC]" />

                  {mode === 'phone' && !isGroup && dmChar && (
                    <button
                      type="button"
                      role="menuitem"
                      data-testid="chat-more-dm-outfit"
                      disabled={isArchivedDm}
                      onClick={() => {
                        if (isArchivedDm) return;
                        setHeaderMoreOpen(false);
                        handleOpenOutfitPopover(dmChar.id);
                      }}
                      className={`w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl text-left transition-colors ${FOCUS_RING} ${
                        isArchivedDm
                          ? 'opacity-55 cursor-not-allowed'
                          : 'hover:bg-[#FAF5EC] cursor-pointer'
                      }`}
                    >
                      <div className="flex items-start gap-2.5 min-w-0">
                        <Shirt
                          className={`w-4 h-4 shrink-0 mt-0.5 ${
                            isArchivedDm ? 'text-[#8C7F74]' : 'text-[#C86D4E]'
                          }`}
                          aria-hidden="true"
                        />
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                            <span>查看今日穿搭</span>
                            {isArchivedDm ? (
                              <span className="inline-flex items-center px-1.5 py-0.5 leading-none rounded-full bg-[#EFEAE2] border border-[#DDD4C7] text-[10px] font-medium text-[#594F46]">
                                只读封存
                              </span>
                            ) : (
                              dmOutfitLocked && (
                                <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 leading-none rounded-full bg-[#EEF2F7] border border-[#D3DFEC] text-[10px] font-medium text-[#3F5872]">
                                  <Lock className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                                  <span>已锁定</span>
                                </span>
                              )
                            )}
                          </div>
                          <div className="text-[11px] text-[#6E6259] truncate">
                            {isArchivedDm ? '已停用封存，重新启用后可快捷换装' : dmOutfitLabel}
                          </div>
                        </div>
                      </div>
                    </button>
                  )}

                  <button
                    type="button"
                    role="menuitem"
                    data-testid="chat-prompt-inspector-btn"
                    onClick={() => {
                      setHeaderMoreOpen(false);
                      navigate('/prompt');
                    }}
                    className={`w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl text-left hover:bg-[#FAF5EC] transition-colors cursor-pointer ${FOCUS_RING}`}
                  >
                    <div className="flex items-start gap-2.5 min-w-0">
                      <Eye className="w-4 h-4 shrink-0 mt-0.5 text-[#8C7F74]" aria-hidden="true" />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-[#2C2520]">提示词透视</div>
                        <div className="text-[11px] text-[#8C7F74] leading-snug">
                          查看最近一次对话的上下文构成
                        </div>
                      </div>
                    </div>
                    <ArrowUpRight className="w-3.5 h-3.5 text-[#A3978C] shrink-0" aria-hidden="true" />
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Unified Single-Row Presence & Today's Outfit Strip for In-Person Rooms & Phone Group */}
        {(mode === 'in_person' || isGroup) && (
          <div
            data-testid="chat-header-presence"
            className="mt-1.5 flex flex-nowrap items-center gap-1.5 overflow-x-auto no-scrollbar py-1 -my-0.5 px-0.5 -mx-0.5 sm:pl-10 min-w-0"
          >
            {presentChars.length > 0 ? (
              presentChars.map((ch) => {
                const sleepMeta = getSleepBadgeMeta(ch.sleep_state);
                const outfit = getEffectiveOutfit(ch);
                const outfitLabel = formatOutfitShortLabel(
                  outfit,
                  ch.default_routine?.default_outfit,
                );
                const isLocked = Boolean(outfit?.locked_by_user);
                const incomingWalk =
                  mode === 'in_person' && ch.room_id !== roomId
                    ? incomingTransitByCharId.get(ch.id)
                    : undefined;
                const groupWalk = isGroup ? activePhoneTransitByCharId.get(ch.id) : undefined;
                const groupWalkRoomName = groupWalk
                  ? groupWalk.to_room_name?.trim() ||
                    findRoomMeta(places, groupWalk.to_room_id)?.room.name?.trim() ||
                    groupWalk.to_room_id
                  : '';
                const groupWalkSec = groupWalk
                  ? computeTransitRemainingSec(
                      groupWalk.arrive_at,
                      walkNowMs,
                      groupWalk.duration_ms,
                    )
                  : null;
                const activityHint = incomingWalk
                  ? formatIncomingTransitPillHint(incomingWalk, walkNowMs)
                  : groupWalk
                    ? isTransitDressing(groupWalk, walkNowMs > 0 ? walkNowMs : Date.now())
                      ? formatIncomingTransitPillHint(groupWalk, walkNowMs)
                      : `正赶往 ${groupWalkRoomName} · ${groupWalkSec}s`
                    : ch.activity_text || (sleepMeta.isAsleep ? '正在休息' : '在房间里');
                const moodText = ch.mood_whisper?.trim() || '';
                const isSelected = activePopoverCharId === ch.id;
                return (
                  <button
                    key={ch.id}
                    type="button"
                    data-testid={`chat-header-char-pill-${ch.id}`}
                    data-outfit-popover-trigger="true"
                    aria-expanded={isSelected}
                    aria-haspopup="dialog"
                    onClick={() => handleToggleOutfitPopover(ch.id)}
                    title={`${ch.name}（${sleepMeta.label}）· ${activityHint}${moodText ? ` · ${moodText}` : ''} · 今日穿搭：${outfitLabel}${isLocked ? '（已锁定）' : ''} — 点击查看/换装`}
                    className={`shrink-0 inline-flex items-center gap-1.5 pl-1 pr-2 py-0.5 rounded-full border text-xs transition-colors cursor-pointer ${FOCUS_RING} ${
                      isSelected
                        ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#2C2520] ring-1 ring-[#C86D4E]/20'
                        : 'bg-[#FAF7F2] hover:bg-[#F5EFE6] border-[#E6DCD0] text-[#2C2520]'
                    }`}
                  >
                    <StorybookAvatar char={ch} size={22} moodWhisper={ch.mood_whisper} />
                    <span className="font-semibold text-xs shrink-0 whitespace-nowrap">
                      {ch.name}
                    </span>
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${sleepMeta.dotCls}`}
                      aria-label={sleepMeta.label}
                    />
                    <span className="text-[11px] text-[#6E6259] truncate max-w-[96px] sm:max-w-[150px] tabular-nums">
                      {activityHint}
                    </span>
                    {moodText && (
                      <span
                        data-testid="chat-header-mood-whisper"
                        className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-[#FDF3EC] border border-[#F0D9C8] text-[10px] text-[#9E5238] truncate max-w-[84px] sm:max-w-[130px] shrink-0"
                      >
                        {moodText}
                      </span>
                    )}
                    <span
                      className={`inline-flex items-center gap-0.5 pl-1.5 ml-0.5 border-l shrink-0 ${
                        isSelected
                          ? 'border-[#E6B8A3] text-[#B35B3D]'
                          : 'border-[#E6DCD0] text-[#B35B3D]/85'
                      }`}
                    >
                      <Shirt className="w-3 h-3 shrink-0" aria-hidden="true" />
                      {isLocked && (
                        <Lock
                          className="w-2.5 h-2.5 shrink-0 text-[#3F5872]"
                          aria-label="已锁定今日穿搭"
                        />
                      )}
                    </span>
                  </button>
                );
              })
            ) : incomingTransits.length > 0 ? (() => {
              const allIncomingDressing = incomingTransits.every((t) =>
                isTransitDressing(t, walkNowMs > 0 ? walkNowMs : Date.now()),
              );
              return (
                <span className="shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FDF6EF] border border-[#F1DDD0] text-[11px] text-[#8E4B2E] max-w-full">
                  {allIncomingDressing ? (
                    <Shirt className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  ) : (
                    <Footprints className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  )}
                  <span className="truncate">
                    {formatIncomingTransitsHeadline(incomingTransits, charMap, walkNowMs)}…
                  </span>
                </span>
              );
            })() : (
              <span className="shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] text-[#8C7F74]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#C2B5A7]" />
                <span>{isGroup ? '群聊 · 暂无成员' : '当面聊 · 房间里目前只有你'}</span>
              </span>
            )}
          </div>
        )}

        {/* Expandable In-Room Quick Search Bar */}
        {searchOpen && (
          <search
            data-testid="chat-search-bar"
            aria-label="房内聊天搜索"
            className="mt-2 pt-2 border-t border-[#EFE8DC] space-y-2"
          >
            <form
              onSubmit={handleRoomSearchSubmit}
              className="flex items-center gap-1.5 max-w-3xl mx-auto"
            >
              <label htmlFor={searchInputId} className="sr-only">
                搜索当前房间消息关键词
              </label>
              <div className="relative flex-1 min-w-0">
                <Search
                  className="w-3.5 h-3.5 text-[#9C8F84] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                  aria-hidden="true"
                />
                <input
                  ref={searchInputRef}
                  id={searchInputId}
                  type="search"
                  enterKeyHint="search"
                  data-testid="chat-search-input"
                  value={searchQuery}
                  onChange={(e) => {
                    const nextVal = e.target.value;
                    setSearchQuery(nextVal);
                    if (!nextVal.trim() && (searchSubmitted || searchError)) {
                      roomSearchSeqRef.current += 1;
                      setSubmittedSearchQuery('');
                      setSearchResults([]);
                      setSearchError(null);
                      setSearchSubmitted(false);
                      setSearchingRoom(false);
                    }
                  }}
                  onKeyDown={handleSearchInputKeyDown}
                  onCompositionStart={() => {
                    searchComposingRef.current = true;
                  }}
                  onCompositionEnd={(e) => {
                    searchComposingRef.current = false;
                    searchLastCompEndRef.current = e.timeStamp;
                  }}
                  onBlur={() => {
                    searchComposingRef.current = false;
                  }}
                  placeholder="搜索本房间聊天记录…"
                  className={`w-full pl-8 ${
                    searchQuery || searchSubmitted ? 'pr-8' : 'pr-3'
                  } py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E5DACB] text-base sm:text-xs text-[#2C2520] placeholder:text-[#A3978C] [&::-webkit-search-cancel-button]:appearance-none ${FOCUS_RING}`}
                />
                {(searchQuery || searchSubmitted) && (
                  <button
                    type="button"
                    data-testid="chat-search-clear-btn"
                    onClick={handleClearRoomSearch}
                    aria-label="清空搜索词"
                    title="清空搜索词"
                    className={`absolute right-1.5 top-1/2 -translate-y-1/2 w-6 h-6 inline-flex items-center justify-center rounded-full text-[#9C8F84] hover:text-[#2C2520] hover:bg-[#ECE3D6] transition-colors cursor-pointer ${FOCUS_RING}`}
                  >
                    <X className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
              <button
                type="submit"
                disabled={searchingRoom}
                className={`px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-medium shrink-0 transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                {searchingRoom ? '搜索中…' : '搜索'}
              </button>
              <button
                type="button"
                data-testid="chat-search-close-btn"
                onClick={() => setSearchOpen(false)}
                aria-label="关闭搜索栏"
                title="关闭搜索栏"
                className={`px-2 py-1.5 inline-flex items-center gap-1 rounded-xl border border-[#E8E0D5] bg-[#FFFDFA] text-[#6E6259] hover:text-[#2C2520] hover:bg-[#F5EFE6] text-xs font-medium shrink-0 transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">关闭</span>
              </button>
            </form>

            {(searchError || (searchSubmitted && Boolean(submittedSearchQuery))) && (
              <div
                data-testid="chat-search-results"
                className="max-w-3xl mx-auto rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] max-h-48 overflow-y-auto divide-y divide-[#EFE8DC] tide-thin-scrollbar"
              >
                {searchError ? (
                  <p className="px-3 py-2 text-xs text-[#9E2F2A]">{searchError}</p>
                ) : searchingRoom ? (
                  <div className="px-3 py-2.5 flex items-center gap-2 text-xs text-[#8C7F74]">
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                    <span>正在检索包含「{submittedSearchQuery}」的对话…</span>
                  </div>
                ) : searchResults.length === 0 ? (
                  <p className="px-3 py-2.5 text-xs text-[#8C7F74]">
                    未找到包含「{submittedSearchQuery}」的消息
                  </p>
                ) : (
                  searchResults.map((item) => {
                    const hitSenderName =
                      item.sender_type === 'user'
                        ? userDisplayName
                        : item.sender_name ||
                          charMap.get(item.sender_id)?.name ||
                          item.sender_id;
                    const snippet = buildHighlightedSnippetParts(
                      item.content,
                      submittedSearchQuery,
                      { beforeChars: 28, afterChars: 68 },
                    );
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => {
                          setSearchOpen(false);
                          void handleJumpToMessage(item.id);
                        }}
                        className={`w-full text-left px-3 py-2 hover:bg-[#FCEEE8]/70 transition-colors cursor-pointer ${FOCUS_RING}`}
                      >
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <span className="font-semibold text-[#534A43] truncate">
                            {hitSenderName}
                          </span>
                          <span className="text-[10px] text-[#9C8F84] shrink-0">
                            {item.created_at
                              ? new Date(item.created_at).toLocaleString('zh-CN', {
                                  month: 'numeric',
                                  day: 'numeric',
                                  hour: '2-digit',
                                  minute: '2-digit',
                                })
                              : ''}
                          </span>
                        </div>
                        <p className="text-xs text-[#433A33] leading-relaxed break-words line-clamp-2 mt-0.5">
                          {snippet.prefix}
                          {snippet.before}
                          {snippet.match && (
                            <mark className="bg-[#FCE3D6] text-[#8E3C21] rounded px-0.5 font-semibold">
                              {snippet.match}
                            </mark>
                          )}
                          {snippet.after}
                          {snippet.suffix}
                        </p>
                      </button>
                    );
                  })
                )}
              </div>
            )}
          </search>
        )}
      </header>

      {/* Main Workspace Area: stable wrapper preserves messageListRef, ResizeObserver, audio & composer across TV toggles */}
      <div
        className={
          showTvPanel
            ? 'flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden'
            : 'flex-1 min-h-0 flex flex-col overflow-hidden'
        }
      >
        {showTvPanel && roomId && (
          <div
            data-testid="chat-tv-pane"
            className="shrink-0 max-w-full max-h-[54dvh] overflow-y-auto border-b border-[#E8E0D5]/80 px-2.5 pt-2 pb-2 lg:max-h-none lg:w-[430px] xl:w-[480px] lg:border-b-0 lg:border-r lg:p-3"
          >
            <TvPlayerPanel
              roomId={roomId}
              worldId={tvTargetWorldId ?? undefined}
              session={tvSession}
              config={tvConfig}
              isMobile={isMobileViewport}
              onSessionChange={handleTvSessionChange}
              onClosePanel={handleCloseTvPanel}
              onTimeReportRef={tvTimeReportRef}
            />
          </div>
        )}

        <div className="flex-1 min-w-0 min-h-0 flex flex-col">
      {/* Archived Phone DM Read-Only Banner */}
      {isArchivedDm && dmChar && (
        <div
          data-testid="phone-archived-dm-banner"
          role="status"
          className="shrink-0 px-3 sm:px-5 py-2.5 bg-[#F5F1EA] border-b border-[#E2D9CB] flex flex-wrap sm:flex-nowrap items-center justify-between gap-x-3 gap-y-2 text-xs text-[#594F46]"
        >
          <div className="flex items-start sm:items-center gap-2 min-w-[180px] flex-1">
            <PauseCircle
              className="w-4 h-4 text-[#7A6E63] shrink-0 mt-0.5 sm:mt-0"
              aria-hidden="true"
            />
            <span className="min-w-0 break-words leading-relaxed">
              {formatArchivedDmBannerText(dmChar.name)}
            </span>
          </div>
          <button
            type="button"
            data-testid="phone-archived-banner-reenable-btn"
            disabled={isReenablingDm}
            aria-busy={isReenablingDm || undefined}
            onClick={() => void handleReenableDmChar()}
            className={`inline-flex items-center justify-center gap-1.5 min-h-8 px-3 py-1 rounded-xl bg-[#B35B3D] hover:bg-[#9E4B30] disabled:opacity-60 text-white text-xs font-semibold whitespace-nowrap shrink-0 ml-auto cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
          >
            {isReenablingDm ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
            ) : (
              <PlayCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span>
              {isReenablingDm
                ? CHARACTER_ARCHIVE_COPY.enablingLabel
                : CHARACTER_ARCHIVE_COPY.enableActionLabel}
            </span>
          </button>
        </div>
      )}

      {/* 3A Auto-Gift Added Undo Micro-Banner */}
      {giftUndoBanners.length > 0 && (
        <div className="shrink-0">
          {giftUndoBanners.map((banner) => (
            <div
              key={banner.id}
              data-testid="chat-gift-undo-banner"
              data-item-id={banner.id}
              role="status"
              className="px-3 sm:px-5 py-2 bg-[#FFF8F2] border-b border-[#F1DFD2] flex flex-wrap items-center justify-between gap-2 text-xs text-[#4A3B32]"
            >
              <div className="flex items-center gap-2 min-w-0">
                <Gift className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" />
                <span className="break-words">
                  已为 <strong className="font-semibold text-[#2C2520]">{banner.character_name}</strong>{' '}
                  收入新衣：<strong className="font-semibold text-[#B35B3D]">{banner.item_name}</strong>
                  {banner.worn_now ? '（并已换上）' : ''}
                </span>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  data-testid="chat-gift-undo-btn"
                  disabled={banner.undoing}
                  onClick={() => void handleUndoGiftBanner(banner)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#FCEEE8] border border-[#E6CFC0] text-[#9E4F34] font-semibold disabled:opacity-50 transition-colors cursor-pointer"
                >
                  {banner.undoing ? (
                    <Loader2 className="w-3 h-3 motion-safe:animate-spin" />
                  ) : (
                    <Undo2 className="w-3 h-3" />
                  )}
                  <span>{banner.undoing ? '撤销中…' : '撤销'}</span>
                </button>
                <Link
                  to={
                    banner.character_id
                      ? `/characters?character_id=${encodeURIComponent(banner.character_id)}&section=wardrobe`
                      : '/characters?section=wardrobe'
                  }
                  data-testid="chat-gift-wardrobe-link"
                  className="inline-flex items-center gap-0.5 px-2.5 py-1 rounded-lg bg-[#EEF4F0] hover:bg-[#DFECE3] border border-[#CFE3D6] text-[#3F6B51] font-medium transition-colors"
                >
                  <span>去衣橱</span>
                  <ArrowUpRight className="w-3 h-3" />
                </Link>
                <button
                  type="button"
                  data-testid="chat-gift-undo-close"
                  onClick={() =>
                    setGiftUndoBanners((prev) => prev.filter((b) => b.id !== banner.id))
                  }
                  aria-label="关闭赠衣提示"
                  className="p-1 text-[#8C7F74] hover:text-[#2C2520] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* 2A Non-blocking character moved / walking notice */}
      {followBannerActive && movedNotice && (() => {
          const targetMeta = findRoomMeta(places, movedNotice.to_room_id);
          const toPlaceLabel = movedNotice.to_place_name || targetMeta?.place.name || worldName;
          const toRoomLabel = movedNotice.to_room_name || targetMeta?.room.name || movedNotice.to_room_id;
          const targetLabel = `${toPlaceLabel} · ${toRoomLabel}`;
          const displayMoveReason = formatMoveNoticeReason(movedNotice?.reason);
          const walkSec = followNoticeIsWalking
            ? computeTransitRemainingSec(
                followNoticeArriveAt,
                walkNowMs,
                followNoticeTransit?.duration_ms ?? movedNotice.duration_ms,
              )
            : null;
          const followTransitTarget = followNoticeTransit ?? movedNotice;
          const followNoticeIsDressing =
            followNoticeIsWalking &&
            isTransitDressing(followTransitTarget, walkNowMs > 0 ? walkNowMs : Date.now());
          return (
            <div
              data-testid="chat-follow-banner"
              role="status"
              aria-live="polite"
              className="shrink-0 px-3 sm:px-5 py-2 bg-[#FDF6E9] border-b border-[#EFE0BE] flex flex-wrap sm:flex-nowrap items-center justify-between gap-x-2.5 gap-y-1.5 text-xs text-[#8A5D1F]"
            >
              <div className="flex items-start sm:items-center gap-1.5 min-w-[160px] flex-1">
                {followNoticeIsWalking &&
                  (followNoticeIsDressing ? (
                    <Shirt
                      className="w-3.5 h-3.5 text-[#C86D4E] shrink-0 mt-0.5 sm:mt-0"
                      aria-hidden="true"
                    />
                  ) : (
                    <Footprints
                      className="w-3.5 h-3.5 text-[#C86D4E] shrink-0 mt-0.5 sm:mt-0"
                      aria-hidden="true"
                    />
                  ))}
                <span className="min-w-0 break-words leading-snug tabular-nums">
                  {followNoticeIsWalking
                    ? `${movedNotice.character_name} ${formatTransitHeadingVerb(
                        [followTransitTarget],
                        targetLabel,
                        walkNowMs,
                        '正走向',
                      )}（约 ${walkSec} 秒）...`
                    : `${movedNotice.character_name}刚起身去了 ${targetLabel}${displayMoveReason ? `（${displayMoveReason}）` : ''}`}
                </span>
              </div>
              <div className="flex items-center gap-1.5 shrink-0 ml-auto">
                <button
                  type="button"
                  data-testid="chat-follow-btn"
                  onClick={() => void handleFollowMovedCharacter()}
                  className={`px-3 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] text-white font-medium whitespace-nowrap transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  {followNoticeIsWalking ? '瞬移过去等她' : '一起走过去'}
                </button>
                <button
                  type="button"
                  onClick={() => setMovedNotice(null)}
                  aria-label="忽略"
                  className={`p-1 rounded-lg opacity-70 hover:opacity-100 cursor-pointer ${FOCUS_RING}`}
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          );
        })()}

      {/* Non-blocking incoming character walking toward current room notice */}
      {mode === 'in_person' && incomingTransits.length > 0 && (() => {
          const allIncomingDressing = incomingTransits.every((t) =>
            isTransitDressing(t, walkNowMs > 0 ? walkNowMs : Date.now()),
          );
          const bannerText = formatIncomingTransitsBannerText(
            incomingTransits,
            charMap,
            walkNowMs,
          );
          return (
            <div
              data-testid="chat-incoming-walk-banner"
              role="status"
              aria-live="polite"
              className="shrink-0 px-3 sm:px-5 py-2 bg-[#FDF6EF] border-b border-[#F1DDD0] flex items-start sm:items-center gap-2 text-xs text-[#7D452B]"
            >
              {allIncomingDressing ? (
                <Shirt
                  className="w-3.5 h-3.5 text-[#C86D4E] shrink-0 mt-0.5 sm:mt-0"
                  aria-hidden="true"
                />
              ) : (
                <Footprints
                  className="w-3.5 h-3.5 text-[#C86D4E] shrink-0 mt-0.5 sm:mt-0"
                  aria-hidden="true"
                />
              )}
              <span className="min-w-0 flex-1 break-words leading-snug tabular-nums">
                {bannerText}
              </span>
            </div>
          );
        })()}

      {/* Phone DM / Group active character-in-transit banner */}
      {mode === 'phone' && activePhoneTransits.length > 0 && (() => {
        const resolveRoomLabel = (transit: CharacterTransit): string =>
          transit.to_room_name?.trim() ||
          findRoomMeta(places, transit.to_room_id)?.room.name?.trim() ||
          transit.to_room_id;

        if (!isGroup && dmActiveTransit) {
          const targetRoomId = dmActiveTransit.to_room_id;
          const targetRoomName = resolveRoomLabel(dmActiveTransit);
          const remSec = computeTransitRemainingSec(
            dmActiveTransit.arrive_at,
            walkNowMs,
            dmActiveTransit.duration_ms,
          );
          const subjectName = dmChar?.name || dmActiveTransit.character_name || '她';
          const isMoving = movingToTransitRoomId === targetRoomId;
          return (
            <div className="shrink-0 px-3 sm:px-6 pt-2.5 pb-0.5">
              <div
                data-testid="phone-transit-banner"
                role="status"
                aria-atomic="false"
                className="phone-transit-banner max-w-3xl mx-auto"
              >
                <div className="phone-transit-banner__body">
                  <span className="phone-transit-banner__dot" aria-hidden="true" />
                  <span className="phone-transit-banner__text">
                    {subjectName}{' '}
                    {formatTransitHeadingVerb(
                      [dmActiveTransit],
                      targetRoomName,
                      walkNowMs,
                      '正在赶往',
                    )}
                    <span className="phone-transit-banner__sub tabular-nums" aria-hidden="true">
                      （约 {remSec} 秒后到达）
                    </span>
                  </span>
                </div>
                <button
                  type="button"
                  data-testid="phone-transit-wait-btn"
                  disabled={movingToTransitRoomId !== null}
                  aria-busy={isMoving || undefined}
                  onClick={() => void handleGoWaitForTransit(targetRoomId, targetRoomName)}
                  className="phone-transit-banner__action"
                >
                  {isMoving ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
                  ) : (
                    <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>去 {targetRoomName} 等她</span>
                </button>
              </div>
            </div>
          );
        }

        const towardUser = userRoomId
          ? activePhoneTransits.filter((t) => t.to_room_id === userRoomId)
          : EMPTY_TRANSITS;
        const focusTransits =
          towardUser.length > 0
            ? towardUser
            : activePhoneTransits.filter((t) => t.to_room_id === activePhoneTransits[0].to_room_id);
        const primaryTransit = focusTransits[0];
        if (!primaryTransit) return null;

        const targetRoomId = primaryTransit.to_room_id;
        const targetRoomName = resolveRoomLabel(primaryTransit);
        const otherWalkingCount = activePhoneTransits.length - focusTransits.length;
        const isMoving = movingToTransitRoomId === targetRoomId;
        const waitPronoun = focusTransits.length > 1 ? '她们' : '她';
        const groupSummary = formatMixedPhaseTransitSummary(
          focusTransits,
          targetRoomName,
          charMap,
          walkNowMs > 0 ? walkNowMs : Date.now(),
          {
            walkingVerb: '正在赶往',
            isUserRoom: towardUser.length > 0,
            otherCount: otherWalkingCount,
          },
        );

        return (
          <div className="shrink-0 px-3 sm:px-6 pt-2.5 pb-0.5">
            <div
              data-testid="phone-transit-banner"
              role="status"
              aria-atomic="false"
              className="phone-transit-banner max-w-3xl mx-auto"
            >
              <div className="phone-transit-banner__body">
                <span className="phone-transit-banner__dot" aria-hidden="true" />
                <span className="phone-transit-banner__text">
                  {groupSummary.headline}
                  {groupSummary.etaText && (
                    <span className="phone-transit-banner__sub tabular-nums" aria-hidden="true">
                      {groupSummary.etaText}
                    </span>
                  )}
                </span>
              </div>
              <button
                type="button"
                data-testid="phone-transit-wait-btn"
                disabled={movingToTransitRoomId !== null}
                aria-busy={isMoving || undefined}
                onClick={() => void handleGoWaitForTransit(targetRoomId, targetRoomName)}
                className="phone-transit-banner__action"
              >
                {isMoving ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
                ) : (
                  <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                )}
                <span>去 {targetRoomName} 等{waitPronoun}</span>
              </button>
            </div>
          </div>
        );
      })()}

      {/* Real-time non-blocking schedule updated notice */}
      {scheduleBanner && (() => {
        const headline = scheduleBanner.summary.startsWith(scheduleBanner.character_name)
          ? scheduleBanner.summary
          : `${scheduleBanner.character_name} ${scheduleBanner.summary}`;
        const scheduleQueryParts: string[] = ['section=schedule'];
        if (scheduleBanner.character_id) {
          scheduleQueryParts.push(
            `character_id=${encodeURIComponent(scheduleBanner.character_id)}`,
          );
        }
        if (isValidScheduleDate(scheduleBanner.date)) {
          scheduleQueryParts.push(`date=${encodeURIComponent(scheduleBanner.date)}`);
        }
        const scheduleLinkTo = `/characters?${scheduleQueryParts.join('&')}`;
        return (
          <div
            ref={scheduleBannerElRef}
            data-testid="chat-schedule-updated-banner"
            role="status"
            aria-live="polite"
            aria-atomic="true"
            onMouseEnter={() => {
              scheduleBannerHoverRef.current = true;
              clearScheduleBannerTimers();
              setScheduleBannerFading(false);
              setScheduleBannerPaused(true);
            }}
            onMouseLeave={() => {
              scheduleBannerHoverRef.current = false;
              setScheduleBannerPaused(scheduleBannerFocusRef.current);
            }}
            onFocus={() => {
              scheduleBannerFocusRef.current = true;
              clearScheduleBannerTimers();
              setScheduleBannerFading(false);
              setScheduleBannerPaused(true);
            }}
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                scheduleBannerFocusRef.current = false;
                setScheduleBannerPaused(scheduleBannerHoverRef.current);
              }
            }}
            className={`shrink-0 px-3 sm:px-5 py-2 bg-[#F2F7F4] border-b border-[#D5E6DA] flex flex-wrap items-center justify-between gap-x-2.5 gap-y-1.5 text-xs text-[#2F523E] motion-safe:transition-opacity motion-safe:duration-300 motion-reduce:transition-none ${
              scheduleBannerFading ? 'opacity-0' : 'opacity-100'
            }`}
          >
            <div className="flex items-start sm:items-center gap-2 min-w-0 flex-1">
              <CalendarClock
                className="w-3.5 h-3.5 text-[#4E7A60] shrink-0 mt-0.5 sm:mt-0"
                aria-hidden="true"
              />
              <span className="min-w-0 break-words leading-snug">
                <strong className="font-semibold text-[#244332]">日程已更新：</strong>
                <span>{headline}</span>
              </span>
            </div>
            <div className="flex items-center gap-1.5 shrink-0 ml-auto">
              <Link
                to={scheduleLinkTo}
                data-testid="chat-schedule-updated-link"
                className={`inline-flex items-center gap-0.5 min-h-6 px-2.5 py-1 rounded-lg bg-white hover:bg-[#E7F2EB] border border-[#C6DEC9] text-[#2F5B43] font-semibold transition-colors whitespace-nowrap ${FOCUS_RING}`}
              >
                <span>去日程看</span>
                <ArrowUpRight className="w-3 h-3 shrink-0" aria-hidden="true" />
              </Link>
              <button
                type="button"
                data-testid="chat-schedule-updated-close"
                onClick={handleDismissScheduleBanner}
                aria-label="关闭日程更新提示"
                className={`min-w-6 min-h-6 inline-flex items-center justify-center p-1 rounded-lg text-[#456454] hover:text-[#244332] hover:bg-[#E4EFE8] transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        );
      })()}

      {/* Real-time non-blocking directed scene delegation banner */}
      {directedSceneBanner && (() => {
        const isSameInPersonRoom = Boolean(
          mode === 'in_person' && roomId && directedSceneBanner.roomId === roomId,
        );
        const canSpectateRoom = Boolean(
          directedSceneBanner.roomId && !isSameInPersonRoom,
        );
        const actionPhrase =
          directedSceneBanner.transport === 'phone' || !directedSceneBanner.roomId
            ? '联系'
            : isSameInPersonRoom
              ? '当面联系'
              : directedSceneBanner.roomName
                ? `去「${directedSceneBanner.roomName}」找`
                : '去房间找';

        return (
          <div
            key={directedSceneBanner.id}
            data-testid="chat-directed-scene-banner"
            data-scene-id={directedSceneBanner.sceneId}
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className="shrink-0 px-3 sm:px-5 py-2 bg-[#FDF6EC] border-b border-[#EBD6BC] flex flex-col sm:flex-row sm:flex-wrap sm:items-center sm:justify-between gap-2 text-xs text-[#5C3A1D]"
          >
            <div className="flex items-start sm:items-center gap-2 min-w-0 sm:min-w-[220px] sm:flex-1">
              <Send
                className="w-3.5 h-3.5 text-[#B35B3D] shrink-0 mt-0.5 sm:mt-0"
                aria-hidden="true"
              />
              <span className="min-w-0 flex-1 break-words leading-snug">
                <strong className="font-semibold text-[#472A12]">委托互动已发起：</strong>
                <span>
                  已请 {directedSceneBanner.initiatorName} {actionPhrase}{' '}
                  {directedSceneBanner.targetName}
                </span>
              </span>
              <button
                type="button"
                data-testid="chat-directed-scene-close-mobile"
                onClick={() => setDirectedSceneBanner(null)}
                aria-label="关闭委托互动提示"
                className={`sm:hidden shrink-0 -mr-1 -mt-0.5 min-w-7 min-h-7 inline-flex items-center justify-center p-1 rounded-lg text-[#6E4B2D] hover:text-[#472A12] hover:bg-[#F3E5D4] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 pl-5.5 sm:pl-0 sm:shrink-0 sm:ml-auto">
              {canSpectateRoom && directedSceneBanner.roomId && (
                <Link
                  to={`/room/${encodeURIComponent(directedSceneBanner.roomId)}`}
                  data-testid="chat-directed-scene-room-link"
                  className={`inline-flex items-center gap-1 min-h-8 sm:min-h-7 px-2.5 py-1 rounded-lg bg-[#E9F2EC] hover:bg-[#DCECE1] border border-[#C6DEC9] text-[#2F5B43] font-semibold motion-safe:transition-colors whitespace-nowrap ${FOCUS_RING}`}
                >
                  <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                  <span>前往该场景旁观</span>
                  <ArrowUpRight className="w-3 h-3 shrink-0" aria-hidden="true" />
                </Link>
              )}
              <Link
                to="/memoir?tab=backstage"
                data-testid="chat-directed-scene-backstage-link"
                className={`inline-flex items-center gap-0.5 min-h-8 sm:min-h-7 px-2.5 py-1 rounded-lg bg-white hover:bg-[#FAF0E4] border border-[#E2C9AE] text-[#8A4428] font-semibold motion-safe:transition-colors whitespace-nowrap ${FOCUS_RING}`}
              >
                <span>去小剧场查看</span>
                <ArrowUpRight className="w-3 h-3 shrink-0" aria-hidden="true" />
              </Link>
              <button
                type="button"
                data-testid="chat-directed-scene-close"
                onClick={() => setDirectedSceneBanner(null)}
                aria-label="关闭委托互动提示"
                className={`hidden sm:inline-flex min-w-7 min-h-7 items-center justify-center p-1 rounded-lg text-[#6E4B2D] hover:text-[#472A12] hover:bg-[#F3E5D4] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        );
      })()}

      {/* Compact empty-room info when conversation already has messages (when empty, room-scene-empty-card handles this richly) */}
      {mode === 'in_person' && presentChars.length === 0 && incomingTransits.length === 0 && messages.length > 0 && (
        <div className="shrink-0 mx-4 mt-3 px-4 py-3 rounded-2xl bg-white border border-[#E8E0D5] flex flex-wrap items-center justify-between gap-2 text-xs text-[#6E6259]">
          <span>此刻房间里只有你一个人，可以去手机上联系她，或去看看其他房间。</span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => navigate('/phone')}
              className="px-3 py-1.5 rounded-xl bg-[#FCEEE8] text-[#B35B3D] font-medium cursor-pointer"
            >
              打开手机
            </button>
            <button
              type="button"
              onClick={() => navigate('/town')}
              className="px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259] cursor-pointer"
            >
              回{worldShortName}地图
            </button>
          </div>
        </div>
      )}

      {/* Message List + Watercolor Room Ambience Layer + Floating Scroll-to-Bottom Button */}
      <div className="relative flex-1 min-h-0 flex flex-col overflow-hidden">
        {showRoomAmbienceBackdrop && roomBannerUrl && (
          <div
            data-testid="chat-room-bg-ambience"
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 h-56 sm:h-64 z-0 overflow-hidden select-none"
          >
            <img
              src={roomBannerUrl}
              alt=""
              decoding="async"
              onError={() =>
                setFailedBannerUrls((prev) => ({ ...prev, [roomBannerUrl]: true }))
              }
              className="w-full h-full object-cover object-center opacity-[0.11] scale-[1.02]"
            />
            <div className={`absolute inset-0 ${TOD_AMBIENCE_TINT_CLS[effectiveTod]}`} />
            <div className="absolute inset-0 bg-gradient-to-b from-transparent via-[#FAF7F2]/55 to-[#FAF7F2]" />
          </div>
        )}
        <div
          ref={messageListRef}
          onScroll={handleMessageListScroll}
          className="relative z-10 flex-1 min-h-0 overflow-y-auto overscroll-y-contain px-3 sm:px-6 py-4 space-y-4"
        >
          <div ref={messageListContentRef} className="max-w-3xl mx-auto w-full space-y-4">
            {!loadingTimeline && messages.length > 0 && hasMoreHistory && (
              <div className="flex justify-center pb-1">
                <button
                  type="button"
                  data-testid="chat-load-older-btn"
                  disabled={loadingOlder}
                  onClick={() => void handleLoadOlderHistory()}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#FFFDFA] hover:bg-[#FCEEE8] border border-[#E6DAC9] hover:border-[#EBC5B3] text-xs font-medium text-[#6E6259] hover:text-[#B35B3D] shadow-xs disabled:opacity-55 transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  {loadingOlder ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" />
                  ) : (
                    <ChevronUp className="w-3.5 h-3.5" />
                  )}
                  <span>{loadingOlder ? '正在加载更早消息…' : '加载更早消息'}</span>
                </button>
              </div>
            )}
          {loadingTimeline ? (
            <div className="py-12 flex items-center justify-center gap-2 text-xs text-[#9C8F84]">
              <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" />
              <span>正在加载对话记录…</span>
            </div>
          ) : messages.length === 0 ? (
            /* Empty state — NO fake AI opening greeting per spec */
            <div data-testid="chat-empty-state" className="w-full">
              {mode === 'in_person' ? (
                /* Scheme A Storybook Empty-Room Scene Card */
                <section
                  data-testid="room-scene-empty-card"
                  className="rounded-3xl overflow-hidden bg-[#FFFDFA] border border-[#E8E0D5] shadow-[0_6px_24px_rgba(44,37,32,0.06)]"
                >
                  {/* Watercolor Room Banner with Soft Badges */}
                  <div className="relative h-44 sm:h-56 w-full overflow-hidden bg-gradient-to-br from-[#F3E6D6] via-[#FAF3E8] to-[#E6EFE9]">
                    {showRoomBannerArt && roomBannerUrl ? (
                      <>
                        <img
                          data-testid="room-scene-banner-img"
                          src={roomBannerUrl}
                          alt={`${roomMeta?.room.name || '房间'}手绘氛围图`}
                          className="w-full h-full object-cover object-center"
                          onError={() =>
                            setFailedBannerUrls((prev) => ({ ...prev, [roomBannerUrl]: true }))
                          }
                        />
                        <div className="absolute inset-0 bg-gradient-to-b from-[#1E1712]/25 via-[#1E1712]/10 to-[#FFFDFA]" />
                      </>
                    ) : (
                      <>
                        <div className="absolute -top-12 -right-10 w-48 h-48 rounded-full bg-[#F5D7C4]/45 blur-2xl pointer-events-none" />
                        <div className="absolute -bottom-10 -left-10 w-44 h-44 rounded-full bg-[#D7E6DC]/50 blur-2xl pointer-events-none" />
                      </>
                    )}

                    {/* Top Overlaid Soft Badges */}
                    <div className="absolute top-3 inset-x-3 sm:inset-x-4 flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FFFDFA]/88 backdrop-blur-xs border border-[#E8E0D5]/80 text-[11px] font-semibold text-[#534A43] shadow-xs">
                        <MapPin className="w-3 h-3 text-[#5E836D] shrink-0" />
                        <span>{roomMeta?.place.name || worldName}</span>
                      </span>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          data-testid="room-scene-tod-badge"
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FFFDFA]/88 backdrop-blur-xs border border-[#E8E0D5]/80 text-[11px] font-medium text-[#534A43] shadow-xs"
                        >
                          <TodIcon className="w-3 h-3 text-[#C86D4E] shrink-0" />
                          <span>
                            {TOD_LABELS[effectiveTod]}
                            {clockInfo.timeText ? ` · ${clockInfo.timeText}` : ''}
                          </span>
                        </span>
                        <span
                          data-testid="room-scene-weather-badge"
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FFFDFA]/88 backdrop-blur-xs border border-[#E8E0D5]/80 text-[11px] font-medium text-[#3F5872] shadow-xs max-w-[165px]"
                        >
                          <CloudSun className="w-3 h-3 text-[#5E836D] shrink-0" />
                          <span className="truncate">{bannerWeatherLabel}</span>
                        </span>
                        {todaySpecialBadges.map((badge) => (
                          <span
                            key={badge.key}
                            data-testid="room-scene-today-special-badge"
                            title={badge.title}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FFF7E2]/92 backdrop-blur-xs border border-[#E9CF8E]/90 text-[11px] font-semibold text-[#8C5B16] shadow-xs max-w-[175px]"
                          >
                            <Sparkles className="w-3 h-3 text-[#C78D30] shrink-0" aria-hidden="true" />
                            <span className="truncate">{badge.label}</span>
                          </span>
                        ))}
                      </div>
                    </div>

                    {/* Bottom Overlaid Room Name & Description */}
                    <div className="absolute bottom-0 inset-x-0 px-4 sm:px-5 pb-3 pt-10 bg-gradient-to-t from-[#FFFDFA] via-[#FFFDFA]/88 to-transparent">
                      <h2 className="text-lg sm:text-xl font-bold text-[#2C2520] tracking-tight truncate">
                        {roomMeta?.room.name || titleText}
                      </h2>
                      {roomMeta?.room.description && (
                        <p className="text-xs text-[#6E6259] line-clamp-2 mt-0.5 leading-relaxed">
                          {roomMeta.room.description}
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Scene Body: Present Characters OR Empty Room Directory */}
                  <div className="p-4 sm:p-5 space-y-4">
                    {presentChars.length > 0 ? (
                      <>
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-[#6E6259]">
                            {stationaryPresentChars.length === 0
                              ? incomingTransits.length > 0 &&
                                incomingTransits.every((t) =>
                                  isTransitDressing(t, walkNowMs > 0 ? walkNowMs : Date.now()),
                                )
                                ? `正在穿衣准备过来 · ${presentChars.length} 位角色`
                                : `正在走来 · ${presentChars.length} 位角色`
                              : incomingChars.length > 0
                                ? `此刻在房间里 · ${stationaryPresentChars.length} 位（另有 ${incomingChars.length} 位${
                                    incomingChars.every((c) =>
                                      isTransitDressing(
                                        incomingTransitByCharId.get(c.id),
                                        walkNowMs > 0 ? walkNowMs : Date.now(),
                                      ),
                                    )
                                      ? '正在穿衣准备过来'
                                      : '正在走来'
                                  }）`
                                : `此刻在房间里 · ${presentChars.length} 位角色`}
                          </span>
                          <span className="inline-flex items-center gap-1 text-[11px] text-[#9C8F84]">
                            <Clock className="w-3 h-3" />
                            <span>实时状态与今日穿搭</span>
                          </span>
                        </div>

                        <div
                          className={`grid grid-cols-1 ${
                            presentChars.length > 1 ? 'sm:grid-cols-2' : ''
                          } gap-3.5`}
                        >
                          {presentChars.map((ch) => {
                            const sleepMeta = getSleepBadgeMeta(ch.sleep_state);
                            const outfit = getEffectiveOutfit(ch);
                            const outfitThumb = resolveWardrobeImageUrl(outfit);
                            const outfitTitle = outfit?.name?.trim() || '今日穿搭';
                            const outfitSummary =
                              outfit?.description?.trim() ||
                              ch.default_routine?.default_outfit?.trim() ||
                              '点击下方查看完整穿搭或挑选新衣换上';
                            const incomingWalk =
                              ch.room_id !== roomId ? incomingTransitByCharId.get(ch.id) : undefined;
                            const activityText = incomingWalk
                              ? formatIncomingTransitActivityText(incomingWalk, walkNowMs)
                              : ch.activity_text?.trim() ||
                                (sleepMeta.isAsleep ? '正在安安静静地休息' : '正在房间里待着');

                            return (
                              <div
                                key={ch.id}
                                data-testid={`room-scene-char-card-${ch.id}`}
                                className="rounded-2xl bg-[#FAF7F2]/80 border border-[#EAE0D3] p-3.5 sm:p-4 flex flex-col justify-between gap-3"
                              >
                                <div className="space-y-2.5">
                                  <div className="flex items-start gap-3">
                                    <StorybookAvatar char={ch} size={54} />
                                    <div className="min-w-0 flex-1 space-y-1">
                                      <div className="flex flex-wrap items-center gap-1.5">
                                        <span className="text-base font-bold text-[#2C2520] truncate">
                                          {ch.name}
                                        </span>
                                        <span
                                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-semibold ${sleepMeta.badgeCls}`}
                                        >
                                          <span
                                            className={`w-1.5 h-1.5 rounded-full ${sleepMeta.dotCls}`}
                                          />
                                          <span>{sleepMeta.label}</span>
                                        </span>
                                      </div>

                                      <div className="rounded-xl bg-[#FFFDFA] border border-[#EFE8DC] px-2.5 py-1.5 text-xs text-[#433A33] leading-relaxed break-words">
                                        <span className="text-[#9C8F84] mr-1">此刻：</span>
                                        <span>{activityText}</span>
                                      </div>
                                    </div>
                                  </div>

                                  {/* Outfit Preview Strip */}
                                  <div className="flex items-start gap-2.5 rounded-xl bg-[#FFFDFA] border border-[#EFE8DC] p-2.5">
                                    {outfitThumb ? (
                                      <button
                                        type="button"
                                        onClick={() =>
                                          setLightbox({
                                            src: outfitThumb,
                                            alt: `${ch.name} · ${outfitTitle}`,
                                            caption: [outfitTitle, outfit?.description]
                                              .filter(Boolean)
                                              .join(' — '),
                                          })
                                        }
                                        aria-label={`查看${ch.name}穿搭参考图`}
                                        className="w-14 h-14 rounded-xl overflow-hidden border border-[#E8E0D5] bg-[#F5EFE6] shrink-0 cursor-zoom-in"
                                      >
                                        <img
                                          src={outfitThumb}
                                          alt={outfitTitle}
                                          className="w-full h-full object-cover"
                                        />
                                      </button>
                                    ) : (
                                      <div className="w-11 h-11 rounded-xl bg-[#FDF5EF] border border-[#F2DDD0] text-[#C86D4E] flex items-center justify-center shrink-0">
                                        <Shirt className="w-5 h-5" />
                                      </div>
                                    )}

                                    <div className="min-w-0 flex-1 space-y-0.5">
                                      <div className="flex items-center gap-1.5 min-w-0">
                                        <span className="text-xs font-semibold text-[#2C2520] truncate">
                                          {outfitTitle}
                                        </span>
                                        {outfit?.locked_by_user && (
                                          <Lock
                                            className="w-3 h-3 text-[#3F5872] shrink-0"
                                            aria-label="已锁定今日穿搭"
                                          />
                                        )}
                                      </div>
                                      <p className="text-[11px] text-[#6E6259] line-clamp-2 leading-relaxed">
                                        {outfitSummary}
                                      </p>
                                    </div>
                                  </div>
                                </div>

                                <div className="flex items-center justify-between gap-2 pt-0.5">
                                  <button
                                    type="button"
                                    data-testid={`room-scene-outfit-btn-${ch.id}`}
                                    data-outfit-popover-trigger="true"
                                    onClick={() => handleOpenOutfitPopover(ch.id)}
                                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F6DCD0] border border-[#F0CFC0] text-xs font-semibold text-[#B35B3D] transition-colors cursor-pointer"
                                  >
                                    <Shirt className="w-3.5 h-3.5" />
                                    <span>查看 / 换装</span>
                                  </button>

                                  {presentChars.length > 1 && (
                                    <button
                                      type="button"
                                      onClick={() => composerHandleRef.current?.appendMention(ch.name)}
                                      className={`px-2.5 py-1.5 rounded-xl bg-[#FFFDFA] hover:bg-[#F4EFE6] border border-[#E8E0D5] text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] transition-colors cursor-pointer ${FOCUS_RING}`}
                                    >
                                      @{ch.name}
                                    </button>
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>

                        <p className="text-center text-xs text-[#9C8F84] pt-1">
                          {stationaryPresentChars.length === 0
                            ? incomingTransits.length > 0 &&
                              incomingTransits.every((t) =>
                                isTransitDressing(t, walkNowMs > 0 ? walkNowMs : Date.now()),
                              )
                              ? '直接发消息，她会整理好立刻过来和你对话～'
                              : '直接发消息，她会立刻推门进来和你对话～'
                            : '由你发出第一句话开启今天的对话，也可以直接发送图片或赠送新衣。'}
                        </p>
                      </>
                    ) : incomingTransits.length > 0 ? (() => {
                      const allIncomingDressing = incomingTransits.every((t) =>
                        isTransitDressing(t, walkNowMs > 0 ? walkNowMs : Date.now()),
                      );
                      return (
                        <div className="rounded-2xl bg-[#FDF6EF] border border-[#F1DDD0] px-4 py-3.5 text-center space-y-1">
                          <p className="text-sm font-semibold text-[#7D452B]">
                            {formatIncomingTransitsHeadline(incomingTransits, charMap, walkNowMs, {
                              includeEta: true,
                            })}
                          </p>
                          <p className="text-xs text-[#9A654A] leading-relaxed">
                            {allIncomingDressing
                              ? '直接发消息，她会整理好立刻过来和你对话～'
                              : '直接发消息，她会立刻推门进来和你对话～'}
                          </p>
                        </div>
                      );
                    })() : (
                      /* Nobody in this room: gentle message + full town character locator */
                      <div className="space-y-4">
                        <div className="rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] px-4 py-3.5 text-center space-y-1">
                          <p className="text-sm font-semibold text-[#2C2520]">
                            房间里现在很安静，暂时没人在这儿
                          </p>
                          <p className="text-xs text-[#8C7F74] leading-relaxed">
                            看看{worldShortName}里的大家此刻分别在哪个房间，点一下就能直接走过去找她。
                          </p>
                        </div>

                        {enabledChars.length > 0 && (
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                            {enabledChars.map((ch) => {
                              const sleepMeta = getSleepBadgeMeta(ch.sleep_state);
                              const charRoomMeta = findRoomMeta(places, ch.room_id);
                              const locPlace =
                                ch.place_name || charRoomMeta?.place.name || worldName;
                              const locRoom =
                                ch.room_name || charRoomMeta?.room.name || ch.room_id || '未知房间';
                              const isMoving = movingToCharId === ch.id;

                              return (
                                <div
                                  key={ch.id}
                                  className="flex items-center justify-between gap-3 p-3 rounded-2xl bg-[#FAF7F2]/80 border border-[#EAE0D3]"
                                >
                                  <div className="flex items-center gap-2.5 min-w-0 flex-1">
                                    <StorybookAvatar char={ch} size={40} />
                                    <div className="min-w-0 flex-1">
                                      <div className="flex items-center gap-1.5">
                                        <span className="text-sm font-bold text-[#2C2520] truncate">
                                          {ch.name}
                                        </span>
                                        <span
                                          className={`w-2 h-2 rounded-full shrink-0 ${sleepMeta.dotCls}`}
                                          title={sleepMeta.label}
                                        />
                                      </div>
                                      <div className="text-[11px] font-medium text-[#5E836D] truncate">
                                        {locPlace} · {locRoom}
                                      </div>
                                      {ch.activity_text && (
                                        <div className="text-[11px] text-[#8C7F74] truncate mt-0.5">
                                          {ch.activity_text}
                                        </div>
                                      )}
                                    </div>
                                  </div>

                                  {ch.room_id && (
                                    <button
                                      type="button"
                                      data-testid={`room-empty-goto-${ch.id}`}
                                      disabled={movingToCharId !== null}
                                      onClick={() => void handleGoToCharacter(ch)}
                                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shrink-0 transition-colors cursor-pointer"
                                    >
                                      {isMoving ? (
                                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" />
                                      ) : (
                                        <ArrowRight className="w-3.5 h-3.5" />
                                      )}
                                      <span>去找她</span>
                                    </button>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        )}

                        <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                          <button
                            type="button"
                            onClick={() => navigate('/phone')}
                            className="px-3.5 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F6DCD0] text-[#B35B3D] text-xs font-medium transition-colors cursor-pointer"
                          >
                            打开手机联系她
                          </button>
                          <button
                            type="button"
                            onClick={() => navigate('/town')}
                            className="px-3.5 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2EBE0] border border-[#E8E0D5] text-[#6E6259] text-xs font-medium transition-colors cursor-pointer"
                          >
                            回{worldShortName}地图
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </section>
              ) : (
                /* Phone Empty State */
                <div className="py-16 text-center space-y-2 max-w-sm mx-auto">
                  <div className="w-11 h-11 rounded-2xl bg-white border border-[#E8E0D5] mx-auto flex items-center justify-center text-[#C86D4E]">
                    <Sparkles className="w-5 h-5" />
                  </div>
                  <p className="text-sm font-medium text-[#2C2520]">还没有手机消息</p>
                  <p className="text-xs text-[#8C7F74] leading-relaxed">
                    {isArchivedDm
                      ? CHARACTER_ARCHIVE_COPY.archivedDmEmptyHint
                      : blockedSameRoom
                        ? '她就在你身边，点下方按钮直接去房间面对面聊吧。'
                        : '由你发出第一句话开启今天的对话，也可以直接发送图片。'}
                  </p>
                </div>
              )}
            </div>
          ) : (
            messages.map((msg, idx) => {
              const isUser = msg.sender_type === 'user';
              const senderChar = !isUser ? charMap.get(msg.sender_id) : undefined;
              const senderName = isUser ? userDisplayName : senderChar?.name ?? msg.sender_id;
              const thoughtKey = String(msg.id);
              const isThoughtOpen =
                thoughtKey in expandedThoughts
                  ? expandedThoughts[thoughtKey]
                  : defaultExpandThought;
              const prevDateKey =
                idx > 0 ? getLocalDateKey(messages[idx - 1]?.created_at, tz) : null;
              const currDateKey = getLocalDateKey(msg.created_at, tz);
              const showDateBookmark = Boolean(currDateKey && (idx === 0 || currDateKey !== prevDateKey));
              const dateBookmarkLabel =
                showDateBookmark && currDateKey
                  ? formatStorybookDateBookmark(currDateKey, bookmarkNowDate, tz)
                  : null;
              const historyGapLabel =
                idx > 0
                  ? computeHistoryGapBetween(messages[idx - 1]?.created_at, msg.created_at)
                  : null;
              const showStandaloneHistoryDivider = Boolean(historyGapLabel && !showDateBookmark);
              const msgBadges = badgesByMsgId.get(msg.id) ?? [];
              const bubbleTypingLabel =
                !isUser && msg._streaming && recentlyWokenCharIds[msg.sender_id]
                  ? '揉揉眼睛醒来中…'
                  : undefined;

              return (
                <Fragment key={msg.id}>
                  {showDateBookmark && dateBookmarkLabel && (
                    <div
                      data-testid="chat-date-bookmark"
                      data-date-key={currDateKey ?? undefined}
                      role="separator"
                      aria-label={
                        historyGapLabel
                          ? `${dateBookmarkLabel}，距上次对话已过 ${historyGapLabel}`
                          : dateBookmarkLabel
                      }
                      className="flex items-center gap-3 py-1.5 select-none"
                    >
                      <span
                        className="h-px flex-1 bg-gradient-to-r from-transparent via-[#E2D5C3] to-[#D9C7B0]"
                        aria-hidden="true"
                      />
                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#FFFDFA] border border-[#E5D7C4] text-[11px] font-medium text-[#756456] shadow-[0_1px_4px_rgba(44,37,32,0.04)] whitespace-nowrap">
                        <CalendarDays className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        <span>{dateBookmarkLabel}</span>
                        {historyGapLabel && (
                          <span className="text-[10.5px] font-normal text-[#9A897A]">
                            · 距上次 {historyGapLabel}
                          </span>
                        )}
                      </span>
                      <span
                        className="h-px flex-1 bg-gradient-to-l from-transparent via-[#E2D5C3] to-[#D9C7B0]"
                        aria-hidden="true"
                      />
                    </div>
                  )}

                  {showStandaloneHistoryDivider && historyGapLabel && (
                    <div
                      data-testid="chat-history-divider"
                      role="separator"
                      aria-label={`以上为历史消息，距上次已过 ${historyGapLabel}`}
                      className="flex items-center gap-3 py-1.5 select-none"
                    >
                      <span
                        className="h-px flex-1 bg-gradient-to-r from-transparent via-[#E0D4C4] to-[#D9CBB8]"
                        aria-hidden="true"
                      />
                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#FAF5EC] border border-[#E6DAC9] text-[11px] font-medium text-[#8C7A6B] shadow-[0_1px_3px_rgba(44,37,32,0.03)] whitespace-nowrap">
                        <Clock className="w-3 h-3 text-[#C86D4E]/80 shrink-0" />
                        <span>以上为历史消息 · 距上次已过 {historyGapLabel}</span>
                      </span>
                      <span
                        className="h-px flex-1 bg-gradient-to-l from-transparent via-[#E0D4C4] to-[#D9CBB8]"
                        aria-hidden="true"
                      />
                    </div>
                  )}

                  <ChatMessageBubble
                    msg={msg}
                    senderName={senderName}
                    senderAvatarChar={senderChar ?? null}
                    onMentionSender={
                      !isUser && senderChar && !isInputBlocked ? handleMentionSender : undefined
                    }
                    typingLabel={bubbleTypingLabel}
                    isThoughtOpen={isThoughtOpen}
                    onToggleThought={handleToggleThought}
                    generatingMode={generatingImageByMsgId[msg.id]}
                    isHighlighted={highlightedMessageId === msg.id}
                    isBookmarked={Boolean(bookmarkedIds[msg.id] || msg.bookmarked)}
                    bookmarkBusy={Boolean(bookmarkBusyByMsgId[msg.id])}
                    audioPlaySignal={audioPlaySignalByMsgId[msg.id] ?? 0}
                    sending={sending}
                    busyMsgId={busyMsgId}
                    readOnlyArchived={isArchivedDm}
                    onRegisterRow={handleRegisterRow}
                    onOpenLightbox={setLightbox}
                    onAudioAssetReady={handleAudioAssetReady}
                    onAudioEnded={handleAudioEnded}
                    onToggleBookmark={handleToggleBookmark}
                    onGenerateImage={handleGenerateMessageImage}
                    onReply={handleStartReply}
                    onInspectPrompt={handleInspectPrompt}
                    onRegenerate={handleRegenerate}
                    onRecall={handleRequestRecall}
                    onJumpToMessage={handleJumpToMessage}
                    tvEnabled={tvEnabled}
                    isInTvRoom={Boolean(
                      isTvRoom &&
                        roomId ===
                          (tvConfigResp?.active_room_id || msg.metadata?.tv_share?.tv_room_id),
                    )}
                    watchingTvShareMessageId={
                      watchingTvShareMessageId === msg.id ? watchingTvShareMessageId : null
                    }
                    onWatchTvShare={handleWatchTvShare}
                    curatedBadgesNode={
                      msgBadges.length > 0
                        ? msgBadges.map((badge) => renderCuratedBadge(badge))
                        : undefined
                    }
                  />
                </Fragment>
              );
            })
          )}

          {tailHistoryGapLabel && (
            <div
              data-testid="chat-history-tail-divider"
              role="separator"
              aria-label={`以上为历史消息，距上次对话已过 ${tailHistoryGapLabel}`}
              className="flex items-center gap-3 pt-2 pb-1 select-none"
            >
              <span
                className="h-px flex-1 bg-gradient-to-r from-transparent via-[#E6DCCF] to-[#DFD3C3]"
                aria-hidden="true"
              />
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#FAF7F2]/90 border border-[#EAE0D2] text-[11px] text-[#948375] whitespace-nowrap">
                <Clock className="w-3 h-3 text-[#B89F8B] shrink-0" />
                <span>以上为历史消息（距上次对话已过 {tailHistoryGapLabel}）</span>
              </span>
              <span
                className="h-px flex-1 bg-gradient-to-l from-transparent via-[#E6DCCF] to-[#DFD3C3]"
                aria-hidden="true"
              />
            </div>
          )}

          {orphanBadges.length > 0 && (
            <div className="flex flex-col items-start">
              {orphanBadges.map((badge) => renderCuratedBadge(badge))}
            </div>
          )}

          {visibleAirStatus && (
            <div
              data-testid="chat-air-typing-status"
              role="status"
              aria-live="polite"
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#FFFDFA]/92 border border-[#EAE0D3] text-xs text-[#7D6E62] shadow-[0_1px_4px_rgba(44,37,32,0.04)]"
            >
              {visibleAirStatus.charIds.length > 0 && (
                <span className="inline-flex items-center -space-x-1.5 shrink-0">
                  {visibleAirStatus.charIds.slice(0, 3).map((cid) => {
                    const ch = charMap.get(cid);
                    return (
                      <StorybookAvatar
                        key={cid}
                        char={
                          ch ?? {
                            id: cid,
                            name: cid,
                            avatar_url: null,
                            sleep_state: 'awake',
                          }
                        }
                        size={20}
                        showMoodDot={false}
                      />
                    );
                  })}
                </span>
              )}
              <BreathingTypingDots />
              <span className="truncate">{visibleAirStatus.label}</span>
            </div>
          )}

          {asleepNoticeLines.length > 0 && (
            <div
              data-testid="chat-asleep-notice"
              role="status"
              className="rounded-2xl bg-[#EEF2F7] border border-[#D4DFEC] px-3.5 sm:px-4 py-2.5 text-xs text-[#3F536B] space-y-2 min-w-0"
            >
              <div className="flex flex-wrap sm:flex-nowrap items-center justify-between gap-2.5 min-w-0">
                <div className="flex items-start sm:items-center gap-2 min-w-0 flex-1 basis-[200px]">
                  <Moon className="w-4 h-4 text-[#6B84A6] shrink-0 mt-0.5 sm:mt-0" aria-hidden="true" />
                  <div className="min-w-0 space-y-0.5 leading-relaxed break-words">
                    {asleepNoticeLines.map((line) => (
                      <p key={line}>{line}</p>
                    ))}
                  </div>
                </div>
                <div className="flex items-center justify-end gap-1.5 shrink-0 ml-auto">
                  {mode === 'in_person' && (
                    <button
                      type="button"
                      data-testid="chat-wake-in-person-btn"
                      disabled={wakingInPerson}
                      aria-busy={wakingInPerson || undefined}
                      onClick={() => void handleWakeInPerson()}
                      className={`min-h-8 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#FFFDFA] hover:bg-[#B85E40] border border-[#DFB6A3] hover:border-[#B85E40] text-[#A85337] hover:text-white text-xs font-semibold shadow-2xs motion-safe:transition-colors whitespace-nowrap cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed ${FOCUS_RING}`}
                    >
                      {wakingInPerson ? (
                        <Loader2
                          className="w-3.5 h-3.5 shrink-0 motion-safe:animate-spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <Sun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                      <span>{wakingInPerson ? '叫醒中…' : '轻轻叫醒她'}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setAsleepNotices([]);
                      setWakeError(null);
                    }}
                    aria-label="关闭睡眠提示"
                    className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1 rounded-md opacity-65 hover:opacity-100 shrink-0 cursor-pointer ${FOCUS_RING}`}
                  >
                    <X className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
              {wakeError && (
                <div
                  data-testid="chat-wake-error"
                  role="alert"
                  className="flex items-center gap-1.5 pt-1.5 border-t border-[#D4DFEC]/80 text-[11px] text-[#A83832] leading-snug break-words"
                >
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{wakeError}</span>
                </div>
              )}
            </div>
          )}

          {/* Scheme B Multi-Character Ambiguous Pending Gift Confirmation Cards */}
          {pendingGifts.length > 0 && (
            <div className="space-y-3">
              {pendingGifts.map((gift) => {
                const catMeta = getWardrobeCategoryMeta(gift.item.category);
                const thumbUrl = resolveWardrobeImageUrl(gift);
                const wearNow = Boolean(pendingWearNowMap[gift.id] ?? gift.wear_immediately);
                const isBusy = busyPendingGiftId === gift.id;
                const candidates =
                  gift.candidate_characters.length > 0
                    ? gift.candidate_characters
                    : presentChars.map((c) => ({ id: c.id, name: c.name }));

                return (
                  <div
                    key={gift.id}
                    data-testid="chat-pending-gift-card"
                    data-pending-id={gift.id}
                    className="rounded-2xl bg-[#FFFDFA] border border-[#E7CBB8] shadow-[0_4px_16px_rgba(200,109,78,0.08)] p-3.5 sm:p-4 space-y-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 text-xs font-bold text-[#9E4F34]">
                        <Gift className="w-4 h-4 text-[#C86D4E] shrink-0" />
                        <span>待确认赠衣 · 请选择收下这件新衣的角色</span>
                      </div>
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded-full border text-[10px] font-semibold ${catMeta.badgeCls}`}
                      >
                        {catMeta.label}
                      </span>
                    </div>

                    <div className="flex items-start gap-3 min-w-0">
                      {thumbUrl ? (
                        <button
                          type="button"
                          data-testid={`pending-gift-thumb-${gift.id}`}
                          onClick={() =>
                            setLightbox({
                              src: thumbUrl,
                              alt: gift.item.name,
                              caption: [gift.item.name, gift.item.description]
                                .filter(Boolean)
                                .join(' — '),
                            })
                          }
                          aria-label={`查看 ${gift.item.name} 参考大图`}
                          className="relative group w-20 h-20 rounded-xl overflow-hidden border border-[#E8E0D5] bg-[#F5EFE6] shrink-0 cursor-zoom-in shadow-xs"
                        >
                          <img
                            src={thumbUrl}
                            alt={gift.item.name}
                            className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                          />
                          <span className="absolute bottom-1 right-1 px-1.5 py-0.5 rounded-md bg-black/55 text-white text-[10px] flex items-center gap-0.5">
                            <Eye className="w-2.5 h-2.5" />
                            <span>大图</span>
                          </span>
                        </button>
                      ) : (
                        <div className="w-16 h-16 rounded-xl bg-[#FDF5EF] border border-[#F2DDD0] text-[#C86D4E] flex items-center justify-center shrink-0">
                          <Shirt className="w-6 h-6" />
                        </div>
                      )}

                      <div className="flex-1 min-w-0 space-y-1">
                        <div className="text-sm font-bold text-[#2C2520] break-words">
                          {gift.item.name}
                        </div>
                        <p className="text-xs text-[#4A4038] leading-relaxed whitespace-pre-wrap break-words">
                          {gift.item.description || '识别到一套新服饰，确认后将自动收录至对应角色衣橱。'}
                        </p>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#F2E6DA]">
                      <label className="inline-flex items-center gap-2 text-xs text-[#433A33] cursor-pointer select-none">
                        <input
                          type="checkbox"
                          data-testid={`pending-gift-wear-now-${gift.id}`}
                          checked={wearNow}
                          disabled={isBusy}
                          onChange={(e) =>
                            setPendingWearNowMap((prev) => ({
                              ...prev,
                              [gift.id]: e.target.checked,
                            }))
                          }
                          className="w-4 h-4 accent-[#C86D4E] rounded cursor-pointer"
                        />
                        <span>同时立即换上</span>
                      </label>

                      <div className="flex flex-wrap items-center gap-1.5">
                        {candidates.map((cand) => (
                          <button
                            key={cand.id}
                            type="button"
                            data-testid={`pending-gift-claim-${cand.id}`}
                            disabled={busyPendingGiftId !== null}
                            onClick={() =>
                              void handleClaimPendingGift(gift, [cand.id], [cand.name])
                            }
                            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F5D9CB] border border-[#EBC4B2] text-[#A44D31] text-xs font-semibold disabled:opacity-50 transition-colors cursor-pointer"
                          >
                            {isBusy && <Loader2 className="w-3 h-3 motion-safe:animate-spin" />}
                            <span>收入 {cand.name}</span>
                          </button>
                        ))}

                        {candidates.length >= 2 && (
                          <button
                            type="button"
                            data-testid="pending-gift-claim-all"
                            disabled={busyPendingGiftId !== null}
                            onClick={() =>
                              void handleClaimPendingGift(
                                gift,
                                candidates.map((c) => c.id),
                                candidates.map((c) => c.name),
                              )
                            }
                            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold disabled:opacity-50 transition-colors cursor-pointer"
                          >
                            {isBusy && <Loader2 className="w-3 h-3 motion-safe:animate-spin" />}
                            <span>{candidates.length === 2 ? '两人都收' : '都收下'}</span>
                          </button>
                        )}

                        <button
                          type="button"
                          data-testid="pending-gift-dismiss"
                          disabled={busyPendingGiftId !== null}
                          onClick={() => void handleDismissPendingGift(gift)}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#EFE8DC] border border-[#E2D8CA] text-[#6E6259] text-xs font-medium disabled:opacity-50 transition-colors cursor-pointer"
                        >
                          <span>忽略</span>
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          </div>
        </div>

        {showScrollBottomBtn && !loadingTimeline && messages.length > 0 && (
          <button
            type="button"
            data-testid="chat-scroll-bottom-btn"
            data-unread-count={newMessagesBelowCount}
            aria-label={
              newMessagesBelowCount > 0
                ? `回到最新消息（有 ${newMessagesBelowCount} 条新消息）`
                : hasActiveStreamingBelow
                  ? '回到最新消息（正在回复中）'
                  : '回到最新消息'
            }
            onClick={handleScrollToBottomClick}
            className={`absolute right-4 sm:right-6 bottom-3 z-20 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border text-xs font-semibold shadow-[0_6px_18px_rgba(44,37,32,0.14)] backdrop-blur-xs transition-colors cursor-pointer ${FOCUS_RING} ${
              newMessagesBelowCount > 0
                ? 'bg-[#C86D4E] hover:bg-[#B35B3D] border-[#B35B3D] text-white'
                : 'bg-[#FFFDFA]/95 hover:bg-[#FCEEE8] border-[#E6D6C7] text-[#B35B3D]'
            }`}
          >
            <ArrowDown className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span className="tabular-nums">
              {newMessagesBelowCount > 0
                ? `${newMessagesBelowCount} 条新消息`
                : hasActiveStreamingBelow
                  ? '正在回复…'
                  : '回到最新'}
            </span>
          </button>
        )}
      </div>

      {/* Inline Upload / Stream Error & Recoverable Unsent Draft Alert */}
      {(uploadError || streamError || (recoverableDraft && !isArchivedDm)) && (
        <div className="shrink-0 px-3 sm:px-6 pb-2">
          <div className="max-w-3xl mx-auto space-y-2">
            {recoverableDraft && !isArchivedDm && (
              <div
                data-testid="chat-recoverable-draft-banner"
                role="status"
                className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-3.5 py-2.5 rounded-2xl bg-[#FDF6E9] border border-[#E8D2AA] text-xs text-[#6E4410]"
              >
                <div className="flex items-start gap-2 min-w-0 flex-1">
                  <Undo2 className="w-4 h-4 shrink-0 mt-0.5 text-[#9F482D]" aria-hidden="true" />
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="font-semibold">
                      {recoverableDraft.status === 'failed'
                        ? '上一条消息未能发出，已为你保留草稿'
                        : '检测到上次离开前有一条未确认发出的草稿'}
                      {recoverableDraft.errorMessage ? `（${recoverableDraft.errorMessage}）` : ''}
                    </div>
                    <p className="text-[11px] text-[#7D5A2A] line-clamp-2 whitespace-pre-wrap break-words">
                      {recoverableDraft.text}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-1.5 shrink-0 self-end sm:self-center">
                  <button
                    type="button"
                    data-testid="chat-recover-draft-btn"
                    onClick={handleRestoreRecoveredDraft}
                    title="若输入框已有新内容，将自动换行合并而不覆盖"
                    className={`px-2.5 py-1 rounded-xl bg-[#9F482D] hover:bg-[#883B23] text-white text-[11px] font-semibold cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    恢复/合并到输入框
                  </button>
                  <button
                    type="button"
                    data-testid="chat-dismiss-recovered-draft-btn"
                    onClick={handleDismissRecoveredDraft}
                    className={`px-2 py-1 rounded-xl bg-white/80 hover:bg-white border border-[#E2C99A] text-[#6E4410] text-[11px] font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    丢弃
                  </button>
                </div>
              </div>
            )}

            {uploadError && (
              <div
                data-testid="chat-upload-error"
                role="alert"
                className="flex items-start justify-between gap-2 px-3.5 py-2.5 rounded-2xl bg-[#FDF0EF] border border-[#F3C4C1] text-xs text-[#9E2F2A]"
              >
                <div className="flex items-start gap-2 min-w-0">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span className="break-words">
                    <strong className="font-mono mr-1">[{uploadError.code}]</strong>
                    {uploadError.message}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setUploadError(null)}
                  className="p-0.5 shrink-0 cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {streamError && (
              <div
                data-testid="chat-stream-error"
                role="alert"
                className="flex items-start justify-between gap-2 px-3.5 py-2.5 rounded-2xl bg-[#FDF0EF] border border-[#F3C4C1] text-xs text-[#9E2F2A]"
              >
                <div className="flex items-start gap-2 min-w-0">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span className="break-words">
                    <strong className="font-mono mr-1">[{streamError.code}]</strong>
                    {streamError.message}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setStreamError(null)}
                  className="p-0.5 shrink-0 cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Composer OR Archived Read-Only Bar OR Same-Room Phone Guard */}
      <footer
        className="shrink-0 bg-white border-t border-[#E8E0D5] px-3 sm:px-6 pt-3"
        style={{ paddingBottom: 'max(0.75rem, var(--sab))' }}
      >
        <div className="max-w-3xl mx-auto w-full">
          {isArchivedDm && dmChar ? (
            <div
              data-testid="phone-archived-dm-footer"
              className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-3.5 sm:p-4 rounded-2xl bg-[#F6F2EB] border border-[#E2D9CB]"
            >
              <div className="flex items-start gap-2.5 min-w-0">
                <PauseCircle
                  className="w-4 h-4 text-[#7A6E63] shrink-0 mt-0.5"
                  aria-hidden="true"
                />
                <div className="text-xs sm:text-sm text-[#2C2520] min-w-0">
                  <div className="font-semibold text-[#3D352E]">
                    {CHARACTER_ARCHIVE_COPY.archivedDmFooterTitle}
                  </div>
                  <p className="text-xs text-[#61564D] mt-0.5 leading-relaxed">
                    {CHARACTER_ARCHIVE_COPY.archivedDmFooterSubtitle}
                  </p>
                </div>
              </div>
              <button
                type="button"
                data-testid="phone-archived-footer-reenable-btn"
                disabled={isReenablingDm}
                aria-busy={isReenablingDm || undefined}
                onClick={() => void handleReenableDmChar()}
                className={`inline-flex items-center justify-center gap-1.5 min-h-9 px-4 py-2 rounded-xl bg-[#B35B3D] hover:bg-[#9E4B30] disabled:opacity-60 text-white text-xs font-semibold shrink-0 whitespace-nowrap cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
              >
                {isReenablingDm ? (
                  <Loader2
                    className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                    aria-hidden="true"
                  />
                ) : (
                  <PlayCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                )}
                <span>
                  {isReenablingDm
                    ? CHARACTER_ARCHIVE_COPY.enablingLabel
                    : CHARACTER_ARCHIVE_COPY.enableActionLabel}
                </span>
              </button>
            </div>
          ) : (
            <ChatComposer
              key={roomKey}
              roomKey={roomKey}
              worldEpoch={worldStateEpoch}
              mode={mode}
              isGroup={isGroup}
              dmCharName={dmChar?.name}
              dmCharRoomName={dmChar?.room_name}
              mentionCandidates={composerMentionCandidates}
              blockedSameRoom={blockedSameRoom}
              guardTargetRoomId={guardTargetRoomId}
              onGotoGuardRoom={handleGotoGuardRoom}
              replyTarget={replyTarget}
              onCancelReply={handleCancelReply}
              pendingAttachments={pendingAttachments}
              onRemovePendingAttachment={handleRemovePendingAttachment}
              onPreviewAttachment={setLightbox}
              uploadingCount={uploadingCount}
              sending={sending}
              allowInterruptSend={allowInterruptSend}
              submittingSend={submittingSend}
              onAssistDraft={handleAssistDraft}
              assistPresetLabel={assistPresetLabel}
              onUploadFiles={handleUploadFiles}
              onSendText={handleSendText}
              onStop={handleStopGeneration}
              fileInputRef={fileInputRef}
              textareaRef={composerInputRef}
              composerHandleRef={composerHandleRef}
            />
          )}
        </div>
      </footer>
        </div>
      </div>

      {/* Shared Native <dialog> Outfit Quick Popover */}
      <OutfitQuickPopover
        open={Boolean(activePopoverChar)}
        onClose={() => setActivePopoverCharId(null)}
        character={activePopoverChar}
        outfit={activePopoverOutfit}
        items={activePopoverChar ? wardrobeItemsByChar[activePopoverChar.id] ?? [] : []}
        loadingItems={Boolean(activePopoverChar && loadingWardrobeCharId === activePopoverChar.id)}
        loadError={wardrobeLoadError}
        onRetryLoad={
          activePopoverChar ? () => void loadWardrobeForChar(activePopoverChar.id, false) : undefined
        }
        locking={Boolean(activePopoverChar && lockingCharId === activePopoverChar.id)}
        onToggleLock={() => {
          if (activePopoverChar) {
            void handleToggleOutfitLock(activePopoverChar);
          }
        }}
        wearingItemId={wearingItemId}
        onQuickWear={(item) => {
          if (activePopoverChar) {
            void handleQuickWearItem(activePopoverChar, item);
          }
        }}
        onOpenLightbox={setLightbox}
        testIds={{
          dialog: 'chat-outfit-popover',
          thumb: 'chat-outfit-popover-thumb',
          lockBtn: 'chat-outfit-lock-btn',
          wearItemPrefix: 'chat-outfit-wear-',
          openWardrobeLink: 'chat-outfit-open-wardrobe',
        }}
      />

      {/* Shared Native <dialog> Recall Confirmation */}
      <ConfirmDialog
        open={recallConfirmTarget !== null}
        title="撤回这条消息？"
        description="撤回这条消息将连带撤回本轮问答，操作无法恢复。"
        confirmLabel="确认撤回"
        cancelLabel="取消"
        danger
        busy={busyMsgId !== null}
        testId="chat-recall-confirm-dialog"
        cancelTestId="chat-recall-confirm-cancel"
        confirmTestId="chat-recall-confirm-ok"
        onCancel={() => setRecallConfirmTarget(null)}
        onConfirm={() => {
          const targetMsg = recallConfirmTarget;
          setRecallConfirmTarget(null);
          if (targetMsg) {
            void executeRecall(targetMsg);
          }
        }}
      />

      {/* Shared Image Lightbox */}
      <ImageLightbox
        src={lightbox?.src ?? null}
        alt={lightbox?.alt}
        caption={lightbox?.caption}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}

