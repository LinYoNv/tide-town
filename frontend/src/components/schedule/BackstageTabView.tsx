import { useMemo } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUpRight,
  Clock,
  Loader2,
  MapPin,
  MessageCircle,
  Play,
  RefreshCw,
  Users,
} from 'lucide-react';
import { StorybookAvatar } from '../StorybookAvatar';
import { DirectedScenesPanel } from './DirectedScenesPanel';
import type { Character, TimelineMessage } from '../../lib/types';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const SAGE_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4C6E5A]';

const BACKSTAGE_SCENE_GAP_MS = 15 * 60 * 1000;

export interface BackstageSceneGroup {
  key: string;
  roomId: string | null;
  roomKey: string;
  startedAt: string;
  endedAt: string;
  participantIds: string[];
  messages: TimelineMessage[];
}

export interface BackstageTabViewProps {
  messages: TimelineMessage[];
  loading?: boolean;
  ticking?: boolean;
  selectedCharId?: string;
  charMap: Map<string, Character>;
  charNameMap: Map<string, string>;
  resolveLocationLabel: (
    roomId?: string | null,
    placeName?: string | null,
    roomName?: string | null,
  ) => string;
  onTriggerTick: () => void | Promise<void>;
  onRefresh: () => void | Promise<void>;
  onDirectedScenesCountChange?: (count: number) => void;
}

function extractBackstageRoomId(msg: TimelineMessage): string | null {
  if (msg.room_id) return msg.room_id;
  if (msg.room_key.startsWith('backstage:')) {
    return msg.room_key.slice('backstage:'.length) || null;
  }
  if (msg.room_key.startsWith('room:')) {
    return msg.room_key.slice('room:'.length) || null;
  }
  return null;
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

function formatClockTime(iso: string): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '';
  return dt.toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** Cluster backstage messages by same room + 15-minute sliding window, newest scene first. */
export function groupBackstageMessages(
  messages: TimelineMessage[],
): BackstageSceneGroup[] {
  const ordered = messages
    .filter((m) => !m.recalled_at)
    .toSorted((a, b) => {
      if (a.seq !== b.seq) return a.seq - b.seq;
      const cmp = (a.created_at || '').localeCompare(b.created_at || '');
      return cmp !== 0 ? cmp : a.id - b.id;
    });

  const groups: BackstageSceneGroup[] = [];
  for (const msg of ordered) {
    const roomId = extractBackstageRoomId(msg);
    const normalizedRoom = roomId || msg.room_key || 'unknown';
    const msgTime = msg.created_at ? new Date(msg.created_at).getTime() : Number.NaN;
    const prevGroup = groups[groups.length - 1];
    const prevLast = prevGroup?.messages[prevGroup.messages.length - 1];
    const prevRoom = prevGroup
      ? prevGroup.roomId || prevGroup.roomKey || 'unknown'
      : null;
    const prevTime = prevLast?.created_at
      ? new Date(prevLast.created_at).getTime()
      : Number.NaN;

    const withinWindow =
      Number.isFinite(msgTime) && Number.isFinite(prevTime)
        ? Math.abs(msgTime - prevTime) <= BACKSTAGE_SCENE_GAP_MS
        : (msg.created_at || '').slice(0, 10) ===
          (prevLast?.created_at || '').slice(0, 10);

    const participantCandidates = [
      ...msg.visible_char_ids,
      ...(msg.sender_type === 'character' && msg.sender_id ? [msg.sender_id] : []),
    ];

    if (prevGroup && prevRoom === normalizedRoom && withinWindow) {
      prevGroup.messages.push(msg);
      prevGroup.endedAt = msg.created_at || prevGroup.endedAt;
      for (const cid of participantCandidates) {
        if (cid && !prevGroup.participantIds.includes(cid)) {
          prevGroup.participantIds.push(cid);
        }
      }
    } else {
      const participants: string[] = [];
      for (const cid of participantCandidates) {
        if (cid && !participants.includes(cid)) {
          participants.push(cid);
        }
      }
      groups.push({
        key: `${normalizedRoom}-${msg.seq || msg.id}-${groups.length}`,
        roomId,
        roomKey: msg.room_key,
        startedAt: msg.created_at,
        endedAt: msg.created_at,
        participantIds: participants,
        messages: [msg],
      });
    }
  }

  return groups.reverse();
}

export function BackstageTabView({
  messages,
  loading = false,
  ticking = false,
  selectedCharId,
  charMap,
  charNameMap,
  resolveLocationLabel,
  onTriggerTick,
  onRefresh,
  onDirectedScenesCountChange,
}: BackstageTabViewProps) {
  const scenes = useMemo(() => groupBackstageMessages(messages), [messages]);

  return (
    <section
      data-testid="backstage-list"
      className="space-y-4 min-w-0"
    >
      <DirectedScenesPanel
        charMap={charMap}
        charNameMap={charNameMap}
        resolveLocationLabel={resolveLocationLabel}
        onScenesCountChange={onDirectedScenesCountChange}
      />

      {/* Compact Light Toolbar */}
      <div className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-2xl px-3.5 sm:px-4 py-3 flex flex-wrap items-center justify-between gap-2.5 min-w-0">
        <div className="flex items-center gap-2.5 min-w-0 flex-1">
          <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center shrink-0">
            <MessageCircle className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <h2 className="text-sm font-bold text-[#2C2520]">离线同房幕后小剧场</h2>
              <span className="px-2 py-0.5 rounded-full bg-[#FAF6F0] border border-[#E8E0D5] text-[10px] font-semibold text-[#6E6259] tabular-nums">
                {scenes.length} 段幕后
              </span>
            </div>
            <p className="text-[11px] text-[#7D7066] leading-snug break-words">
              你离线时，角色清醒同处一室自然发生的日常小片段
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            data-testid="schedule-tick-btn"
            disabled={ticking}
            onClick={() => void onTriggerTick()}
            className={`min-h-8 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#5E836D] hover:bg-[#4D705B] disabled:opacity-55 text-white text-xs font-semibold shadow-2xs motion-safe:transition-colors whitespace-nowrap cursor-pointer ${SAGE_FOCUS_RING}`}
          >
            {ticking ? (
              <Loader2 className="w-3.5 h-3.5 shrink-0 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <Play className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span>{ticking ? '推演中…' : '触发后台生活 Tick'}</span>
          </button>

          <button
            type="button"
            disabled={loading}
            onClick={() => void onRefresh()}
            aria-label="刷新幕后小剧场"
            className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-full bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259] disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`}
              aria-hidden="true"
            />
          </button>
        </div>
      </div>

      {/* Content Area */}
      {loading && scenes.length === 0 ? (
        <div
          className="grid grid-cols-1 md:grid-cols-2 gap-4"
          aria-busy="true"
          aria-label="正在加载幕后小剧场"
        >
          {[1, 2].map((n) => (
            <div
              key={n}
              className="h-36 rounded-3xl bg-[#FFFDFA] border border-[#EAE1D3] motion-safe:animate-pulse"
            />
          ))}
        </div>
      ) : scenes.length === 0 ? (
        <div className="rounded-3xl bg-[#FFFDFA] border border-dashed border-[#DFD2C0] p-8 sm:p-10 text-center space-y-3">
          <div className="w-11 h-11 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] mx-auto flex items-center justify-center">
            <MessageCircle className="w-5 h-5" aria-hidden="true" />
          </div>
          <div className="space-y-1.5">
            <h3 className="text-sm font-bold text-[#2C2520]">还没有离线幕后小剧场</h3>
            <p className="text-xs text-[#6E6259] leading-relaxed max-w-md mx-auto">
              当多位角色清醒且恰好同处一个房间、而你离线超过空闲阈值时，后台生活 Tick 会自动记录角色们的幕后日常；也可以点下方按钮立即检查一次。
            </p>
          </div>
          <button
            type="button"
            disabled={ticking}
            onClick={() => void onTriggerTick()}
            className={`min-h-9 inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-[#5E836D] hover:bg-[#4D705B] disabled:opacity-55 text-white text-xs font-semibold motion-safe:transition-colors cursor-pointer ${SAGE_FOCUS_RING}`}
          >
            {ticking ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{ticking ? '后台推演中…' : '立即触发后台生活 Tick'}</span>
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start min-w-0">
          {scenes.map((scene, idx) => {
            const sceneLoc = resolveLocationLabel(scene.roomId);
            return (
              <article
                key={scene.key}
                className={`${idx >= 2 ? 'tide-cv-item' : ''} rounded-3xl bg-[#FFFDFA] border border-[#EAE1D3] p-4 space-y-3 shadow-[0_3px_14px_rgba(44,37,32,0.03)] min-w-0`}
              >
                {/* Scene Header */}
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#EFE8DC] min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    {scene.roomId ? (
                      <Link
                        to={`/room/${encodeURIComponent(scene.roomId)}`}
                        aria-label={`前往 ${sceneLoc}`}
                        className={`inline-flex items-center gap-1 max-w-full px-2.5 py-0.5 rounded-full bg-[#ECF4EE] hover:bg-[#DCECE1] text-[#355A44] text-[11px] font-semibold motion-safe:transition-colors ${SAGE_FOCUS_RING}`}
                      >
                        <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                        <span className="truncate">{sceneLoc}</span>
                        <ArrowUpRight className="w-2.5 h-2.5 shrink-0 opacity-65" aria-hidden="true" />
                      </Link>
                    ) : (
                      <span className="inline-flex items-center gap-1 max-w-full px-2.5 py-0.5 rounded-full bg-[#ECF4EE] text-[#355A44] text-[11px] font-semibold">
                        <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                        <span className="truncate">{sceneLoc}</span>
                      </span>
                    )}

                    {scene.participantIds.length > 0 && (
                      <span className="inline-flex items-center gap-1 max-w-full min-w-0 px-2 py-0.5 rounded-full bg-[#FAF6F0] border border-[#E8E0D5] text-[11px] text-[#5E5248]">
                        <Users className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        <span className="truncate">
                          {scene.participantIds
                            .map((cid) => charNameMap.get(cid) ?? cid)
                            .join(' · ')}
                        </span>
                      </span>
                    )}
                  </div>

                  {scene.startedAt && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-[#8C7F74] tabular-nums shrink-0">
                      <Clock className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span>{formatTimeStamp(scene.startedAt)}</span>
                    </span>
                  )}
                </div>

                {/* Scene Dialogue Stream */}
                <div className="space-y-2.5 min-w-0">
                  {scene.messages.map((msg) => {
                    if (msg.sender_type === 'system_event') {
                      return (
                        <div
                          key={msg.id || msg.seq}
                          className="px-3 py-1.5 rounded-xl bg-[#F5EFE6] text-[11px] text-[#6E6259] text-center whitespace-pre-wrap break-words"
                        >
                          {msg.content}
                        </div>
                      );
                    }
                    const senderChar = charMap.get(msg.sender_id);
                    const senderName = senderChar?.name ?? msg.sender_id;
                    const isHighlighted = Boolean(
                      selectedCharId && msg.sender_id === selectedCharId,
                    );

                    return (
                      <div
                        key={msg.id || msg.seq}
                        className="flex items-start gap-2.5 min-w-0"
                      >
                        {senderChar ? (
                          <div className="shrink-0 mt-0.5">
                            <StorybookAvatar
                              char={senderChar}
                              size={26}
                              moodWhisper={senderChar.mood_whisper}
                            />
                          </div>
                        ) : (
                          <div className="w-6 h-6 rounded-full bg-[#FCEEE8] text-[#B35B3D] text-[11px] font-bold flex items-center justify-center shrink-0 mt-0.5">
                            {senderName.slice(0, 1)}
                          </div>
                        )}
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="flex items-center gap-2 text-[11px]">
                            <span
                              className={`font-semibold truncate ${
                                isHighlighted ? 'text-[#B35B3D]' : 'text-[#3F3630]'
                              }`}
                            >
                              {senderName}
                            </span>
                            {msg.created_at && (
                              <span className="text-[#9C8F84] tabular-nums shrink-0">
                                {formatClockTime(msg.created_at)}
                              </span>
                            )}
                          </div>
                          <div className="rounded-2xl rounded-tl-sm bg-[#FAF7F2] border border-[#ECE4D8] px-3 py-2 text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                            {msg.content}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}

export default BackstageTabView;
