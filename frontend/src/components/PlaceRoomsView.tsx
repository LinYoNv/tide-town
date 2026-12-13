import { useEffect, useState } from 'react';
import { Flame, KeyRound, Loader2, Lock, MapPin, MessageCircle, Sparkles, Tv } from 'lucide-react';
import { getCachedTvConfig, getTvConfigCached, subscribeTvConfig } from '../api/tv';
import { buildApiUrl } from '../lib/api';
import type { TvConfigResponse } from '../lib/tvTypes';
import type { PlaceRoomDetail, Room, TimeOfDay, TownMapPlace } from '../lib/types';
import { getWorldThemeMeta } from '../lib/worldThemes';
import { useAppStore } from '../stores/appStore';
import { StorybookAvatar } from './StorybookAvatar';

export type SpecialRoomIconKind = 'key-round' | 'flame' | 'lock' | 'sparkles';

export function isSecretBasementRoom(
  room: Pick<Room, 'id' | 'name' | 'floor_id'> &
    Partial<Pick<Room, 'room_role' | 'auto_schedule_excluded'>>,
): boolean {
  if (room.room_role === 'private_excluded' || room.auto_schedule_excluded === true) {
    return true;
  }
  const id = room.id.trim().toLowerCase();
  const floorId = (room.floor_id ?? '').trim().toLowerCase();
  const name = (room.name ?? '').trim();
  return (
    id === 'home_secret_basement' ||
    id.includes('secret_basement') ||
    id.includes('basement') ||
    /^b\d+$/.test(floorId) ||
    name.includes('地下室') ||
    name.includes('密室')
  );
}

export function normalizeSpecialRoomIcon(icon?: string | null): SpecialRoomIconKind | null {
  const key = (icon ?? '').trim().toLowerCase().replace(/_/g, '-');
  if (key === 'key-round' || key === 'key') return 'key-round';
  if (key === 'flame' || key === 'fire' || key === 'candle') return 'flame';
  if (key === 'lock' || key === 'lock-keyhole') return 'lock';
  if (key === 'sparkles' || key === 'sparkle') return 'sparkles';
  return null;
}

export function RoomAccentIcon({
  icon,
  fallback,
  className = 'w-3 h-3 shrink-0',
}: {
  icon?: string | null;
  fallback?: SpecialRoomIconKind;
  className?: string;
}) {
  const resolved = normalizeSpecialRoomIcon(icon) ?? fallback ?? null;
  if (resolved === 'key-round') return <KeyRound className={className} aria-hidden="true" />;
  if (resolved === 'flame') return <Flame className={className} aria-hidden="true" />;
  if (resolved === 'lock') return <Lock className={className} aria-hidden="true" />;
  if (resolved === 'sparkles') return <Sparkles className={className} aria-hidden="true" />;
  return null;
}

export function getSecretRoomBadgeColors(tod: TimeOfDay, isDarkTheme = false) {
  if (tod === 'night' || isDarkTheme) {
    return {
      dot: '#D47282',
      bg: 'rgba(212, 114, 130, 0.16)',
      border: '1px solid rgba(212, 114, 130, 0.36)',
      text: '#F2B5BF',
    };
  }
  return {
    dot: '#9E3B4B',
    bg: 'rgba(158, 59, 75, 0.10)',
    border: '1px solid rgba(158, 59, 75, 0.28)',
    text: '#9E3B4B',
  };
}

function inferSketchKind(room: PlaceRoomDetail): 'basement' | 'living' | 'kitchen' | 'bath' | 'bed' | 'cafe' | 'book' | 'park' {
  if (isSecretBasementRoom(room)) return 'basement';
  if (room.room_role === 'user_bedroom' || room.room_role === 'char_bedroom') return 'bed';
  if (room.room_role === 'living') return 'living';
  if (room.room_role === 'kitchen') return 'kitchen';
  if (room.room_role === 'bath') return 'bath';
  const key = `${room.id} ${room.name} ${room.icon ?? ''}`.toLowerCase();
  if (key.includes('bed') || key.includes('卧室')) return 'bed';
  if (key.includes('living') || key.includes('客厅') || key.includes('sofa')) return 'living';
  if (key.includes('kitchen') || key.includes('厨房') || key.includes('bar') || key.includes('吧台')) return 'kitchen';
  if (key.includes('bath') || key.includes('浴室')) return 'bath';
  if (key.includes('book') || key.includes('静读') || key.includes('书')) return 'book';
  if (key.includes('cafe') || key.includes('窗边')) return 'cafe';
  if (normalizeSpecialRoomIcon(room.icon)) return 'basement';
  return 'park';
}

function RoomBgSketch({ room }: { room: PlaceRoomDetail }) {
  const kind = inferSketchKind(room);
  if (kind === 'basement') {
    return (
      <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <path d="M18 52 V28 A27 24 0 0 1 72 28 V52" />
        <line x1="10" y1="52" x2="80" y2="52" />
        <circle cx="45" cy="27" r="6" />
        <path d="M42.5 32.5 L40.5 43 H49.5 L47.5 32.5" />
      </svg>
    );
  }
  if (kind === 'living') {
    return (
      <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="8" y="10" width="52" height="22" rx="5" />
        <rect x="16" y="38" width="36" height="14" rx="3" />
        <circle cx="72" cy="22" r="10" />
      </svg>
    );
  }
  if (kind === 'kitchen') {
    return (
      <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="8" y="8" width="74" height="16" rx="3" />
        <circle cx="24" cy="16" r="4" />
        <circle cx="38" cy="16" r="4" />
        <rect x="20" y="34" width="48" height="18" rx="4" />
      </svg>
    );
  }
  if (kind === 'bath') {
    return (
      <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="10" y="10" width="46" height="40" rx="14" />
        <circle cx="72" cy="20" r="9" />
      </svg>
    );
  }
  if (kind === 'bed') {
    return (
      <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="10" y="10" width="42" height="42" rx="5" />
        <rect x="15" y="14" width="14" height="9" rx="2" />
        <rect x="33" y="14" width="14" height="9" rx="2" />
        <rect x="60" y="14" width="20" height="16" rx="3" />
      </svg>
    );
  }
  if (kind === 'book') {
    return (
      <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="10" y="8" width="16" height="44" rx="2" />
        <rect x="30" y="12" width="14" height="40" rx="2" />
        <rect x="48" y="8" width="16" height="44" rx="2" />
        <line x1="6" y1="52" x2="84" y2="52" />
      </svg>
    );
  }
  return (
    <svg className="town-room-sketch" viewBox="0 0 90 60" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
      <circle cx="45" cy="30" r="18" />
      <line x1="12" y1="30" x2="22" y2="30" />
      <line x1="68" y1="30" x2="78" y2="30" />
    </svg>
  );
}

const CHAR_BEDROOM_DOT_PALETTE = ['#d46a84', '#c78b36', '#4fb6c6', '#8d74c7', '#5e836d'] as const;

function getBedroomOwnerDotColor(room: PlaceRoomDetail, userBedroomRoomId?: string | null): string | null {
  if (room.room_role === 'user_bedroom' || (userBedroomRoomId && room.id === userBedroomRoomId)) {
    return '#2c6e63';
  }
  const key = `${room.id} ${room.name}`.toLowerCase();
  if (key.includes('my_bed') || key.includes('bed_me') || key.includes('我的卧室') || key.includes('主角卧室')) {
    return '#2c6e63';
  }
  if (key.includes('char_a') || key.includes('bed_a') || key.includes('角色a')) {
    return '#d46a84';
  }
  if (key.includes('char_b') || key.includes('bed_b') || key.includes('角色b')) {
    return '#c78b36';
  }
  if (key.includes('char_c') || key.includes('bed_c') || key.includes('角色c')) {
    return '#4fb6c6';
  }
  if (room.room_role === 'char_bedroom') {
    let hash = 0;
    for (let i = 0; i < room.id.length; i += 1) {
      hash = (hash * 31 + room.id.charCodeAt(i)) >>> 0;
    }
    return CHAR_BEDROOM_DOT_PALETTE[hash % CHAR_BEDROOM_DOT_PALETTE.length];
  }
  if (key.includes('bed') || key.includes('卧室')) {
    return '#8a7a6d';
  }
  return null;
}

function isBedroomRoom(
  room: PlaceRoomDetail,
  hasMultiFloors: boolean,
  firstFloorId?: string | null,
): boolean {
  if (isSecretBasementRoom(room)) return false;
  if (room.room_role === 'user_bedroom' || room.room_role === 'char_bedroom') {
    return true;
  }
  if (
    room.room_role === 'living' ||
    room.room_role === 'kitchen' ||
    room.room_role === 'bath' ||
    room.room_role === 'public'
  ) {
    return false;
  }
  const key = `${room.id} ${room.name}`.toLowerCase();
  if (key.includes('bed') || key.includes('卧室')) return true;
  if (hasMultiFloors && room.floor_id) {
    return room.floor_id !== (firstFloorId || '1f');
  }
  if (typeof room.room_y === 'number' && room.room_y >= 55) return true;
  return false;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--t-accent)]';

interface PlaceRoomsViewProps {
  place: TownMapPlace;
  rooms: PlaceRoomDetail[];
  userRoomId: string | null;
  tod: TimeOfDay;
  movingRoomId: string | null;
  homePlaceId?: string | null;
  onEnterRoom: (room: PlaceRoomDetail, mentionName?: string) => void;
  onMoveOnly: (room: PlaceRoomDetail) => void;
}

export function PlaceRoomsView({
  place,
  rooms,
  userRoomId,
  tod,
  movingRoomId,
  homePlaceId,
  onEnterRoom,
  onMoveOnly,
}: PlaceRoomsViewProps) {
  const [failedImgUrls, setFailedImgUrls] = useState<Record<string, boolean>>({});
  const authStatus = useAppStore((s) => s.authStatus);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const resolvedHomePlaceId = homePlaceId ?? activeWorld?.home_place_id ?? null;
  const userBedroomRoomId = activeWorld?.user_bedroom_room_id ?? null;
  const isDarkTheme = getWorldThemeMeta(activeWorld?.theme_key).isDark;

  const [tvConfigRes, setTvConfigRes] = useState<TvConfigResponse | null>(() => getCachedTvConfig());
  const worldIdForTv = activeWorld?.id ?? place.world_id ?? null;

  useEffect(() => {
    const unsub = subscribeTvConfig((next) => {
      setTvConfigRes(next);
    });
    if (authStatus !== 'authenticated') {
      return unsub;
    }
    let cancelled = false;
    void getTvConfigCached({ expectedWorldId: worldIdForTv })
      .then((res) => {
        if (!cancelled) setTvConfigRes(res);
      })
      .catch(() => {
        // Silent ignore so TV extension never blocks map rendering
      });
    return () => {
      cancelled = true;
      unsub();
    };
  }, [authStatus, worldIdForTv]);

  const tvRoomId = (() => {
    if (authStatus !== 'authenticated' || !tvConfigRes?.config.enabled) return null;
    const targetWorldId = worldIdForTv || tvConfigRes.active_world_id;
    if (targetWorldId === tvConfigRes.active_world_id) {
      if (!tvConfigRes.active_room_valid) return null;
      return tvConfigRes.active_room_id;
    }
    return tvConfigRes.config.room_id_by_world[targetWorldId] ?? null;
  })();

  const sortedRooms = [...rooms]
    .filter((r) => r.enabled !== false)
    .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0));

  const sortedFloors = place.floors?.length
    ? [...place.floors].sort((a, b) => a.sort_order - b.sort_order)
    : [];
  const hasMultiFloors = sortedFloors.length >= 2;
  const firstFloorId = sortedFloors[0]?.id ?? null;
  const floorNameById = new Map(sortedFloors.map((f) => [f.id, f.name]));
  const defaultFloorName = sortedFloors[0]?.name ?? null;

  const isHomePlace =
    (resolvedHomePlaceId ? place.id === resolvedHomePlaceId : place.id === 'home') ||
    place.category === 'residential';
  const secretRooms = sortedRooms.filter((r) => isSecretBasementRoom(r));
  const bedroomRooms = sortedRooms.filter(
    (r) => !isSecretBasementRoom(r) && isBedroomRoom(r, hasMultiFloors, firstFloorId),
  );
  const publicRooms = sortedRooms.filter(
    (r) => !isSecretBasementRoom(r) && !isBedroomRoom(r, hasMultiFloors, firstFloorId),
  );
  const useHomeFloorplan = isHomePlace && publicRooms.length > 0 && bedroomRooms.length > 0;
  const secretColors = getSecretRoomBadgeColors(tod, isDarkTheme);

  const renderRoomTile = (room: PlaceRoomDetail) => {
    const occupants = room.characters ?? [];
    const isHere = userRoomId === room.id;
    const isBusy = movingRoomId === room.id;
    const isSecret = isSecretBasementRoom(room);
    const ownerDot = isSecret ? secretColors.dot : getBedroomOwnerDotColor(room, userBedroomRoomId);
    const specialIcon = normalizeSpecialRoomIcon(room.icon);
    const bgUrl = room.bg_image_url ? buildApiUrl(room.bg_image_url) : null;
    const showRoomArt = Boolean(bgUrl && !failedImgUrls[bgUrl]);
    const floorLabel = hasMultiFloors
      ? ((room.floor_id ? floorNameById.get(room.floor_id) : undefined) ?? defaultFloorName)
      : null;

    const enterLabel =
      occupants.length > 1
        ? `进入 ${occupants.length + 1} 人当面聊`
        : occupants.length === 1
          ? '进入当面聊'
          : '进入房间';

    const roomContent = (
      <>
        <div className="relative z-1 space-y-1.5">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
              {ownerDot && (
                <span
                  aria-hidden="true"
                  data-testid={isSecret ? `room-secret-dot-${room.id}` : undefined}
                  className="w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: ownerDot }}
                />
              )}
              {!isSecret && specialIcon && (
                <span style={{ color: 'var(--t-ink-soft)' }} className="inline-flex items-center shrink-0">
                  <RoomAccentIcon icon={room.icon} className="w-3.5 h-3.5 shrink-0" />
                </span>
              )}
              <h3 className="text-[15px] font-bold truncate">{room.name}</h3>
              {tvRoomId === room.id && (
                <span
                  data-testid={`room-tv-badge-${room.id}`}
                  title="已放置电视"
                  aria-label="已放置电视"
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-semibold shrink-0"
                  style={{
                    backgroundColor: 'var(--t-accent-soft)',
                    border: '1px solid var(--t-line)',
                    color: 'var(--t-accent)',
                  }}
                >
                  <Tv className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                  <span>电视</span>
                </span>
              )}
              {floorLabel && (
                <span
                  data-testid={`room-floor-badge-${room.id}`}
                  className="inline-flex items-center px-1.5 py-0.5 rounded-full text-[10px] font-medium shrink-0 max-w-full truncate"
                  style={{
                    backgroundColor: 'var(--t-paper)',
                    border: '1px solid var(--t-line)',
                    color: 'var(--t-ink-soft)',
                  }}
                >
                  {floorLabel}
                </span>
              )}
              {isSecret && (
                <span
                  data-testid={`room-invite-only-badge-${room.id}`}
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-semibold shrink-0 max-w-full"
                  style={{
                    backgroundColor: secretColors.bg,
                    border: secretColors.border,
                    color: secretColors.text,
                  }}
                  title="专属秘密空间，不参与日常自动排班，需邀约或手动进入"
                >
                  <RoomAccentIcon icon={room.icon} fallback="key-round" className="w-2.5 h-2.5 shrink-0" />
                  <span>仅邀约进入</span>
                </span>
              )}
            </div>
            {isHere && (
              <span data-testid={`user-here-badge-${room.id}`} className="town-me-tag shrink-0">
                <MapPin className="w-3 h-3" aria-hidden="true" />
                我在这
              </span>
            )}
          </div>

          <p
            className={`text-xs leading-relaxed line-clamp-2 ${showRoomArt ? '' : 'pr-14'}`}
            style={{ color: 'var(--t-ink-soft)' }}
          >
            {room.description || '安静舒适的小空间，点下方按钮就能秒切进来。'}
          </p>
        </div>

        {/* Occupants inside room */}
        <div className="relative z-1">
          {occupants.length > 0 ? (
            <div className="flex flex-wrap items-center gap-1.5">
              {occupants.map((ch) => {
                const moodWhisper = ch.mood_whisper?.trim() || null;
                return (
                  <div key={ch.id} className="inline-flex flex-wrap items-center gap-1 max-w-full">
                    <button
                      type="button"
                      onClick={() => onEnterRoom(room, ch.name)}
                      aria-label={`进入${room.name}并向${ch.name}搭话`}
                      title={`点击直达房间并 @${ch.name}`}
                      className={`town-char-pill hover:border-[var(--t-accent)] motion-safe:transition-colors cursor-pointer max-w-full ${FOCUS_RING}`}
                    >
                      <StorybookAvatar char={ch} size={24} moodWhisper={moodWhisper} />
                      <span className="truncate text-xs">
                        <strong className="font-bold">{ch.name}</strong>
                        <span style={{ color: 'var(--t-ink-soft)' }}>
                          {' '}
                          · {ch.activity_text || (ch.sleep_state === 'asleep' ? '熟睡中' : '在房间里')}
                        </span>
                        {occupants.length > 1 && (
                          <span className="ml-1 text-[10px] font-semibold" style={{ color: 'var(--t-accent)' }}>
                            @她
                          </span>
                        )}
                      </span>
                    </button>
                    {moodWhisper && (
                      <span
                        data-testid={`room-char-mood-${ch.id}`}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] leading-tight max-w-[180px]"
                        style={{
                          backgroundColor: 'var(--t-accent-soft)',
                          color: 'var(--t-accent)',
                        }}
                        title={moodWhisper}
                      >
                        <Sparkles className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                        <span className="truncate">{moodWhisper}</span>
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="text-[11.5px]" style={{ color: 'var(--t-ink-soft)' }}>
              房间安静空着
            </div>
          )}
        </div>

        {/* Action footer (explicit semantic buttons, zero nested interactive controls) */}
        <div className="relative z-1 flex items-center gap-2 pt-1">
          <button
            type="button"
            data-testid={`enter-room-${room.id}`}
            disabled={isBusy}
            onClick={() => onEnterRoom(room)}
            aria-label={`${enterLabel}：${room.name}`}
            className={`flex-1 min-h-9 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold motion-safe:transition-opacity hover:opacity-95 disabled:opacity-60 cursor-pointer ${FOCUS_RING}`}
            style={{
              backgroundColor: 'var(--t-accent-btn-bg, var(--t-accent))',
              color: 'var(--t-accent-btn-ink, #ffffff)',
            }}
          >
            {isBusy ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <MessageCircle className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{enterLabel}</span>
          </button>

          {!isHere && (
            <button
              type="button"
              data-testid={`move-only-${room.id}`}
              disabled={isBusy}
              onClick={() => onMoveOnly(room)}
              aria-label={`移步此处：${room.name}`}
              title="仅将你的位置移到这个房间"
              className={`min-h-9 px-3 py-2 rounded-xl text-xs font-medium motion-safe:transition-colors hover:border-[var(--t-accent)] disabled:opacity-60 cursor-pointer shrink-0 ${FOCUS_RING}`}
              style={{
                backgroundColor: 'var(--t-paper)',
                border: '1px solid var(--t-line)',
                color: 'var(--t-ink)',
              }}
            >
              移步此处
            </button>
          )}
        </div>
      </>
    );

    return (
      <article
        key={room.id}
        data-testid={`room-card-${room.id}`}
        aria-label={room.name}
        className={`town-room-tile !cursor-default ${showRoomArt ? 'has-bg' : ''} ${
          occupants.length > 0 ? 'occupied' : ''
        } ${isHere ? 'is-here' : ''}`}
      >
        {showRoomArt && bgUrl ? (
          <>
            <div className={`town-room-art-banner ${useHomeFloorplan ? 'is-compact' : ''}`}>
              <img
                data-testid={`room-bg-img-${room.id}`}
                src={bgUrl}
                alt={`${room.name}手绘氛围图`}
                className="town-room-art-img"
                loading="lazy"
                decoding="async"
                onError={() =>
                  setFailedImgUrls((prev) => ({ ...prev, [bgUrl]: true }))
                }
              />
              <div className="town-room-art-fade" />
            </div>
            <div className="town-room-body">{roomContent}</div>
          </>
        ) : (
          <>
            {/* Non-overlapping subtle interior line-art sketch fallback */}
            <RoomBgSketch room={room} />
            {roomContent}
          </>
        )}
      </article>
    );
  };

  if (useHomeFloorplan) {
    return (
      <div data-testid="home-floorplan" className="town-blueprint-frame">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold" style={{ color: 'var(--t-ink-soft)' }}>
          <span>公共生活区 · {publicRooms.length} 间</span>
          <span>朝南采光面</span>
        </div>

        <div className="town-public-grid">{publicRooms.map(renderRoomTile)}</div>

        <div data-testid="home-hallway" className="town-hallway-strip">
          室内木地板过道 · 通往独立卧室区
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold" style={{ color: 'var(--t-ink-soft)' }}>
          <span>独立卧室区 · {bedroomRooms.length} 间（一人一间）</span>
          <span>各自独立隐私空间</span>
        </div>

        <div className="town-bedroom-grid">{bedroomRooms.map(renderRoomTile)}</div>

        {secretRooms.length > 0 && (
          <>
            <div data-testid="home-basement-stairs" className="town-hallway-strip">
              暗门石阶向下 · 通往负一楼秘密空间
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold" style={{ color: 'var(--t-ink-soft)' }}>
              <span className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ backgroundColor: secretColors.dot }}
                />
                <span>负一楼 · 秘密空间 · {secretRooms.length} 间</span>
              </span>
              <span className="font-medium">仅邀约进入 · 不参与日常排班</span>
            </div>

            <div className="town-two-grid">{secretRooms.map(renderRoomTile)}</div>
          </>
        )}
      </div>
    );
  }

  return (
    <div className="town-blueprint-frame">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold" style={{ color: 'var(--t-ink-soft)' }}>
        <span>
          {place.name} 内部空间 · {sortedRooms.length} 处
        </span>
        {place.description && <span className="font-normal truncate max-w-full">{place.description}</span>}
      </div>

      <div className="town-two-grid">{sortedRooms.map(renderRoomTile)}</div>
    </div>
  );
}
