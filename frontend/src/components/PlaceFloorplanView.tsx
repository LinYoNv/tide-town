import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from 'react';
import { Footprints, Layers, Loader2, MapPin, MessageCircle, Move, Sparkles } from 'lucide-react';
import '../styles/town-map.css';
import { buildApiUrl, isCharacterTransitExpired } from '../lib/api';
import {
  computeBubblePlacement,
  pickRepresentativeBubble,
  selectThoughtBubble,
} from '../lib/thoughtBubble';
import {
  formatFloorplanDressingBubble,
  formatTransitHeadline,
  formatTransitRemainingLabel,
  getTransitDressLabel,
  getTransitDressShortLabel,
  isTransitDressing,
  isWalkIdTombstoned,
} from '../lib/transitPhase';
import type { CharacterTransit, MapCharacterBrief, PlaceFloor, PlaceRoomDetail, Room, TimeOfDay, TownPlace, TransitWaypoint } from '../lib/types';
import { getWorldThemeMeta } from '../lib/worldThemes';
import { useAppStore } from '../stores/appStore';
import { CharacterThoughtBubble, useMediaQuery } from './CharacterThoughtBubble';
import {
  getSecretRoomBadgeColors,
  isSecretBasementRoom,
  normalizeSpecialRoomIcon,
  RoomAccentIcon,
} from './PlaceRoomsView';
import { StorybookAvatar } from './StorybookAvatar';

export type FloorplanCharacter = Pick<MapCharacterBrief, 'id' | 'name' | 'avatar_url' | 'room_id' | 'activity_text' | 'sleep_state' | 'mood_whisper' | 'transit'> & { enabled?: boolean };
export type FloorplanPlace = Pick<TownPlace, 'id' | 'name' | 'description' | 'floors'> & { rooms?: Array<Room | PlaceRoomDetail> };
export type FloorplanTod = TimeOfDay | 'dawn' | 'day';

export interface SampledTransitPose {
  scope: 'floor' | 'town';
  place_id: string;
  floor_id: string | null;
  x: number;
  y: number;
  remainingSec: number;
  progress: number;
  transit: CharacterTransit;
}

export function sampleTransitPose(transit: CharacterTransit, nowMs: number): SampledTransitPose | null {
  if (!transit || !Array.isArray(transit.waypoints) || transit.waypoints.length === 0) {
    return null;
  }
  const startedMs = Date.parse(transit.started_at);
  const arriveMs = Date.parse(transit.arrive_at);
  if (!Number.isFinite(startedMs) || !Number.isFinite(arriveMs)) {
    return null;
  }
  const durationMs =
    Number.isFinite(transit.duration_ms) && transit.duration_ms > 0
      ? transit.duration_ms
      : Math.max(1, arriveMs - startedMs);
  const progress = Math.max(0, Math.min(1, (nowMs - startedMs) / durationMs));
  const remainingSec = Math.max(1, Math.ceil((arriveMs - nowMs) / 1000));

  let seg: TransitWaypoint | undefined = transit.waypoints.find(
    (s) => s.t_start <= progress && progress <= s.t_end,
  );
  if (!seg) {
    seg =
      progress <= transit.waypoints[0].t_start
        ? transit.waypoints[0]
        : transit.waypoints[transit.waypoints.length - 1];
  }
  const span = seg.t_end - seg.t_start;
  const localT = span > 1e-9 ? Math.max(0, Math.min(1, (progress - seg.t_start) / span)) : 1;
  const x = seg.from_x + (seg.to_x - seg.from_x) * localT;
  const y = seg.from_y + (seg.to_y - seg.from_y) * localT;

  return {
    scope: seg.scope,
    place_id: seg.place_id,
    floor_id: seg.floor_id ?? null,
    x,
    y,
    remainingSec,
    progress,
    transit,
  };
}

/**
 * Zero-idle-overhead transit animation clock:
 * runs 60fps requestAnimationFrame (or 250ms interval under prefers-reduced-motion: reduce)
 * ONLY while at least one candidate transit is active & unexpired.
 */
export function useActiveTransitClock(candidates: readonly CharacterTransit[]): number {
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });
  const [, setFrame] = useState(0);
  const hasCandidates = candidates.length > 0;
  const nowMs = hasCandidates ? Date.now() : 0;
  const hasActive = hasCandidates && candidates.some((t) => !isCharacterTransitExpired(t, undefined, nowMs));

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mql = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    setReducedMotion(mql.matches);
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', onChange);
      return () => mql.removeEventListener('change', onChange);
    }
    mql.addListener(onChange);
    return () => mql.removeListener(onChange);
  }, []);

  useEffect(() => {
    if (!hasActive || typeof window === 'undefined') return;
    if (reducedMotion) {
      const id = window.setInterval(() => setFrame((n) => (n + 1) & 0x3fffffff), 250);
      return () => window.clearInterval(id);
    }
    let rafId = 0;
    const tick = () => {
      setFrame((n) => (n + 1) & 0x3fffffff);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [hasActive, reducedMotion]);

  return nowMs;
}

export interface PlaceFloorplanViewProps {
  place: FloorplanPlace;
  rooms?: Array<Room | PlaceRoomDetail>;
  characters?: FloorplanCharacter[];
  userRoomId: string | null;
  tod: FloorplanTod;
  activeFloorId: string;
  onChangeFloor: (floorId: string) => void;
  adjusting: boolean;
  movingRoomId: string | null;
  onEnterRoom: (roomId: string, mentionName?: string) => void;
  onMoveToRoom: (roomId: string) => void;
  onUpdateRoomPosition: (roomId: string, roomX: number, roomY: number) => Promise<void> | void;
}

interface PositionedRoom { room: Room | PlaceRoomDetail; x: number; y: number; occupants: FloorplanCharacter[] }
interface DragState { roomId: string; x: number; y: number; startX: number; startY: number; moved: boolean }

const HAS_NATIVE_FOCUSGROUP = typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');
const FOCUS_RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--t-accent)]';
const DEFAULT_FLOOR: PlaceFloor = { id: '1f', name: '一楼', sort_order: 1, image_url: null, has_preset: false, bg_mode: 'svg' };
const EMPTY_IDS: string[] = [];

const normalizeTod = (tod: FloorplanTod): TimeOfDay => (tod === 'dawn' ? 'morning' : tod === 'day' ? 'afternoon' : tod);
const clampCoord = (val: number, min = 8, max = 92): number => Math.round(Math.min(max, Math.max(min, val)) * 10) / 10;

function getFallbackCoords(index: number, total: number): { x: number; y: number } {
  if (total <= 1) return { x: 50, y: 50 };
  if (total === 2) return { x: index === 0 ? 30 : 70, y: 52 };
  const cols = total <= 4 ? 2 : 3;
  const rows = Math.ceil(total / cols);
  return {
    x: clampCoord((((index % cols) + 0.5) / cols) * 80 + 10),
    y: clampCoord(((Math.floor(index / cols) + 0.5) / rows) * 72 + 14),
  };
}

const scrollTabIntoView = (el: HTMLElement | null) => {
  if (!el) return;
  const list = el.closest<HTMLElement>('[role="tablist"]');
  if (list && list.scrollWidth > list.clientWidth) {
    const listRect = list.getBoundingClientRect();
    const tabRect = el.getBoundingClientRect();
    const pad = 16;
    if (tabRect.left < listRect.left + pad) {
      list.scrollLeft -= listRect.left + pad - tabRect.left;
    } else if (tabRect.right > listRect.right - pad) {
      list.scrollLeft += tabRect.right - (listRect.right - pad);
    }
    return;
  }
  el.scrollIntoView({ block: 'nearest', inline: 'nearest', container: 'nearest' } as ScrollIntoViewOptions);
};

function isBasementFloor(floor: PlaceFloor, floorRooms: ReadonlyArray<Room | PlaceRoomDetail>): boolean {
  const fid = floor.id.trim().toLowerCase();
  if (/^b\d+$/.test(fid) || fid.includes('basement')) return true;
  if (floor.name.includes('地下') || floor.name.includes('密室') || floor.name.includes('负一')) return true;
  return floorRooms.length > 0 && floorRooms.every((r) => isSecretBasementRoom(r));
}

function handleTabListKeyDown(e: ReactKeyboardEvent<HTMLDivElement>) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isEdge = e.key === 'Home' || e.key === 'End';
  if ((!isArrow && !isEdge) || (HAS_NATIVE_FOCUSGROUP && isArrow)) return;
  const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'));
  const idx = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (tabs.length <= 1 || idx === -1) return;
  e.preventDefault();
  const next = e.key === 'ArrowRight' ? (idx + 1) % tabs.length : e.key === 'ArrowLeft' ? (idx - 1 + tabs.length) % tabs.length : e.key === 'Home' ? 0 : tabs.length - 1;
  tabs[next]?.focus();
  scrollTabIntoView(tabs[next] ?? null);
}

function FloorplanSvgFallback({ placeName, floorName, rooms, selectedRoomId }: {
  placeName: string; floorName: string; rooms: PositionedRoom[]; selectedRoomId: string | null;
}) {
  const uid = useId().replace(/:/g, '');
  const boxW = rooms.length <= 2 ? 360 : rooms.length === 3 ? 290 : 250;
  const boxH = rooms.length <= 2 ? 340 : rooms.length === 3 ? 240 : 210;
  return (
    <svg data-testid="floorplan-svg-fallback" role="img" aria-label={`${placeName} ${floorName} 平面简图`} viewBox="0 0 1200 675" preserveAspectRatio="xMidYMid slice" className="floorplan-svg-fallback">
      <defs>
        <linearGradient id={`fp-bg-${uid}`} x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stopColor="var(--fp-svg-bg1)" /><stop offset="100%" stopColor="var(--fp-svg-bg2)" /></linearGradient>
        <pattern id={`fp-plank-${uid}`} width="64" height="32" patternUnits="userSpaceOnUse"><path d="M0 32 H64 M32 0 V32 M0 16 H64" stroke="var(--fp-svg-grid)" strokeWidth="1" fill="none" /></pattern>
      </defs>
      <rect width="1200" height="675" fill={`url(#fp-bg-${uid})`} />
      <rect width="1200" height="675" fill={`url(#fp-plank-${uid})`} />
      <rect x="38" y="32" width="1124" height="611" rx="20" fill="none" stroke="var(--fp-svg-wall)" strokeWidth="6" opacity="0.72" />
      <rect x="50" y="44" width="1100" height="587" rx="14" fill="none" stroke="var(--fp-svg-wall)" strokeWidth="1.5" strokeDasharray="6 6" opacity="0.45" />
      <line x1="280" y1="32" x2="420" y2="32" stroke="var(--fp-svg-win)" strokeWidth="8" />
      <line x1="780" y1="32" x2="920" y2="32" stroke="var(--fp-svg-win)" strokeWidth="8" />
      {rooms.map(({ room, x, y, occupants }) => {
        const rx = Math.max(68, Math.min(1132 - boxW, (x / 100) * 1200 - boxW / 2));
        const ry = Math.max(62, Math.min(613 - boxH, (y / 100) * 675 - boxH / 2));
        const isSel = room.id === selectedRoomId;
        return (
          <g key={room.id}>
            <rect x={rx} y={ry} width={boxW} height={boxH} rx="18" fill="var(--fp-svg-bay)" stroke={isSel ? 'var(--t-accent)' : occupants.length ? 'rgba(200,90,58,0.52)' : 'var(--fp-svg-stroke)'} strokeWidth={isSel ? '3' : '2'} />
            <line x1={rx + boxW * 0.36} y1={ry + boxH} x2={rx + boxW * 0.64} y2={ry + boxH} stroke="var(--fp-svg-bg1)" strokeWidth="4" />
          </g>
        );
      })}
      <text x="74" y="614" fontSize="18" fontWeight="600" fill="var(--fp-svg-stamp)" letterSpacing="2">{placeName} · {floorName}</text>
      <g transform="translate(1118,86)" stroke="var(--fp-svg-stamp)" fill="none" strokeWidth="1.6"><circle r="18" /><path d="M0 -13 L4 0 L0 13 L-4 0 Z" fill="var(--fp-svg-stamp)" opacity="0.55" /></g>
    </svg>
  );
}

export function PlaceFloorplanView({
  place, rooms, characters, userRoomId, tod, activeFloorId, onChangeFloor,
  adjusting, movingRoomId, onEnterRoom, onMoveToRoom, onUpdateRoomPosition,
}: PlaceFloorplanViewProps) {
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const tabListRef = useRef<HTMLDivElement | null>(null);
  const panelId = useId();
  const [selectedRoomId, setSelectedRoomId] = useState<string | null>(null);
  const [failedBgUrl, setFailedBgUrl] = useState<string | null>(null);
  const [dragState, setDragState] = useState<DragState | null>(null);
  const [pendingPos, setPendingPos] = useState<{ roomId: string; x: number; y: number } | null>(null);

  const transitsByChar = useAppStore((s) => s.transitsByChar);
  const endedWalkTombstones = useAppStore((s) => s.endedWalkTombstones);
  const storeCharacters = useAppStore((s) => s.characters);
  const clearCharacterTransit = useAppStore((s) => s.clearCharacterTransit);
  const isNarrowFloorplan = useMediaQuery('(max-width: 640px)');

  const normalizedTod = normalizeTod(tod);
  const { floors, activeFloor, occupantsByRoomId, roomsByFloorId, floorRooms, charInfoById, propTransits } = useMemo(() => {
    const sortedFloors = place.floors?.length ? [...place.floors].sort((a, b) => a.sort_order - b.sort_order) : [DEFAULT_FLOOR];
    const currentFloor = sortedFloors.find((f) => f.id === activeFloorId) ?? sortedFloors[0];
    const enabledRooms = [...(rooms ?? place.rooms ?? [])]
      .filter((r) => r.enabled !== false)
      .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0));

    const occMap = new Map<string, FloorplanCharacter[]>();
    const placedRoomByChar = new Map<string, string>();
    const infoMap = new Map<string, FloorplanCharacter>();
    const fallbackTransitMap = new Map<string, CharacterTransit>();

    const recordCharMeta = (ch: FloorplanCharacter) => {
      const prev = infoMap.get(ch.id);
      infoMap.set(
        ch.id,
        prev
          ? {
              ...prev,
              ...ch,
              activity_text: ch.activity_text || prev.activity_text,
              mood_whisper: ch.mood_whisper !== undefined ? ch.mood_whisper : (prev.mood_whisper ?? null),
              avatar_url: ch.avatar_url ?? prev.avatar_url,
            }
          : ch,
      );
      if (ch.transit) {
        fallbackTransitMap.set(ch.id, ch.transit);
      }
    };

    for (const ch of storeCharacters) {
      if (ch.enabled === false) continue;
      recordCharMeta(ch);
    }

    const upsertChar = (rid: string, ch: FloorplanCharacter) => {
      recordCharMeta(ch);
      const list = occMap.get(rid) ?? [];
      const i = list.findIndex((x) => x.id === ch.id);
      if (i === -1) list.push(ch);
      else list[i] = { ...list[i], ...ch, activity_text: list[i].activity_text || ch.activity_text, mood_whisper: list[i].mood_whisper !== undefined ? list[i].mood_whisper : (ch.mood_whisper ?? null), avatar_url: list[i].avatar_url ?? ch.avatar_url };
      occMap.set(rid, list);
      placedRoomByChar.set(ch.id, rid);
    };
    for (const r of enabledRooms) {
      if ('characters' in r && Array.isArray(r.characters)) {
        for (const ch of r.characters) upsertChar(r.id, { ...ch, room_id: ch.room_id ?? r.id });
      }
    }
    for (const ch of characters ?? []) {
      if (ch.enabled === false) continue;
      const existingRoom = placedRoomByChar.get(ch.id);
      if (existingRoom) upsertChar(existingRoom, ch);
      else if (ch.room_id) upsertChar(ch.room_id, ch);
      else recordCharMeta(ch);
    }

    const validIds = new Set(sortedFloors.map((f) => f.id));
    const byFloor = new Map<string, Array<Room | PlaceRoomDetail>>(sortedFloors.map((f) => [f.id, []]));
    for (const r of enabledRooms) byFloor.get(r.floor_id && validIds.has(r.floor_id) ? r.floor_id : sortedFloors[0].id)?.push(r);

    const activeList = byFloor.get(currentFloor.id) ?? [];
    const positioned: PositionedRoom[] = activeList.map((room, idx) => {
      const fb = getFallbackCoords(idx, activeList.length);
      return {
        room,
        x: typeof room.room_x === 'number' && Number.isFinite(room.room_x) ? clampCoord(room.room_x) : fb.x,
        y: typeof room.room_y === 'number' && Number.isFinite(room.room_y) ? clampCoord(room.room_y) : fb.y,
        occupants: occMap.get(room.id) ?? [],
      };
    });
    return {
      floors: sortedFloors,
      activeFloor: currentFloor,
      occupantsByRoomId: occMap,
      roomsByFloorId: byFloor,
      floorRooms: positioned,
      charInfoById: infoMap,
      propTransits: fallbackTransitMap,
    };
  }, [place.floors, place.rooms, rooms, characters, storeCharacters, activeFloorId]);

  const candidateTransits = useMemo(() => {
    const checkNowMs = Date.now();
    const storeCharById = new Map(storeCharacters.map((c) => [c.id, c]));
    const merged = new Map<string, CharacterTransit>();
    for (const [charId, transit] of propTransits.entries()) {
      if (isWalkIdTombstoned(endedWalkTombstones, transit.walk_id, checkNowMs)) {
        continue;
      }
      const storeChar = storeCharById.get(charId);
      if (storeChar && !(charId in transitsByChar)) {
        // Store is authoritative: do not resurrect a transit cleared on store character or already arrived.
        if (storeChar.transit === null) continue;
        if (
          storeChar.room_id &&
          storeChar.room_id === transit.to_room_id &&
          transit.from_room_id !== transit.to_room_id
        ) {
          continue;
        }
      }
      merged.set(charId, transit);
    }
    for (const [charId, transit] of Object.entries(transitsByChar)) {
      if (transit && !isWalkIdTombstoned(endedWalkTombstones, transit.walk_id, checkNowMs)) {
        merged.set(charId, transit);
      }
    }
    return Array.from(merged.values());
  }, [transitsByChar, propTransits, endedWalkTombstones, storeCharacters]);

  const nowMs = useActiveTransitClock(candidateTransits);

  const expiredStoreTransits = useMemo(() => {
    if (nowMs === 0) return EMPTY_IDS;
    const expired: string[] = [];
    for (const [charId, transit] of Object.entries(transitsByChar)) {
      if (isCharacterTransitExpired(transit, undefined, nowMs)) {
        expired.push(`${charId}\u0000${transit.walk_id || ''}`);
      }
    }
    return expired.length > 0 ? expired : EMPTY_IDS;
  }, [transitsByChar, nowMs]);

  useEffect(() => {
    if (expiredStoreTransits.length === 0) return;
    for (const entry of expiredStoreTransits) {
      const [charId, walkId] = entry.split('\u0000');
      if (charId) {
        clearCharacterTransit(charId, { walkId: walkId || undefined });
      }
    }
  }, [expiredStoreTransits, clearCharacterTransit]);

  const resolveFloorId = useCallback(
    (rawFloorId: string | null | undefined): string | null => {
      const cleaned = (rawFloorId ?? '').trim().toLowerCase();
      if (!cleaned) return floors.length === 1 ? floors[0].id : null;
      const matched = floors.find((f) => f.id.trim().toLowerCase() === cleaned);
      return matched ? matched.id : null;
    },
    [floors],
  );

  const activeTransits = candidateTransits.filter((t) => !isCharacterTransitExpired(t, undefined, nowMs));
  const activeTransitIds = new Set(activeTransits.map((t) => t.character_id));
  const sampledPoses = activeTransits
    .map((t) => sampleTransitPose(t, nowMs))
    .filter((p): p is SampledTransitPose => p !== null);
  const activeFloorPoses = sampledPoses.filter(
    (p) => p.scope === 'floor' && p.place_id === place.id && resolveFloorId(p.floor_id) === activeFloor.id,
  );

  const defaultSelectedId =
    floorRooms.find((i) => i.room.id === userRoomId)?.room.id ??
    floorRooms.find((i) => i.occupants.length > 0)?.room.id ??
    floorRooms[0]?.room.id ?? null;

  useEffect(() => { setSelectedRoomId(null); setDragState(null); setPendingPos(null); }, [place.id, activeFloor.id]);
  useEffect(() => {
    const activeTabEl = tabListRef.current?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]');
    scrollTabIntoView(activeTabEl ?? null);
  }, [activeFloor.id]);
  useEffect(() => { if (!adjusting) setDragState(null); }, [adjusting]);

  const effectiveSelectedId =
    selectedRoomId && floorRooms.some((i) => i.room.id === selectedRoomId) ? selectedRoomId : defaultSelectedId;
  const selectedEntry = floorRooms.find((i) => i.room.id === effectiveSelectedId) ?? null;

  const bgSrc = activeFloor.bg_mode !== 'svg' && activeFloor.image_url ? buildApiUrl(activeFloor.image_url) : null;
  const showBgImage = Boolean(bgSrc && failedBgUrl !== bgSrc);
  useEffect(() => { setFailedBgUrl(null); }, [bgSrc]);

  const getPercentCoords = (clientX: number, clientY: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return null;
    return { x: clampCoord(((clientX - rect.left) / rect.width) * 100), y: clampCoord(((clientY - rect.top) / rect.height) * 100) };
  };

  const onPinDown = (item: PositionedRoom, e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!adjusting) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setSelectedRoomId(item.room.id);
    setDragState({ roomId: item.room.id, x: item.x, y: item.y, startX: e.clientX, startY: e.clientY, moved: false });
  };

  const onPinMove = (roomId: string, e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!adjusting || !dragState || dragState.roomId !== roomId) return;
    const next = getPercentCoords(e.clientX, e.clientY);
    if (!next) return;
    const moved = dragState.moved || Math.hypot(e.clientX - dragState.startX, e.clientY - dragState.startY) > 3;
    setDragState({ ...dragState, x: next.x, y: next.y, moved });
  };

  const onPinEnd = (roomId: string, e: ReactPointerEvent<HTMLButtonElement>, commit: boolean) => {
    if (!dragState || dragState.roomId !== roomId) return;
    try { e.currentTarget.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    const final = getPercentCoords(e.clientX, e.clientY) ?? { x: dragState.x, y: dragState.y };
    const shouldCommit = commit && adjusting && dragState.moved;
    setDragState(null);
    if (shouldCommit) {
      setPendingPos({ roomId, x: final.x, y: final.y });
      void Promise.resolve(onUpdateRoomPosition(roomId, final.x, final.y))
        .catch(() => {})
        .finally(() => setPendingPos((curr) => (curr?.roomId === roomId ? null : curr)));
    }
  };

  const activeWorld = useAppStore((s) => s.activeWorld);
  const isDarkTheme = getWorldThemeMeta(activeWorld?.theme_key).isDark;
  const activeTabId = `floorplan-tab-${place.id}-${activeFloor.id}`;
  const secretColors = getSecretRoomBadgeColors(normalizedTod, isDarkTheme);
  const isSelectedHere = Boolean(selectedEntry && userRoomId === selectedEntry.room.id);
  const isSelectedBusy = Boolean(selectedEntry && movingRoomId === selectedEntry.room.id);
  const isSelectedSecret = Boolean(selectedEntry && isSecretBasementRoom(selectedEntry.room));
  const selectedSpecialIcon = selectedEntry ? normalizeSpecialRoomIcon(selectedEntry.room.icon) : null;
  const effectiveNowMs = nowMs || Date.now();
  const selectedStaticOccupants = selectedEntry
    ? selectedEntry.occupants.filter((ch) => !activeTransitIds.has(ch.id))
    : [];
  const incomingToSelected = selectedEntry
    ? sampledPoses.filter((p) => p.transit.to_room_id === selectedEntry.room.id)
    : [];
  const dressingInSelected = selectedEntry
    ? sampledPoses.filter(
        (p) =>
          p.transit.from_room_id === selectedEntry.room.id &&
          p.transit.to_room_id !== selectedEntry.room.id &&
          isTransitDressing(p.transit, effectiveNowMs),
      )
    : [];

  return (
    <div className="floorplan-shell" data-tod={normalizedTod}>
      {floors.length >= 2 && (
        <div
          ref={tabListRef}
          role="tablist" aria-label={`${place.name}楼层切换`} onKeyDown={handleTabListKeyDown}
          {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
          className="floorplan-floor-tabs no-scrollbar tide-tab-scroll w-full min-w-0"
        >
          {floors.map((floor) => {
            const isActive = floor.id === activeFloor.id;
            const fRooms = roomsByFloorId.get(floor.id) ?? [];
            const isBasement = isBasementFloor(floor, fRooms);
            const floorRoomIcon = fRooms.find((r) => normalizeSpecialRoomIcon(r.icon))?.icon;
            const floorPresenceMap = new Map<string, { name: string; statusLabel: string | null }>();
            for (const r of fRooms) {
              for (const ch of occupantsByRoomId.get(r.id) ?? []) {
                if (!activeTransitIds.has(ch.id)) {
                  floorPresenceMap.set(ch.id, { name: ch.name, statusLabel: null });
                }
              }
            }
            let hasWalkingOnFloor = false;
            for (const pose of sampledPoses) {
              const onThisFloor =
                pose.scope === 'floor' &&
                pose.place_id === place.id &&
                resolveFloorId(pose.floor_id) === floor.id;
              const headingToThisFloor =
                pose.transit.to_place_id === place.id &&
                resolveFloorId(pose.transit.to_floor_id) === floor.id;
              if (onThisFloor || headingToThisFloor) {
                hasWalkingOnFloor = true;
                const charId = pose.transit.character_id;
                const displayName =
                  charInfoById.get(charId)?.name || pose.transit.character_name || '角色';
                const statusLabel = isTransitDressing(pose.transit, effectiveNowMs)
                  ? getTransitDressShortLabel(pose.transit)
                  : '步行中';
                floorPresenceMap.set(charId, { name: displayName, statusLabel });
              }
            }
            const fEntries = Array.from(floorPresenceMap.values());
            const hasUser = Boolean(userRoomId && fRooms.some((r) => r.id === userRoomId));
            const names = fEntries
              .map((c) => (c.statusLabel ? `${c.name}（${c.statusLabel}）` : c.name))
              .join('、');
            const tabAria = [
              floor.name,
              isBasement ? '仅邀约进入' : null,
              hasUser ? '你在这里' : null,
              fEntries.length ? `${fEntries.length}位角色：${names}` : null,
            ].filter(Boolean).join('，');
            return (
              <button
                key={floor.id} id={`floorplan-tab-${place.id}-${floor.id}`} type="button" role="tab"
                aria-controls={panelId} aria-selected={isActive} aria-label={tabAria}
                tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : isActive ? 0 : -1}
                data-testid={`floorplan-floor-tab-${floor.id}`}
                onClick={(e) => {
                  onChangeFloor(floor.id);
                  scrollTabIntoView(e.currentTarget);
                }}
                onFocus={(e) => scrollTabIntoView(e.currentTarget)}
                {...(isActive ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
                className={`tide-tab floorplan-floor-tab ${FOCUS_RING}`}
              >
                {isBasement ? (
                  <span className="inline-flex items-center shrink-0" style={{ color: secretColors.dot }}>
                    <RoomAccentIcon icon={floorRoomIcon} fallback="key-round" className="w-3.5 h-3.5 shrink-0" />
                  </span>
                ) : (
                  <Layers className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                )}
                <span>{floor.name}</span>
                {hasUser && <span className="floorplan-tab-me" title="你当前在这一层">我</span>}
                {fEntries.length > 0 && (
                  <span
                    className={`floorplan-tab-count${hasWalkingOnFloor ? ' is-walking' : ''}`}
                    title={names}
                  >
                    {hasWalkingOnFloor && <span className="floorplan-tab-walk-dot" aria-hidden="true" />}
                    {fEntries.length}人
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}

      <div
        role={floors.length >= 2 ? 'tabpanel' : undefined} id={panelId}
        aria-labelledby={floors.length >= 2 ? activeTabId : undefined}
        className="flex flex-col gap-3 min-w-0"
      >
        <div ref={canvasRef} data-testid="floorplan-canvas" data-tod={normalizedTod} className="floorplan-canvas">
          {showBgImage && bgSrc ? (
            <>
              <img
                key={bgSrc} data-testid="floorplan-bg-img" src={bgSrc} decoding="async" className="floorplan-bg-img"
                alt={`${place.name} ${activeFloor.name} 俯视室内平面图`} onError={() => setFailedBgUrl(bgSrc)}
              />
              <div className="floorplan-atmosphere" aria-hidden="true" />
            </>
          ) : (
            <FloorplanSvgFallback placeName={place.name} floorName={activeFloor.name} rooms={floorRooms} selectedRoomId={effectiveSelectedId} />
          )}

          {adjusting && (
            <div className="floorplan-adjust-banner">
              <Move className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>拖拽房间定位标调整坐标，松手保存</span>
            </div>
          )}

          {floorRooms.map((item) => {
            const { room, occupants } = item;
            const staticPinOccupants = occupants.filter((ch) => !activeTransitIds.has(ch.id));
            const hasStaticOccupants = staticPinOccupants.length > 0;
            const isDragging = dragState?.roomId === room.id;
            const isPending = !isDragging && pendingPos?.roomId === room.id;
            const x = isDragging ? dragState.x : isPending ? pendingPos.x : item.x;
            const y = isDragging ? dragState.y : isPending ? pendingPos.y : item.y;
            const isHere = userRoomId === room.id;
            const isSelected = effectiveSelectedId === room.id;
            const isSecretRoom = isSecretBasementRoom(room);
            const roomSpecialIcon = normalizeSpecialRoomIcon(room.icon);
            const pinLabelNode =
              isSecretRoom || roomSpecialIcon ? (
                <span className="floorplan-pin-label">
                  <span className="inline-flex items-center gap-1 max-w-full align-bottom">
                    {isSecretRoom && (
                      <span
                        aria-hidden="true"
                        className="w-1.5 h-1.5 rounded-full shrink-0"
                        style={{ backgroundColor: secretColors.dot }}
                      />
                    )}
                    <span
                      className="inline-flex items-center shrink-0"
                      style={isSecretRoom ? { color: secretColors.dot } : undefined}
                    >
                      <RoomAccentIcon
                        icon={room.icon}
                        fallback={isSecretRoom ? 'key-round' : undefined}
                        className="w-3 h-3 shrink-0"
                      />
                    </span>
                    <span className="truncate">{room.name}</span>
                  </span>
                </span>
              ) : (
                <span className="floorplan-pin-label">{room.name}</span>
              );
            const bubbleResult =
              hasStaticOccupants && !adjusting
                ? pickRepresentativeBubble(
                    staticPinOccupants.map((ch) => ({ ...ch, transit: null })),
                    {
                      scope: 'l2',
                      maxChars: isNarrowFloorplan ? 10 : 14,
                    },
                  )
                : null;
            const bubblePlacement = computeBubblePlacement(x, y, 'l2');
            const hasBubble = Boolean(bubbleResult && bubbleResult.items.length > 0);
            const bubbleFullSummary = hasBubble && bubbleResult
              ? bubbleResult.items.map((it) => it.fullText).join(' / ')
              : null;
            const pinAria = [
              room.name,
              isSecretRoom ? '仅邀约进入' : null,
              isHere ? '你当前在此' : null,
              hasStaticOccupants ? `在场角色：${staticPinOccupants.map((c) => c.name).join('、')}` : '当前无人',
              bubbleFullSummary,
              adjusting ? `坐标 ${x}%, ${y}%，可拖拽调整` : '单击选中，双击直接进入房间',
            ].filter(Boolean).join('，');
            const avatarRow = (hasStaticOccupants || isHere) ? (
              <span className="floorplan-pin-avatars">
                {staticPinOccupants.map((ch) => (
                  <span key={ch.id} className="floorplan-avatar-slot">
                    <StorybookAvatar char={ch} size={32} moodWhisper={ch.mood_whisper} />
                  </span>
                ))}
                {isHere && <span data-testid={`floorplan-user-here-${room.id}`} className="floorplan-me-seal" title="你当前在这里">我</span>}
              </span>
            ) : null;
            return (
              <button
                key={room.id} type="button" data-testid={`floorplan-room-pin-${room.id}`}
                aria-pressed={isSelected} aria-label={pinAria} title={bubbleFullSummary ?? undefined}
                className={`floorplan-room-pin${isSelected ? ' is-selected' : ''}${hasStaticOccupants ? ' has-char' : ''}${hasBubble ? ' has-bubble' : ''}${isHere ? ' is-here' : ''}${adjusting ? ' adjusting' : ''}${isDragging ? ' is-dragging' : ''}`}
                style={{ left: `clamp(var(--fp-pad-x), ${x}%, calc(100% - var(--fp-pad-x)))`, top: `clamp(var(--fp-pad-y), ${y}%, calc(100% - var(--fp-pad-y)))` }}
                onPointerDown={(e) => onPinDown(item, e)} onPointerMove={(e) => onPinMove(room.id, e)}
                onPointerUp={(e) => onPinEnd(room.id, e, true)} onPointerCancel={(e) => onPinEnd(room.id, e, false)}
                onClick={() => setSelectedRoomId(room.id)}
                onDoubleClick={() => { if (!adjusting && movingRoomId !== room.id) onEnterRoom(room.id); }}
              >
                {hasBubble && bubbleResult && (
                  <CharacterThoughtBubble
                    data-testid={`l2-thought-bubble-${room.id}`}
                    items={bubbleResult.items}
                    variant="floating"
                    placement={bubblePlacement}
                    tod={normalizedTod}
                    paused={isNarrowFloorplan && !isSelected}
                    className="floorplan-room-bubble"
                  />
                )}
                {hasStaticOccupants ? (
                  <>
                    {avatarRow}
                    {pinLabelNode}
                    {adjusting && <span className="floorplan-coord-badge">{x}%, {y}%</span>}
                  </>
                ) : (
                  <>
                    {pinLabelNode}
                    {adjusting && <span className="floorplan-coord-badge">{x}%, {y}%</span>}
                    {avatarRow}
                  </>
                )}
              </button>
            );
          })}

          {activeFloorPoses.map((pose) => {
            const charId = pose.transit.character_id;
            const known = charInfoById.get(charId);
            const avatarChar = known ?? {
              id: charId,
              name: pose.transit.character_name || '角色',
              avatar_url: null,
              activity_text: '',
              sleep_state: 'awake',
              mood_whisper: null,
            };
            const destRoomName = pose.transit.to_room_name || pose.transit.to_room_id;
            const dressing = isTransitDressing(pose.transit, effectiveNowMs);
            const maxChars = isNarrowFloorplan ? 12 : 16;
            const dressingBubble = dressing
              ? formatFloorplanDressingBubble(pose.transit, destRoomName, effectiveNowMs, maxChars)
              : null;
            const walkBubble = dressingBubble
              ? {
                  charId,
                  charName: avatarChar.name,
                  kind: 'walking' as const,
                  text: dressingBubble.text,
                  fullText: dressingBubble.fullText,
                }
              : selectThoughtBubble(
                  {
                    ...avatarChar,
                    transit: { ...pose.transit, to_room_name: destRoomName },
                  },
                  {
                    scope: 'l2',
                    nowMs: effectiveNowMs,
                    transitGraceMs: 5_000,
                    maxChars,
                  },
                );
            const walkPlacement = computeBubblePlacement(pose.x, pose.y, 'l2');
            const actorAriaLabel = dressing
              ? `${avatarChar.name} ${formatTransitHeadline(pose.transit, destRoomName, effectiveNowMs)}（${formatTransitRemainingLabel(pose.transit, effectiveNowMs) || `还剩 ${pose.remainingSec} 秒`}）`
              : `${avatarChar.name} 正在去往 ${destRoomName}，还剩 ${pose.remainingSec} 秒`;
            return (
              <div
                key={charId}
                data-testid={`floorplan-walking-actor-${charId}`}
                data-phase={dressing ? 'dressing' : 'walking'}
                aria-label={actorAriaLabel}
                title={walkBubble?.fullText}
                className="floorplan-walking-actor"
                style={{
                  left: `clamp(24px, ${pose.x}%, calc(100% - 24px))`,
                  top: `clamp(24px, ${pose.y}%, calc(100% - 24px))`,
                }}
              >
                {walkBubble && (
                  <CharacterThoughtBubble
                    data-testid={`l2-walking-bubble-${charId}`}
                    item={walkBubble}
                    variant="floating"
                    placement={walkPlacement}
                    tod={normalizedTod}
                    className="floorplan-walking-bubble"
                  />
                )}
                <span className="floorplan-walking-avatar">
                  <StorybookAvatar char={avatarChar} size={34} moodWhisper={avatarChar.mood_whisper} />
                </span>
              </div>
            );
          })}
        </div>

        {selectedEntry ? (
          <div data-testid="floorplan-selected-bar" className="floorplan-selected-bar">
            <div className="min-w-0 flex-1 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                {isSelectedSecret && (
                  <span
                    aria-hidden="true"
                    data-testid={`floorplan-secret-dot-${selectedEntry.room.id}`}
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: secretColors.dot }}
                  />
                )}
                {!isSelectedSecret && selectedSpecialIcon && (
                  <span className="inline-flex items-center shrink-0 floorplan-muted">
                    <RoomAccentIcon icon={selectedEntry.room.icon} className="w-3.5 h-3.5 shrink-0" />
                  </span>
                )}
                <h3 className="text-[15px] font-bold truncate">{selectedEntry.room.name}</h3>
                {isSelectedHere && (
                  <span data-testid={`user-here-badge-${selectedEntry.room.id}`} className="town-me-tag shrink-0">
                    <MapPin className="w-3 h-3" aria-hidden="true" />我在这
                  </span>
                )}
                {floors.length >= 2 && <span className="text-[11px] font-medium floorplan-muted">{activeFloor.name}</span>}
                {isSelectedSecret && (
                  <span
                    data-testid={`floorplan-invite-only-badge-${selectedEntry.room.id}`}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-semibold shrink-0 max-w-full"
                    style={{
                      backgroundColor: secretColors.bg,
                      border: secretColors.border,
                      color: secretColors.text,
                    }}
                    title="专属秘密空间，不参与日常自动排班，需邀约或手动进入"
                  >
                    <RoomAccentIcon icon={selectedEntry.room.icon} fallback="key-round" className="w-2.5 h-2.5 shrink-0" />
                    <span>仅邀约进入</span>
                  </span>
                )}
              </div>
              <p className="text-xs leading-relaxed line-clamp-2 floorplan-muted">
                {selectedEntry.room.description || '安静舒适的小空间，点右侧按钮即可进入聊聊。'}
              </p>
              {dressingInSelected.length > 0 && (
                <div
                  data-testid="floorplan-dressing-status"
                  role="status"
                  aria-live="polite"
                  className="floorplan-incoming-bar"
                >
                  <Sparkles className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 min-w-0">
                    {dressingInSelected.map((pose) => {
                      const charId = pose.transit.character_id;
                      const name = charInfoById.get(charId)?.name || pose.transit.character_name || '她';
                      const destName = pose.transit.to_room_name || pose.transit.to_room_id;
                      const remainingLabel =
                        formatTransitRemainingLabel(pose.transit, effectiveNowMs) ||
                        `还剩 ${pose.remainingSec}s`;
                      return (
                        <span key={charId} className="truncate max-w-full">
                          <strong className="font-semibold">{name}</strong>{' '}
                          {formatTransitHeadline(pose.transit, destName, effectiveNowMs)}（{remainingLabel}）
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}
              {incomingToSelected.length > 0 && (
                <div
                  data-testid="floorplan-incoming-status"
                  role="status"
                  aria-live="polite"
                  className="floorplan-incoming-bar"
                >
                  <Footprints className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 min-w-0">
                    {incomingToSelected.map((pose) => {
                      const charId = pose.transit.character_id;
                      const name = charInfoById.get(charId)?.name || pose.transit.character_name || '她';
                      const dressing = isTransitDressing(pose.transit, effectiveNowMs);
                      const remainingLabel =
                        formatTransitRemainingLabel(pose.transit, effectiveNowMs) ||
                        `还剩 ${pose.remainingSec}s`;
                      return (
                        <span key={charId} className="truncate max-w-full">
                          {dressing ? (
                            <>
                              <strong className="font-semibold">{name}</strong>{' '}
                              {getTransitDressLabel(pose.transit)}，稍后走过来（{remainingLabel}）
                            </>
                          ) : (
                            <>
                              <strong className="font-semibold">{name}</strong> 正在走过来（还剩 {pose.remainingSec}s）
                            </>
                          )}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}
              {selectedStaticOccupants.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1.5">
                  {selectedStaticOccupants.map((ch) => {
                    const mood = ch.mood_whisper?.trim() || null;
                    const act = ch.activity_text || (ch.sleep_state === 'asleep' ? '正在熟睡' : '待在房间里');
                    return (
                      <div key={ch.id} className="inline-flex flex-wrap items-center gap-1 max-w-full">
                        <button
                          type="button" disabled={isSelectedBusy} onClick={() => onEnterRoom(selectedEntry.room.id, ch.name)}
                          aria-label={`进入${selectedEntry.room.name}并向${ch.name}搭话`} title={`点击直接进房并 @${ch.name}`}
                          className={`town-char-pill hover:border-[var(--t-accent)] motion-safe:transition-colors cursor-pointer disabled:opacity-60 max-w-full ${FOCUS_RING}`}
                        >
                          <StorybookAvatar char={ch} size={24} moodWhisper={mood} />
                          <span className="truncate text-xs">
                            <strong className="font-bold">{ch.name}</strong>
                            <span className="floorplan-muted"> · {act}</span>
                          </span>
                        </button>
                        {mood && (
                          <span data-testid={`floorplan-char-mood-${ch.id}`} className="floorplan-mood-chip" title={mood}>
                            <Sparkles className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                            <span className="truncate">{mood}</span>
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : incomingToSelected.length === 0 && dressingInSelected.length === 0 ? (
                <p className="text-[11.5px] floorplan-muted">房间此刻安静空着 · 双击平面图房间名也可直接进房</p>
              ) : null}
            </div>
            <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 w-full sm:w-auto shrink-0">
              <button
                type="button" data-testid="floorplan-enter-btn" disabled={isSelectedBusy}
                onClick={() => onEnterRoom(selectedEntry.room.id)} className={`floorplan-enter-btn ${FOCUS_RING}`}
              >
                {isSelectedBusy ? <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" /> : <MessageCircle className="w-3.5 h-3.5" aria-hidden="true" />}
                <span>进入房间聊</span>
              </button>
              <button
                type="button" data-testid="floorplan-move-btn" disabled={isSelectedBusy || isSelectedHere}
                onClick={() => onMoveToRoom(selectedEntry.room.id)} className={`floorplan-move-btn ${FOCUS_RING}`}
              >
                {isSelectedHere ? '已在此房间' : '仅移动到这'}
              </button>
            </div>
          </div>
        ) : (
          <div className="floorplan-selected-bar text-xs floorplan-muted">
            该楼层暂未布置房间，可在「空间与底图管理」中添加房间。
          </div>
        )}
      </div>
    </div>
  );
}

export default PlaceFloorplanView;
