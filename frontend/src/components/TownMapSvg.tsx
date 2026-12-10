import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { Footprints, Move, Loader2 } from 'lucide-react';
import '../styles/town-map.css';
import { buildApiUrl, isCharacterTransitExpired } from '../lib/api';
import {
  computeBubblePlacement,
  pickRepresentativeBubble,
  selectThoughtBubble,
} from '../lib/thoughtBubble';
import type { CharacterTransit, MapCharacterBrief, TimeOfDay, TownMapPlace } from '../lib/types';
import { useAppStore } from '../stores/appStore';
import { CharacterThoughtBubble, useMediaQuery } from './CharacterThoughtBubble';
import { sampleTransitPose, useActiveTransitClock } from './PlaceFloorplanView';
import { StorybookAvatar } from './StorybookAvatar';

export { StorybookAvatar } from './StorybookAvatar';
export type { StorybookAvatarProps } from './StorybookAvatar';

// Preserved empty export for backward compatibility while TownMapPage cleans up inline <style>
export const TOWN_STYLE_A_CSS = '';

const EMPTY_IDS: string[] = [];

function clampCoord(val: number, min: number, max: number): number {
  return Math.round(Math.min(max, Math.max(min, val)) * 10) / 10;
}

type TownAvatarChar = Pick<
  MapCharacterBrief,
  'id' | 'name' | 'avatar_url' | 'activity_text' | 'sleep_state' | 'mood_whisper'
>;

interface TownWalkingActor {
  charId: string;
  avatarChar: TownAvatarChar;
  x: number;
  y: number;
  remainingSec: number;
  toPlaceId: string;
  toPlaceName: string;
  transit: CharacterTransit;
}

function isCrossBuildingTransit(transit: CharacterTransit): boolean {
  if (transit.from_place_id && transit.to_place_id && transit.from_place_id !== transit.to_place_id) {
    return true;
  }
  return transit.waypoints.some((w) => w.scope === 'town');
}

interface TownMapSvgProps {
  tod: TimeOfDay;
  places: TownMapPlace[];
  userRoomId: string | null;
  userPlaceId: string | null;
  userRoomName: string | null;
  bgImageUrl?: string | null;
  bgNightImageUrl?: string | null;
  adjustMode?: boolean;
  savingPlaceId?: string | null;
  onSelectPlace: (placeId: string) => void;
  onUpdatePlaceCoords?: (placeId: string, mapX: number, mapY: number) => void;
}

export function TownMapSvg({
  tod,
  places,
  userPlaceId,
  userRoomName,
  bgImageUrl,
  bgNightImageUrl,
  adjustMode = false,
  savingPlaceId = null,
  onSelectPlace,
  onUpdatePlaceCoords,
}: TownMapSvgProps) {
  const artFrameRef = useRef<HTMLDivElement | null>(null);
  const [dragState, setDragState] = useState<{
    placeId: string;
    x: number;
    y: number;
    moved: boolean;
  } | null>(null);

  const transitsByChar = useAppStore((s) => s.transitsByChar);
  const storeCharacters = useAppStore((s) => s.characters);
  const clearCharacterTransit = useAppStore((s) => s.clearCharacterTransit);
  const isCompactL1 = useMediaQuery('(max-width: 1023px), (orientation: portrait)');

  const enabledPlaces = useMemo(() => places.filter((p) => p.enabled !== false), [places]);

  const { charInfoById, placeMetaById, crossBuildingCandidates } = useMemo(() => {
    const infoMap = new Map<string, TownAvatarChar>();
    const pMap = new Map<string, { name: string; x: number; y: number }>();
    const transitMap = new Map<string, CharacterTransit>();

    for (const ch of storeCharacters) {
      if (ch.enabled === false) continue;
      infoMap.set(ch.id, {
        id: ch.id,
        name: ch.name,
        avatar_url: ch.avatar_url,
        activity_text: ch.activity_text ?? '',
        sleep_state: ch.sleep_state,
        mood_whisper: ch.mood_whisper ?? null,
      });
      if (ch.transit) transitMap.set(ch.id, ch.transit);
    }

    for (const p of enabledPlaces) {
      pMap.set(p.id, {
        name: p.name,
        x: clampCoord(p.map_x, 9.5, 90.5),
        y: clampCoord(p.map_y, 12, 88),
      });
      for (const ch of p.characters ?? []) {
        const prev = infoMap.get(ch.id);
        infoMap.set(ch.id, {
          id: ch.id,
          name: ch.name || prev?.name || '角色',
          avatar_url: ch.avatar_url ?? prev?.avatar_url ?? null,
          activity_text: ch.activity_text || prev?.activity_text || '',
          sleep_state: ch.sleep_state ?? prev?.sleep_state,
          mood_whisper: ch.mood_whisper !== undefined ? ch.mood_whisper : (prev?.mood_whisper ?? null),
        });
        if (ch.transit) transitMap.set(ch.id, ch.transit);
      }
    }

    for (const [charId, transit] of Object.entries(transitsByChar)) {
      if (transit) transitMap.set(charId, transit);
    }

    const crossCandidates: CharacterTransit[] = [];
    for (const t of transitMap.values()) {
      if (isCrossBuildingTransit(t)) {
        crossCandidates.push(t);
      }
    }

    return {
      charInfoById: infoMap,
      placeMetaById: pMap,
      crossBuildingCandidates: crossCandidates,
    };
  }, [enabledPlaces, storeCharacters, transitsByChar]);

  const nowMs = useActiveTransitClock(crossBuildingCandidates);

  const expiredCrossTransitIds = useMemo(() => {
    if (nowMs === 0) return EMPTY_IDS;
    const expired: string[] = [];
    for (const [charId, transit] of Object.entries(transitsByChar)) {
      if (isCrossBuildingTransit(transit) && isCharacterTransitExpired(transit, undefined, nowMs)) {
        expired.push(charId);
      }
    }
    return expired.length > 0 ? expired : EMPTY_IDS;
  }, [transitsByChar, nowMs]);

  useEffect(() => {
    if (expiredCrossTransitIds.length === 0) return;
    for (const charId of expiredCrossTransitIds) {
      clearCharacterTransit(charId);
    }
  }, [expiredCrossTransitIds, clearCharacterTransit]);

  const activeTownActors: TownWalkingActor[] = [];
  const incomingByPlaceId = new Map<string, TownWalkingActor[]>();
  const walkingByCharId = new Map<string, TownWalkingActor>();

  for (const transit of crossBuildingCandidates) {
    if (isCharacterTransitExpired(transit, undefined, nowMs)) continue;
    const pose = sampleTransitPose(transit, nowMs);
    if (!pose) continue;

    let x = pose.x;
    let y = pose.y;
    if (pose.scope !== 'town') {
      const townSegs = transit.waypoints.filter((w) => w.scope === 'town');
      if (townSegs.length > 0) {
        if (pose.progress <= townSegs[0].t_start) {
          x = townSegs[0].from_x;
          y = townSegs[0].from_y;
        } else {
          const lastTown = townSegs[townSegs.length - 1];
          x = lastTown.to_x;
          y = lastTown.to_y;
        }
      } else {
        const fromMeta = placeMetaById.get(transit.from_place_id);
        const toMeta = placeMetaById.get(transit.to_place_id);
        if (fromMeta && toMeta) {
          x = fromMeta.x + (toMeta.x - fromMeta.x) * pose.progress;
          y = fromMeta.y + (toMeta.y - fromMeta.y) * pose.progress;
        }
      }
    }

    const charId = transit.character_id;
    const avatarChar: TownAvatarChar = charInfoById.get(charId) ?? {
      id: charId,
      name: transit.character_name || '角色',
      avatar_url: null,
      activity_text: '',
      sleep_state: 'awake',
      mood_whisper: null,
    };
    const toPlaceName =
      transit.to_place_name || placeMetaById.get(transit.to_place_id)?.name || transit.to_place_id;

    const actor: TownWalkingActor = {
      charId,
      avatarChar,
      x,
      y,
      remainingSec: pose.remainingSec,
      toPlaceId: transit.to_place_id,
      toPlaceName,
      transit,
    };
    activeTownActors.push(actor);
    walkingByCharId.set(charId, actor);
    if (transit.to_place_id) {
      const list = incomingByPlaceId.get(transit.to_place_id) ?? [];
      list.push(actor);
      incomingByPlaceId.set(transit.to_place_id, list);
    }
  }

  const hasCustomArt = Boolean(bgImageUrl || bgNightImageUrl);
  const showNightArt = tod === 'night' && Boolean(bgNightImageUrl);
  const dayImgSrc = bgImageUrl ? buildApiUrl(bgImageUrl) : null;
  const nightImgSrc = bgNightImageUrl ? buildApiUrl(bgNightImageUrl) : null;
  const activeBgSrc = showNightArt ? nightImgSrc : (dayImgSrc || nightImgSrc);
  const activeBgAlt = showNightArt ? '潮汐小镇深夜手绘全景底图' : '潮汐小镇手绘全景底图';

  const computePercentCoords = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const el = artFrameRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const rawX = ((clientX - rect.left) / rect.width) * 100;
    const rawY = ((clientY - rect.top) / rect.height) * 100;
    return {
      x: clampCoord(rawX, 9.5, 90.5),
      y: clampCoord(rawY, 12, 88),
    };
  };

  const handlePinPointerDown = (place: TownMapPlace, e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!adjustMode) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragState({
      placeId: place.id,
      x: clampCoord(place.map_x, 9.5, 90.5),
      y: clampCoord(place.map_y, 12, 88),
      moved: false,
    });
  };

  const handlePinPointerMove = (place: TownMapPlace, e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!adjustMode || !dragState || dragState.placeId !== place.id) return;
    const next = computePercentCoords(e.clientX, e.clientY);
    if (!next) return;
    setDragState({
      placeId: place.id,
      x: next.x,
      y: next.y,
      moved: true,
    });
  };

  const handlePinPointerUp = (place: TownMapPlace, e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!adjustMode || !dragState || dragState.placeId !== place.id) return;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore if already released
    }
    const finalCoords = computePercentCoords(e.clientX, e.clientY) ?? {
      x: dragState.x,
      y: dragState.y,
    };
    const wasMoved = dragState.moved;
    setDragState(null);
    if (wasMoved && onUpdatePlaceCoords) {
      onUpdatePlaceCoords(place.id, finalCoords.x, finalCoords.y);
    }
  };

  return (
    <div
      data-testid="town-map-canvas"
      data-tod={tod}
      className="town-map-canvas"
    >
      {/* Art Layer (Full 16:9 on desktop landscape, top 16:10 panoramic frame on narrow/portrait) */}
      <div ref={artFrameRef} className="town-art-frame">
        {hasCustomArt && activeBgSrc ? (
          <>
            <img
              key={activeBgSrc}
              data-testid="town-bg-img"
              src={activeBgSrc}
              alt={activeBgAlt}
              decoding="async"
              className="town-bg-img town-bg-layer"
            />
            <div className={`town-art-atmosphere ${showNightArt ? 'has-night-art' : ''}`} />
          </>
        ) : (
          <svg
            data-testid="town-svg-fallback"
            role="img"
            className="town-map-svg"
            viewBox="0 0 1200 690"
            preserveAspectRatio="xMidYMid slice"
            aria-label="潮汐小镇手绘俯视底图"
          >
            <defs>
              <linearGradient id="townSkyGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--map-sky)" />
                <stop offset="100%" stopColor="var(--map-meadow)" />
              </linearGradient>
              <filter id="townGlowSoft" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Background sky & rolling meadow hills */}
            <rect width="1200" height="690" fill="url(#townSkyGrad)" />
            <path
              d="M0 150 Q210 88 430 144 T890 124 T1200 146 L1200 690 L0 690 Z"
              fill="var(--map-hill)"
            />
            <path
              d="M0 236 Q300 182 610 228 T1200 208 L1200 690 L0 690 Z"
              fill="var(--map-meadow)"
            />
            <ellipse cx="970" cy="595" rx="280" ry="120" fill="var(--map-hill-2)" opacity="0.55" />
            <ellipse cx="210" cy="615" rx="260" ry="110" fill="var(--map-hill-2)" opacity="0.45" />

            {/* Night stars & crescent moon */}
            <g opacity="var(--star-opacity)" fill="#fff3c4">
              <circle cx="145" cy="52" r="2.2" />
              <circle cx="290" cy="36" r="1.6" />
              <circle cx="470" cy="62" r="2" />
              <circle cx="670" cy="38" r="2.4" />
              <circle cx="840" cy="58" r="1.8" />
              <circle cx="1040" cy="44" r="2.2" />
              <path
                d="M1115 48 A16 16 0 1 1 1098 70 A12 12 0 1 0 1115 48 Z"
                fill="#ffe79e"
              />
            </g>

            {/* Winding river & shimmering reflections */}
            <path
              d="M-20 390 C175 352 300 442 495 402 C690 362 815 292 1005 330 C1100 348 1160 322 1225 334 L1225 394 C1150 384 1090 412 990 392 C810 356 690 426 495 466 C300 504 170 416 -20 452 Z"
              fill="var(--map-river)"
            />
            <path
              d="M75 415 Q160 403 245 420 M515 426 Q600 410 665 392 M875 350 Q955 344 1030 358"
              stroke="var(--map-river-shine)"
              strokeWidth="4"
              strokeLinecap="round"
              fill="none"
              opacity="0.72"
            />

            {/* Cobblestone roads connecting the 4 corners */}
            <path
              d="M165 245 C340 278 495 292 645 258 C780 228 890 212 1020 225"
              stroke="var(--map-road-edge)"
              strokeWidth="32"
              strokeLinecap="round"
              fill="none"
            />
            <path
              d="M165 245 C340 278 495 292 645 258 C780 228 890 212 1020 225"
              stroke="var(--map-road)"
              strokeWidth="24"
              strokeLinecap="round"
              fill="none"
            />
            <path
              d="M495 280 C485 385 415 470 175 515"
              stroke="var(--map-road-edge)"
              strokeWidth="26"
              strokeLinecap="round"
              fill="none"
            />
            <path
              d="M495 280 C485 385 415 470 175 515"
              stroke="var(--map-road)"
              strokeWidth="18"
              strokeLinecap="round"
              fill="none"
            />
            <path
              d="M735 245 C795 345 845 435 940 500"
              stroke="var(--map-road-edge)"
              strokeWidth="26"
              strokeLinecap="round"
              fill="none"
            />
            <path
              d="M735 245 C795 345 845 435 940 500"
              stroke="var(--map-road)"
              strokeWidth="18"
              strokeLinecap="round"
              fill="none"
            />

            {/* Wooden Footbridge over river */}
            <g transform="translate(472,418) rotate(-14)">
              <rect
                x="-22"
                y="-34"
                width="44"
                height="68"
                rx="6"
                fill="#c79e72"
                stroke="#8a6542"
                strokeWidth="2.5"
              />
              <line x1="-18" y1="-16" x2="18" y2="-16" stroke="#9e7750" strokeWidth="2" />
              <line x1="-18" y1="0" x2="18" y2="0" stroke="#9e7750" strokeWidth="2" />
              <line x1="-18" y1="16" x2="18" y2="16" stroke="#9e7750" strokeWidth="2" />
            </g>

            {/* Lush greenery & tree clusters */}
            <g fill="var(--map-tree-a)">
              <circle cx="32" cy="180" r="26" />
              <circle cx="52" cy="285" r="22" />
              <circle cx="485" cy="165" r="25" />
              <circle cx="515" cy="176" r="20" />
              <circle cx="675" cy="155" r="22" />
              <circle cx="1145" cy="195" r="28" />
              <circle cx="1170" cy="218" r="22" />
              <circle cx="32" cy="565" r="26" />
              <circle cx="595" cy="585" r="26" />
              <circle cx="630" cy="598" r="20" />
              <circle cx="1135" cy="540" r="28" />
            </g>
            <g fill="var(--map-tree-b)">
              <circle cx="42" cy="175" r="17" />
              <circle cx="498" cy="160" r="17" />
              <circle cx="1156" cy="190" r="19" />
              <circle cx="608" cy="578" r="18" />
              <circle cx="1142" cy="532" r="19" />
            </g>

            {/* 1. Protagonist's Home (Top Left — mirrors NAI layout beside pin at 10.5%, 22%) */}
            <g transform="translate(270,84)">
              <ellipse cx="64" cy="128" rx="92" ry="25" fill="rgba(45,62,48,0.12)" />
              <rect
                x="8"
                y="48"
                width="112"
                height="72"
                rx="6"
                fill="var(--map-wall)"
                stroke="rgba(45,45,45,0.22)"
                strokeWidth="2"
              />
              <polygon
                points="-4,54 64,6 132,54"
                fill="var(--map-roof-home)"
                stroke="rgba(45,45,45,0.2)"
                strokeWidth="2"
              />
              <rect x="92" y="14" width="16" height="26" rx="2" fill="var(--map-roof-home)" />
              <rect x="24" y="68" width="24" height="22" rx="3" fill="var(--map-win)" filter="url(#townGlowSoft)" />
              <rect x="80" y="68" width="24" height="22" rx="3" fill="var(--map-win)" filter="url(#townGlowSoft)" />
              <rect x="54" y="84" width="20" height="36" rx="3" fill="#a8744f" />
              <circle cx="36" cy="79" r="24" fill="var(--map-win-glow)" opacity="var(--lamp-opacity)" />
              <circle cx="92" cy="79" r="24" fill="var(--map-win-glow)" opacity="var(--lamp-opacity)" />
            </g>

            {/* 2. Corner Cafe (Top Right — mirrors NAI layout beside pin at 89.5%, 21%) */}
            <g transform="translate(760,92)">
              <ellipse cx="58" cy="116" rx="84" ry="22" fill="rgba(45,62,48,0.12)" />
              <rect
                x="10"
                y="46"
                width="96"
                height="62"
                rx="6"
                fill="var(--map-wall)"
                stroke="rgba(45,45,45,0.22)"
                strokeWidth="2"
              />
              <polygon
                points="2,50 58,14 114,50"
                fill="var(--map-roof-cafe)"
                stroke="rgba(45,45,45,0.2)"
                strokeWidth="2"
              />
              <path d="M16 74 L98 74 L104 86 L10 86 Z" fill="#d97b54" />
              <rect x="24" y="86" width="32" height="18" rx="3" fill="var(--map-win)" filter="url(#townGlowSoft)" />
              <rect x="68" y="84" width="18" height="24" rx="2" fill="#8f6346" />
              <circle cx="40" cy="95" r="22" fill="var(--map-win-glow)" opacity="var(--lamp-opacity)" />
            </g>

            {/* 3. Town Bookstore with 2F Terrace (Bottom Left — mirrors NAI layout beside pin at 44.5%, 80%) */}
            <g transform="translate(160,446)">
              <ellipse cx="66" cy="118" rx="90" ry="24" fill="rgba(45,62,48,0.12)" />
              <rect
                x="14"
                y="42"
                width="104"
                height="68"
                rx="6"
                fill="var(--map-wall)"
                stroke="rgba(45,45,45,0.22)"
                strokeWidth="2"
              />
              <polygon
                points="4,46 66,8 128,46"
                fill="var(--map-roof-book)"
                stroke="rgba(45,45,45,0.2)"
                strokeWidth="2"
              />
              <rect
                x="26"
                y="54"
                width="80"
                height="14"
                rx="2"
                fill="#d7c2a3"
                stroke="#9e8260"
                strokeWidth="1.5"
              />
              <rect x="28" y="76" width="26" height="22" rx="3" fill="var(--map-win)" filter="url(#townGlowSoft)" />
              <rect x="76" y="76" width="26" height="22" rx="3" fill="var(--map-win)" filter="url(#townGlowSoft)" />
              <circle cx="41" cy="87" r="22" fill="var(--map-win-glow)" opacity="var(--lamp-opacity)" />
              <circle cx="89" cy="87" r="22" fill="var(--map-win-glow)" opacity="var(--lamp-opacity)" />
            </g>

            {/* 4. Central Park Pond, Bench & Streetlamp (Bottom Right — mirrors NAI layout below pin at 83.5%, 52%) */}
            <g transform="translate(750,485)">
              <ellipse cx="105" cy="76" rx="96" ry="46" fill="var(--map-river)" opacity="0.88" />
              <ellipse cx="96" cy="70" rx="56" ry="20" fill="var(--map-river-shine)" opacity="0.48" />
              <rect x="18" y="48" width="38" height="10" rx="4" fill="#b4875e" />
              <circle cx="178" cy="40" r="22" fill="var(--map-tree-b)" />
              <circle cx="200" cy="54" r="18" fill="var(--map-tree-a)" />
              <line x1="150" y1="80" x2="150" y2="48" stroke="#535c64" strokeWidth="3" />
              <circle cx="150" cy="46" r="5" fill="#ffe194" />
              <circle cx="150" cy="46" r="20" fill="var(--map-win-glow)" opacity="var(--lamp-opacity)" />
            </g>
          </svg>
        )}

        {!hasCustomArt && <div className="town-tint-overlay" />}

        {adjustMode && (
          <div className="absolute top-3 left-3 z-20 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-black/70 text-white text-[11px] font-medium backdrop-blur-xs">
            <Move className="w-3.5 h-3.5" aria-hidden="true" />
            <span>坐标微调中：拖拽任意地点卡片，松手自动保存</span>
          </div>
        )}
      </div>

      {/* Floating Place Pins (Desktop landscape clamped overlay, narrow/portrait static 1-column stack) */}
      <div className="town-pins-layer">
        {enabledPlaces.map((place) => {
          const isDraggingThis = dragState?.placeId === place.id;
          const x = isDraggingThis ? dragState.x : clampCoord(place.map_x, 9.5, 90.5);
          const y = isDraggingThis ? dragState.y : clampCoord(place.map_y, 12, 88);
          const isMeHere = userPlaceId === place.id;
          const isSaving = savingPlaceId === place.id;
          const chars = place.characters ?? [];
          const incomingActors = incomingByPlaceId.get(place.id) ?? [];
          const roomCount = place.room_count || place.rooms?.length || 0;
          const staticChars = chars
            .filter((c) => !walkingByCharId.has(c.id))
            .map((c) => {
              const info = charInfoById.get(c.id);
              return {
                id: c.id,
                name: c.name,
                activity_text: c.activity_text || info?.activity_text || '',
                sleep_state: c.sleep_state ?? info?.sleep_state,
                mood_whisper: c.mood_whisper !== undefined ? c.mood_whisper : (info?.mood_whisper ?? null),
                transit: null,
              };
            });
          const bubbleResult = adjustMode
            ? null
            : pickRepresentativeBubble(staticChars, {
                scope: 'l1',
                maxChars: isCompactL1 ? 18 : 14,
              });
          const bubblePlacement = computeBubblePlacement(x, y, 'l1');
          const bubbleTitle =
            bubbleResult && bubbleResult.items.length > 0
              ? bubbleResult.items.map((it) => it.fullText).join(' / ')
              : undefined;

          return (
            <button
              key={place.id}
              type="button"
              data-testid={`place-card-${place.id}`}
              title={bubbleTitle}
              className={`town-place-pin ${chars.length > 0 || incomingActors.length > 0 ? 'has-char' : ''} ${
                adjustMode ? 'adjusting' : ''
              }`}
              style={{
                left: `clamp(112px, ${x}%, calc(100% - 112px))`,
                top: `clamp(64px, ${y}%, calc(100% - 64px))`,
              }}
              onPointerDown={(e) => handlePinPointerDown(place, e)}
              onPointerMove={(e) => handlePinPointerMove(place, e)}
              onPointerUp={(e) => handlePinPointerUp(place, e)}
              onClick={() => {
                if (adjustMode) return;
                onSelectPlace(place.id);
              }}
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="text-[14px] font-bold truncate">{place.name}</span>
                <span className="text-[11px] shrink-0" style={{ color: 'var(--t-ink-soft)' }}>
                  {isSaving ? (
                    <Loader2 className="w-3 h-3 animate-spin inline" aria-hidden="true" />
                  ) : adjustMode ? (
                    `${x}%, ${y}%`
                  ) : (
                    `${roomCount} 间`
                  )}
                </span>
              </div>

              {isMeHere && (
                <div className="mb-1.5">
                  <span className="town-me-tag">
                    我在这{userRoomName ? ` · ${userRoomName}` : ''}
                  </span>
                </div>
              )}

              {chars.length > 0 ? (
                <div className="flex flex-col gap-1.5 mt-1">
                  {chars.map((c) => {
                    const walkingActor = walkingByCharId.get(c.id);
                    return (
                      <div key={c.id} className="town-char-pill">
                        <StorybookAvatar char={c} size={26} />
                        <div className="min-w-0 flex-1 flex flex-col leading-tight">
                          <span className="text-[12px] font-bold truncate">{c.name}</span>
                          <span
                            className="text-[11px] truncate"
                            style={{ color: walkingActor ? 'var(--t-accent)' : 'var(--t-ink-soft)' }}
                          >
                            {walkingActor
                              ? `走向 ${walkingActor.toPlaceName} · ${walkingActor.remainingSec}s`
                              : `${c.room_name ? `${c.room_name} · ` : ''}${
                                  c.activity_text || (c.sleep_state === 'asleep' ? '正在熟睡' : '待在这里')
                                }`}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="text-[11.5px]" style={{ color: 'var(--t-ink-soft)' }}>
                  此刻安静无人 · 共 {roomCount} 处空间
                </div>
              )}

              {!adjustMode && bubbleResult && bubbleResult.items.length > 0 && (
                <CharacterThoughtBubble
                  data-testid={`l1-thought-bubble-${place.id}`}
                  items={bubbleResult.items}
                  variant={isCompactL1 ? 'inline' : 'floating'}
                  placement={bubblePlacement}
                  tod={tod}
                  className="town-l1-bubble"
                />
              )}

              {incomingActors.length > 0 && (
                <div
                  data-testid={`town-place-incoming-${place.id}`}
                  className="town-place-incoming"
                >
                  <Footprints className="w-3 h-3 shrink-0" aria-hidden="true" />
                  <span className="truncate">
                    {incomingActors
                      .map((a) => `${a.avatarChar.name} 正在走来 · ${a.remainingSec}s`)
                      .join(' / ')}
                  </span>
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* Desktop panoramic cross-building walking actors */}
      {activeTownActors.map((actor) => {
        const walkBubble = selectThoughtBubble(
          {
            ...actor.avatarChar,
            transit: { ...actor.transit, to_place_name: actor.toPlaceName },
          },
          {
            scope: 'l1',
            nowMs: nowMs || Date.now(),
            transitGraceMs: 5_000,
            maxChars: 16,
          },
        );
        const walkPlacement = computeBubblePlacement(actor.x, actor.y, 'l1');
        return (
          <div
            key={actor.charId}
            data-testid={`town-walking-actor-${actor.charId}`}
            aria-label={`${actor.avatarChar.name} 正在走向 ${actor.toPlaceName}，还剩 ${actor.remainingSec} 秒`}
            title={walkBubble?.fullText}
            className="town-walking-actor"
            style={{
              left: `clamp(44px, ${actor.x}%, calc(100% - 44px))`,
              top: `clamp(36px, ${actor.y}%, calc(100% - 36px))`,
            }}
          >
            {walkBubble && (
              <CharacterThoughtBubble
                data-testid={`l1-walking-bubble-${actor.charId}`}
                item={walkBubble}
                variant="floating"
                placement={walkPlacement}
                tod={tod}
                className="town-walking-bubble"
              />
            )}
            <span className="town-walking-avatar">
              <StorybookAvatar
                char={actor.avatarChar}
                size={32}
                moodWhisper={actor.avatarChar.mood_whisper}
              />
            </span>
          </div>
        );
      })}
    </div>
  );
}
