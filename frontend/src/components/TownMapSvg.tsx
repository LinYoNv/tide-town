import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  Anchor,
  Bed,
  BookOpen,
  Building2,
  Castle,
  Church,
  Coffee,
  Compass,
  Cpu,
  DoorOpen,
  Flame,
  FlaskConical,
  Footprints,
  Globe,
  GraduationCap,
  Heart,
  Home,
  KeyRound,
  Landmark,
  Library,
  Loader2,
  MapPin,
  Moon,
  Mountain,
  Move,
  Music,
  Palette,
  Radio,
  Rocket,
  Server,
  Shield,
  ShoppingBag,
  Sparkles,
  Star,
  Store,
  Sun,
  Sword,
  Terminal,
  TrainFront,
  Trees,
  UtensilsCrossed,
  Waves,
  type LucideIcon,
} from 'lucide-react';
import '../styles/town-map.css';
import { buildApiUrl, isCharacterTransitExpired } from '../lib/api';
import {
  computeBubblePlacement,
  pickRepresentativeBubble,
  selectThoughtBubble,
} from '../lib/thoughtBubble';
import type {
  CharacterTransit,
  MapCharacterBrief,
  TimeOfDay,
  TownMapPlace,
  WorldSummary,
  WorldThemeKey,
} from '../lib/types';
import { resolveWorldThemeKey } from '../lib/worldThemes';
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

const PLACE_ICON_MAP: Record<string, LucideIcon> = {
  home: Home,
  house: Home,
  residence: Home,
  apartment: Building2,
  building: Building2,
  building2: Building2,
  tower: Building2,
  coffee: Coffee,
  cafe: Coffee,
  tea: Coffee,
  teahouse: Coffee,
  book: BookOpen,
  bookopen: BookOpen,
  bookstore: BookOpen,
  library: Library,
  scroll: BookOpen,
  trees: Trees,
  tree: Trees,
  park: Trees,
  garden: Trees,
  forest: Trees,
  landmark: Landmark,
  plaza: Landmark,
  shrine: Landmark,
  temple: Landmark,
  castle: Castle,
  fortress: Castle,
  palace: Castle,
  church: Church,
  cathedral: Church,
  sparkles: Sparkles,
  magic: Sparkles,
  star: Star,
  observatory: Star,
  moon: Moon,
  sun: Sun,
  cpu: Cpu,
  chip: Cpu,
  cyber: Cpu,
  terminal: Terminal,
  code: Terminal,
  server: Server,
  radio: Radio,
  signal: Radio,
  compass: Compass,
  port: Anchor,
  harbor: Anchor,
  anchor: Anchor,
  waves: Waves,
  sea: Waves,
  beach: Waves,
  mountain: Mountain,
  peak: Mountain,
  key: KeyRound,
  keyround: KeyRound,
  secret: KeyRound,
  flame: Flame,
  fire: Flame,
  hearth: Flame,
  utensils: UtensilsCrossed,
  utensilscrossed: UtensilsCrossed,
  restaurant: UtensilsCrossed,
  tavern: UtensilsCrossed,
  store: Store,
  shop: Store,
  market: Store,
  shoppingbag: ShoppingBag,
  graduationcap: GraduationCap,
  academy: GraduationCap,
  school: GraduationCap,
  classroom: GraduationCap,
  flask: FlaskConical,
  flaskconical: FlaskConical,
  lab: FlaskConical,
  alchemy: FlaskConical,
  shield: Shield,
  guild: Shield,
  sword: Sword,
  arena: Sword,
  music: Music,
  theater: Music,
  palette: Palette,
  studio: Palette,
  heart: Heart,
  bed: Bed,
  inn: Bed,
  door: DoorOpen,
  dooropen: DoorOpen,
  train: TrainFront,
  trainfront: TrainFront,
  station: TrainFront,
  rocket: Rocket,
  spaceport: Rocket,
  globe: Globe,
  mappin: MapPin,
};

function resolvePlaceIcon(iconName?: string | null): LucideIcon {
  if (!iconName) return MapPin;
  const normalized = iconName.trim().toLowerCase().replace(/[\s_-]+/g, '');
  return PLACE_ICON_MAP[normalized] ?? MapPin;
}

interface GenericMapNode {
  id: string;
  sx: number;
  sy: number;
  isMeHere: boolean;
  hasChars: boolean;
}

interface GenericMapEdge {
  key: string;
  d: string;
  secondary?: boolean;
}

function buildTopologyEdges(nodes: GenericMapNode[]): GenericMapEdge[] {
  const n = nodes.length;
  if (n < 2) return [];

  const inTree = new Array<boolean>(n).fill(false);
  const minDist = new Array<number>(n).fill(Number.POSITIVE_INFINITY);
  const parent = new Array<number>(n).fill(-1);
  minDist[0] = 0;

  const pairDistSq = (a: GenericMapNode, b: GenericMapNode) => {
    const dx = a.sx - b.sx;
    const dy = a.sy - b.sy;
    return dx * dx + dy * dy;
  };

  for (let step = 0; step < n; step += 1) {
    let u = -1;
    let best = Number.POSITIVE_INFINITY;
    for (let i = 0; i < n; i += 1) {
      if (!inTree[i] && minDist[i] < best) {
        best = minDist[i];
        u = i;
      }
    }
    if (u === -1) break;
    inTree[u] = true;
    for (let v = 0; v < n; v += 1) {
      if (!inTree[v]) {
        const d2 = pairDistSq(nodes[u], nodes[v]);
        if (d2 < minDist[v]) {
          minDist[v] = d2;
          parent[v] = u;
        }
      }
    }
  }

  const edgePairs: Array<[number, number, boolean]> = [];
  const usedPairs = new Set<string>();
  const pairKey = (a: number, b: number) => (a < b ? `${a}-${b}` : `${b}-${a}`);

  for (let v = 1; v < n; v += 1) {
    const u = parent[v];
    if (u >= 0) {
      edgePairs.push([u, v, false]);
      usedPairs.add(pairKey(u, v));
    }
  }

  // Add one gentle secondary chord when >= 4 places so the topology forms an inviting circuit
  if (n >= 4) {
    let bestU = -1;
    let bestV = -1;
    let bestD2 = Number.POSITIVE_INFINITY;
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 1; j < n; j += 1) {
        if (usedPairs.has(pairKey(i, j))) continue;
        const d2 = pairDistSq(nodes[i], nodes[j]);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestU = i;
          bestV = j;
        }
      }
    }
    if (bestU >= 0 && bestV >= 0) {
      edgePairs.push([bestU, bestV, true]);
    }
  }

  return edgePairs.map(([u, v, secondary], idx) => {
    const a = nodes[u];
    const b = nodes[v];
    const mx = (a.sx + b.sx) / 2;
    const my = (a.sy + b.sy) / 2;
    const dx = b.sx - a.sx;
    const dy = b.sy - a.sy;
    const len = Math.hypot(dx, dy) || 1;
    const bend = Math.min(44, len * 0.14) * (idx % 2 === 0 ? 1 : -1);
    const cx = mx - (dy / len) * bend;
    const cy = my + (dx / len) * bend;
    return {
      key: `${a.id}__${b.id}`,
      d: `M ${a.sx.toFixed(1)} ${a.sy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${b.sx.toFixed(1)} ${b.sy.toFixed(1)}`,
      secondary,
    };
  });
}

const STAR_POINTS: ReadonlyArray<[number, number, number]> = [
  [84, 72, 1.8],
  [186, 128, 1.3],
  [272, 66, 2.1],
  [388, 108, 1.4],
  [512, 58, 1.9],
  [648, 92, 1.3],
  [792, 64, 2.2],
  [924, 118, 1.5],
  [1052, 74, 1.8],
  [1138, 146, 1.4],
  [134, 260, 1.2],
  [318, 224, 1.6],
  [860, 232, 1.5],
  [1086, 286, 1.7],
  [118, 490, 1.4],
  [444, 594, 1.5],
  [742, 612, 1.8],
  [1044, 548, 1.4],
];

function GenericWorldMapSvg({
  worldName,
  themeKey,
  tod,
  nodes,
}: {
  worldName: string;
  themeKey: WorldThemeKey;
  tod: TimeOfDay;
  nodes: GenericMapNode[];
}) {
  const edges = useMemo(() => buildTopologyEdges(nodes), [nodes]);
  const isNight = tod === 'night';

  const palette = useMemo(() => {
    switch (themeKey) {
      case 'cyber_neon':
        return {
          bgTop: isNight ? '#060a16' : '#091226',
          bgBottom: isNight ? '#0a1124' : '#0f1c36',
          glowA: 'rgba(34, 211, 238, 0.24)',
          glowB: 'rgba(244, 114, 182, 0.20)',
          grid: 'rgba(34, 211, 238, 0.14)',
          accent: '#22d3ee',
          secondary: '#f472b6',
          road: 'rgba(34, 211, 238, 0.68)',
          roadGlow: 'rgba(34, 211, 238, 0.22)',
          pedestalFill: 'rgba(19, 28, 49, 0.86)',
          pedestalStroke: 'rgba(34, 211, 238, 0.72)',
          meStroke: '#5eead4',
        };
      case 'ink_wash':
        return isNight
          ? {
              bgTop: '#131f20',
              bgBottom: '#1a2a29',
              glowA: 'rgba(115, 214, 194, 0.18)',
              glowB: 'rgba(242, 155, 139, 0.14)',
              grid: 'rgba(168, 212, 202, 0.12)',
              accent: '#73d6c2',
              secondary: '#f29b8b',
              road: 'rgba(115, 214, 194, 0.56)',
              roadGlow: 'rgba(115, 214, 194, 0.16)',
              pedestalFill: 'rgba(24, 38, 38, 0.85)',
              pedestalStroke: 'rgba(115, 214, 194, 0.65)',
              meStroke: '#f29b8b',
            }
          : {
              bgTop: '#e7eee6',
              bgBottom: '#f4f7f1',
              glowA: 'rgba(47, 111, 101, 0.14)',
              glowB: 'rgba(184, 74, 57, 0.10)',
              grid: 'rgba(47, 111, 101, 0.12)',
              accent: '#2f6f65',
              secondary: '#b84a39',
              road: 'rgba(47, 111, 101, 0.55)',
              roadGlow: 'rgba(47, 111, 101, 0.14)',
              pedestalFill: 'rgba(250, 251, 248, 0.88)',
              pedestalStroke: 'rgba(47, 111, 101, 0.62)',
              meStroke: '#b84a39',
            };
      case 'starry_academy':
        return {
          bgTop: isNight ? '#0a0c1c' : '#11152e',
          bgBottom: isNight ? '#131736' : '#1b2144',
          glowA: 'rgba(226, 183, 107, 0.22)',
          glowB: 'rgba(157, 139, 244, 0.24)',
          grid: 'rgba(226, 183, 107, 0.15)',
          accent: '#e2b76b',
          secondary: '#a998fa',
          road: 'rgba(226, 183, 107, 0.65)',
          roadGlow: 'rgba(157, 139, 244, 0.24)',
          pedestalFill: 'rgba(28, 33, 64, 0.88)',
          pedestalStroke: 'rgba(226, 183, 107, 0.72)',
          meStroke: '#8ee4d4',
        };
      case 'gothic_crimson':
        return {
          bgTop: isNight ? '#0e080c' : '#171016',
          bgBottom: isNight ? '#1a1017' : '#241821',
          glowA: 'rgba(196, 69, 88, 0.24)',
          glowB: 'rgba(212, 175, 106, 0.18)',
          grid: 'rgba(212, 175, 106, 0.15)',
          accent: '#eb7a8b',
          secondary: '#d4af6a',
          road: 'rgba(212, 175, 106, 0.62)',
          roadGlow: 'rgba(196, 69, 88, 0.22)',
          pedestalFill: 'rgba(33, 24, 31, 0.88)',
          pedestalStroke: 'rgba(212, 175, 106, 0.72)',
          meStroke: '#eb7a8b',
        };
      default:
        return isNight
          ? {
              bgTop: '#162235',
              bgBottom: '#1f2f3c',
              glowA: 'rgba(232, 163, 85, 0.20)',
              glowB: 'rgba(134, 234, 213, 0.14)',
              grid: 'rgba(226, 238, 250, 0.12)',
              accent: '#e8a355',
              secondary: '#86ead5',
              road: 'rgba(232, 163, 85, 0.6)',
              roadGlow: 'rgba(232, 163, 85, 0.18)',
              pedestalFill: 'rgba(27, 39, 56, 0.88)',
              pedestalStroke: 'rgba(232, 163, 85, 0.68)',
              meStroke: '#86ead5',
            }
          : {
              bgTop: '#e3efe6',
              bgBottom: '#f2efe4',
              glowA: 'rgba(200, 90, 58, 0.14)',
              glowB: 'rgba(44, 110, 99, 0.14)',
              grid: 'rgba(116, 98, 74, 0.14)',
              accent: '#c85a3a',
              secondary: '#2c6e63',
              road: 'rgba(154, 114, 78, 0.56)',
              roadGlow: 'rgba(200, 90, 58, 0.14)',
              pedestalFill: 'rgba(255, 253, 249, 0.9)',
              pedestalStroke: 'rgba(200, 90, 58, 0.58)',
              meStroke: '#2c6e63',
            };
    }
  }, [themeKey, isNight]);

  return (
    <svg
      data-testid="town-generic-svg"
      data-world-theme={themeKey}
      role="img"
      className="town-generic-svg"
      viewBox="0 0 1200 690"
      preserveAspectRatio="xMidYMid slice"
      aria-label={`${worldName}主题坐标地图`}
    >
      <defs>
        <linearGradient id="worldGenBgGrad" x1="0" y1="0" x2="0.4" y2="1">
          <stop offset="0%" stopColor={palette.bgTop} />
          <stop offset="100%" stopColor={palette.bgBottom} />
        </linearGradient>
        <radialGradient id="worldGenGlowA" cx="24%" cy="28%" r="48%">
          <stop offset="0%" stopColor={palette.glowA} />
          <stop offset="100%" stopColor="transparent" />
        </radialGradient>
        <radialGradient id="worldGenGlowB" cx="78%" cy="74%" r="52%">
          <stop offset="0%" stopColor={palette.glowB} />
          <stop offset="100%" stopColor="transparent" />
        </radialGradient>
        <pattern id="worldGenGrid" width="60" height="60" patternUnits="userSpaceOnUse">
          <path
            d="M 60 0 L 0 0 0 60"
            fill="none"
            stroke={palette.grid}
            strokeWidth="1"
          />
        </pattern>
      </defs>

      {/* Base atmospheric canvas */}
      <rect width="1200" height="690" fill="url(#worldGenBgGrad)" />
      <rect width="1200" height="690" fill="url(#worldGenGlowA)" />
      <rect width="1200" height="690" fill="url(#worldGenGlowB)" />

      {/* Theme-specific procedural terrain & ornament layer */}
      {themeKey === 'cyber_neon' && (
        <g aria-hidden="true">
          <rect width="1200" height="690" fill="url(#worldGenGrid)" opacity="0.85" />
          <path
            d="M0 540 L260 440 L540 480 L840 390 L1200 450"
            fill="none"
            stroke={palette.accent}
            strokeWidth="1.2"
            strokeOpacity="0.22"
          />
          <path
            d="M0 170 L320 210 L620 150 L920 230 L1200 180"
            fill="none"
            stroke={palette.secondary}
            strokeWidth="1.2"
            strokeOpacity="0.2"
          />
          <circle cx="600" cy="345" r="240" fill="none" stroke={palette.accent} strokeDasharray="4 10" strokeOpacity="0.2" />
          <circle cx="600" cy="345" r="380" fill="none" stroke={palette.secondary} strokeDasharray="2 14" strokeOpacity="0.16" />
        </g>
      )}

      {themeKey === 'ink_wash' && (
        <g aria-hidden="true">
          <path
            d="M0 240 Q180 120 380 205 T790 170 T1200 225 L1200 690 L0 690 Z"
            fill={palette.accent}
            opacity="0.08"
          />
          <path
            d="M0 370 Q260 275 540 345 T1010 305 T1200 355 L1200 690 L0 690 Z"
            fill={palette.accent}
            opacity="0.07"
          />
          <path
            d="M0 520 Q340 470 680 525 T1200 495"
            fill="none"
            stroke={palette.accent}
            strokeWidth="1.5"
            strokeOpacity="0.18"
          />
          <path
            d="M0 555 Q310 515 650 562 T1200 538"
            fill="none"
            stroke={palette.accent}
            strokeWidth="1"
            strokeOpacity="0.14"
          />
          <rect
            x="1096"
            y="592"
            width="42"
            height="42"
            rx="6"
            fill="none"
            stroke={palette.secondary}
            strokeWidth="1.8"
            strokeOpacity="0.32"
          />
          <circle cx="1117" cy="613" r="10" fill="none" stroke={palette.secondary} strokeWidth="1.2" strokeOpacity="0.28" />
        </g>
      )}

      {themeKey === 'starry_academy' && (
        <g aria-hidden="true">
          <circle cx="600" cy="345" r="175" fill="none" stroke={palette.accent} strokeWidth="1" strokeOpacity="0.2" />
          <circle cx="600" cy="345" r="290" fill="none" stroke={palette.secondary} strokeDasharray="5 9" strokeWidth="1.2" strokeOpacity="0.24" />
          <circle cx="600" cy="345" r="420" fill="none" stroke={palette.accent} strokeDasharray="2 12" strokeWidth="1" strokeOpacity="0.16" />
          <line x1="600" y1="30" x2="600" y2="660" stroke={palette.grid} strokeWidth="1" />
          <line x1="60" y1="345" x2="1140" y2="345" stroke={palette.grid} strokeWidth="1" />
          {STAR_POINTS.map(([cx, cy, r], i) => (
            <circle
              key={`star-${i}`}
              cx={cx}
              cy={cy}
              r={r}
              fill={i % 3 === 0 ? palette.accent : '#f2ecdd'}
              opacity={0.45 + (i % 4) * 0.12}
            />
          ))}
        </g>
      )}

      {themeKey === 'gothic_crimson' && (
        <g aria-hidden="true">
          <circle cx="600" cy="345" r="210" fill="none" stroke={palette.secondary} strokeWidth="1.2" strokeOpacity="0.22" />
          <circle cx="600" cy="345" r="228" fill="none" stroke={palette.accent} strokeDasharray="3 8" strokeWidth="1" strokeOpacity="0.26" />
          <circle cx="600" cy="345" r="360" fill="none" stroke={palette.secondary} strokeWidth="1" strokeOpacity="0.15" />
          <path
            d="M600 95 L645 300 L850 345 L645 390 L600 595 L555 390 L350 345 L555 300 Z"
            fill="none"
            stroke={palette.secondary}
            strokeWidth="1"
            strokeOpacity="0.18"
          />
          <rect
            x="28"
            y="24"
            width="1144"
            height="642"
            rx="22"
            fill="none"
            stroke={palette.secondary}
            strokeWidth="1"
            strokeOpacity="0.18"
          />
        </g>
      )}

      {themeKey === 'warm_paper' && (
        <g aria-hidden="true">
          <rect width="1200" height="690" fill="url(#worldGenGrid)" opacity="0.55" />
          <ellipse cx="320" cy="240" rx="260" ry="135" fill="none" stroke={palette.grid} strokeWidth="1.5" />
          <ellipse cx="320" cy="240" rx="170" ry="85" fill="none" stroke={palette.grid} strokeWidth="1.2" />
          <ellipse cx="890" cy="460" rx="280" ry="150" fill="none" stroke={palette.grid} strokeWidth="1.5" />
          <ellipse cx="890" cy="460" rx="180" ry="92" fill="none" stroke={palette.grid} strokeWidth="1.2" />
          <circle cx="1090" cy="110" r="36" fill="none" stroke={palette.accent} strokeOpacity="0.26" strokeWidth="1.2" />
          <path d="M1090 66 L1096 110 L1090 154 L1084 110 Z" fill={palette.accent} opacity="0.22" />
        </g>
      )}

      {/* Topological connecting roads (MST + circuit chord) */}
      <g aria-hidden="true">
        {edges.map((edge) => (
          <g key={edge.key}>
            <path
              d={edge.d}
              fill="none"
              stroke={palette.roadGlow}
              strokeWidth={edge.secondary ? 7 : 10}
              strokeLinecap="round"
            />
            <path
              d={edge.d}
              fill="none"
              stroke={palette.road}
              strokeWidth={edge.secondary ? 1.8 : 2.6}
              strokeDasharray={edge.secondary ? '5 8' : '9 7'}
              strokeLinecap="round"
              opacity={edge.secondary ? 0.62 : 0.92}
            />
          </g>
        ))}
      </g>

      {/* Abstract geometric landmark pedestals anchored at each place coordinate */}
      <g aria-hidden="true">
        {nodes.map((node) => {
          const stroke = node.isMeHere ? palette.meStroke : palette.pedestalStroke;
          return (
            <g key={`node-${node.id}`} transform={`translate(${node.sx.toFixed(1)}, ${node.sy.toFixed(1)})`}>
              <circle
                r={node.hasChars || node.isMeHere ? 34 : 26}
                fill={node.isMeHere ? palette.glowB : palette.glowA}
              />
              <circle
                r="18"
                fill={palette.pedestalFill}
                stroke={stroke}
                strokeWidth={node.isMeHere ? 2.4 : 1.6}
              />
              <circle
                r="7"
                fill={node.hasChars ? palette.accent : stroke}
                opacity={node.hasChars || node.isMeHere ? 0.92 : 0.58}
              />
            </g>
          );
        })}
      </g>
    </svg>
  );
}

export type MapAmbientKind = 'none' | 'rain' | 'snow' | 'fireflies' | 'petals';

/** WMO weather interpretation codes (as returned by Open-Meteo). */
const WMO_RAIN_CODES = new Set([51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99]);
const WMO_SNOW_CODES = new Set([71, 73, 75, 77, 85, 86]);

/**
 * Resolve which ambient overlay the town map should render.
 *
 * Prefers the structured WMO `weatherCode` when available (so night rain never spawns
 * fireflies), and falls back to the legacy Chinese-text weather matcher when the
 * backend does not provide a code.
 */
export function resolveMapAmbientKind(
  tod: TimeOfDay,
  weather?: string | null,
  season?: string | null,
  weatherCode?: number | null,
  weatherIsDay?: boolean | null,
): MapAmbientKind {
  const w = (weather ?? '').trim();
  const s = (season ?? '').trim();
  const isNight = tod === 'night' || weatherIsDay === false;

  if (typeof weatherCode === 'number' && Number.isFinite(weatherCode)) {
    if (WMO_RAIN_CODES.has(weatherCode)) return 'rain';
    if (WMO_SNOW_CODES.has(weatherCode)) return 'snow';
    if (isNight) return 'fireflies';
    if (s.includes('春')) return 'petals';
    return 'none';
  }

  if (/(暴雪|大雪|中雪|小雪|阵雪|雪)/.test(w)) return 'snow';
  if (/(雷雨|暴雨|大雨|中雨|小雨|阵雨|细雨|毛毛雨|雨)/.test(w)) return 'rain';
  if (tod === 'night') return 'fireflies';
  const isSpring = s.includes('春');
  const isClearOrCloudy = !w || /(晴|多云|少云|微风|和风|暖阳|阴|薄雾)/.test(w);
  if (isSpring && isClearOrCloudy) return 'petals';
  return 'none';
}

const RAIN_DROPS: ReadonlyArray<{ left: string; top: string; height: number; dur: string; delay: string }> = [
  { left: '9%', top: '14%', height: 24, dur: '1.65s', delay: '-0.2s' },
  { left: '17%', top: '42%', height: 28, dur: '1.9s', delay: '-1.1s' },
  { left: '25%', top: '22%', height: 22, dur: '1.55s', delay: '-0.6s' },
  { left: '34%', top: '58%', height: 30, dur: '2.05s', delay: '-1.4s' },
  { left: '42%', top: '18%', height: 25, dur: '1.75s', delay: '-0.9s' },
  { left: '51%', top: '48%', height: 28, dur: '1.85s', delay: '-0.3s' },
  { left: '60%', top: '26%', height: 23, dur: '1.6s', delay: '-1.25s' },
  { left: '68%', top: '62%', height: 29, dur: '2.0s', delay: '-0.75s' },
  { left: '76%', top: '16%', height: 24, dur: '1.7s', delay: '-1.5s' },
  { left: '84%', top: '50%', height: 27, dur: '1.95s', delay: '-0.45s' },
  { left: '91%', top: '30%', height: 22, dur: '1.62s', delay: '-1.05s' },
];

const SNOW_FLAKES: ReadonlyArray<{ left: string; top: string; size: number; dur: string; delay: string }> = [
  { left: '10%', top: '16%', size: 4, dur: '7.4s', delay: '-1.2s' },
  { left: '19%', top: '46%', size: 5, dur: '8.8s', delay: '-4.6s' },
  { left: '29%', top: '24%', size: 3.5, dur: '7.0s', delay: '-2.8s' },
  { left: '39%', top: '60%', size: 5.5, dur: '9.4s', delay: '-6.1s' },
  { left: '49%', top: '18%', size: 4, dur: '7.8s', delay: '-0.9s' },
  { left: '59%', top: '52%', size: 4.5, dur: '8.4s', delay: '-5.2s' },
  { left: '69%', top: '28%', size: 3.5, dur: '7.2s', delay: '-3.4s' },
  { left: '78%', top: '64%', size: 5, dur: '9.1s', delay: '-7.0s' },
  { left: '87%', top: '20%', size: 4, dur: '8.0s', delay: '-2.1s' },
  { left: '93%', top: '44%', size: 3.5, dur: '7.6s', delay: '-4.0s' },
];

const FIREFLIES: ReadonlyArray<{ left: string; top: string; size: number; dur: string; delay: string }> = [
  { left: '16%', top: '62%', size: 7, dur: '5.2s', delay: '-0.8s' },
  { left: '29%', top: '74%', size: 6, dur: '6.4s', delay: '-2.6s' },
  { left: '45%', top: '56%', size: 7.5, dur: '5.8s', delay: '-1.5s' },
  { left: '61%', top: '67%', size: 6.5, dur: '6.8s', delay: '-3.9s' },
  { left: '75%', top: '54%', size: 7, dur: '5.4s', delay: '-2.1s' },
  { left: '84%', top: '75%', size: 6, dur: '6.2s', delay: '-4.4s' },
];

const SPRING_PETALS: ReadonlyArray<{ left: string; top: string; dur: string; delay: string }> = [
  { left: '18%', top: '24%', dur: '10.6s', delay: '-1.8s' },
  { left: '41%', top: '52%', dur: '12.2s', delay: '-6.4s' },
  { left: '64%', top: '30%', dur: '11.4s', delay: '-4.1s' },
  { left: '82%', top: '58%', dur: '10.2s', delay: '-8.3s' },
];

function MapAmbientOverlay({ kind }: { kind: MapAmbientKind }) {
  if (kind === 'none') return null;
  return (
    <div
      data-testid="town-ambient-layer"
      data-ambient={kind}
      aria-hidden="true"
      className={`town-ambient-layer town-ambient-layer--${kind}`}
    >
      {kind === 'rain' &&
        RAIN_DROPS.map((drop, idx) => (
          <span
            key={`rain-${idx}`}
            className="town-rain-drop"
            style={
              {
                left: drop.left,
                height: `${drop.height}px`,
                '--amb-top': drop.top,
                '--amb-dur': drop.dur,
                '--amb-delay': drop.delay,
              } as CSSProperties
            }
          />
        ))}

      {kind === 'snow' &&
        SNOW_FLAKES.map((flake, idx) => (
          <span
            key={`snow-${idx}`}
            className="town-snow-flake"
            style={
              {
                left: flake.left,
                width: `${flake.size}px`,
                height: `${flake.size}px`,
                '--amb-top': flake.top,
                '--amb-dur': flake.dur,
                '--amb-delay': flake.delay,
              } as CSSProperties
            }
          />
        ))}

      {kind === 'fireflies' &&
        FIREFLIES.map((fly, idx) => (
          <span
            key={`firefly-${idx}`}
            className="town-firefly"
            style={
              {
                left: fly.left,
                top: fly.top,
                width: `${fly.size}px`,
                height: `${fly.size}px`,
                '--amb-dur': fly.dur,
                '--amb-delay': fly.delay,
              } as CSSProperties
            }
          />
        ))}

      {kind === 'petals' &&
        SPRING_PETALS.map((petal, idx) => (
          <span
            key={`petal-${idx}`}
            className="town-petal"
            style={
              {
                left: petal.left,
                '--amb-top': petal.top,
                '--amb-dur': petal.dur,
                '--amb-delay': petal.delay,
              } as CSSProperties
            }
          />
        ))}
    </div>
  );
}

interface TownMapSvgProps {
  tod: TimeOfDay;
  places: TownMapPlace[];
  userRoomId: string | null;
  userPlaceId: string | null;
  userRoomName: string | null;
  world?: WorldSummary | null;
  bgImageUrl?: string | null;
  bgNightImageUrl?: string | null;
  weather?: string | null;
  weatherCode?: number | null;
  weatherIsDay?: boolean | null;
  season?: string | null;
  ambientEnabled?: boolean;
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
  world,
  bgImageUrl,
  bgNightImageUrl,
  weather,
  weatherCode,
  weatherIsDay,
  season,
  ambientEnabled = true,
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
  const storeActiveWorld = useAppStore((s) => s.activeWorld);
  const clearCharacterTransit = useAppStore((s) => s.clearCharacterTransit);
  const isCompactL1 = useMediaQuery('(max-width: 1023px), (orientation: portrait)');

  const effectiveWorld = world ?? storeActiveWorld;
  const worldName = effectiveWorld?.name || '潮汐小镇';
  const worldThemeKey = resolveWorldThemeKey(effectiveWorld?.theme_key);

  const enabledPlaces = useMemo(() => places.filter((p) => p.enabled !== false), [places]);

  const useBuiltinSeasideSvg = useMemo(() => {
    if (effectiveWorld) {
      return effectiveWorld.id === 'tide_town';
    }
    const ids = new Set(enabledPlaces.map((p) => p.id));
    return ids.has('home') && (ids.has('cafe') || ids.has('bookstore') || ids.has('park'));
  }, [effectiveWorld, enabledPlaces]);

  const genericMapNodes = useMemo<GenericMapNode[]>(
    () =>
      enabledPlaces.map((place) => {
        const isDraggingThis = dragState?.placeId === place.id;
        const x = isDraggingThis ? dragState.x : clampCoord(place.map_x, 9.5, 90.5);
        const y = isDraggingThis ? dragState.y : clampCoord(place.map_y, 12, 88);
        return {
          id: place.id,
          sx: (x / 100) * 1200,
          sy: (y / 100) * 690,
          isMeHere: userPlaceId === place.id,
          hasChars: (place.characters?.length ?? 0) > 0,
        };
      }),
    [enabledPlaces, dragState, userPlaceId],
  );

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
  const hasDualDayNightArt = Boolean(dayImgSrc && nightImgSrc);
  const singleBgSrc = dayImgSrc || nightImgSrc;
  const activeBgAlt = showNightArt ? `${worldName}深夜全景底图` : `${worldName}全景底图`;
  const ambientKind = useMemo(
    () =>
      ambientEnabled
        ? resolveMapAmbientKind(tod, weather, season, weatherCode, weatherIsDay)
        : 'none',
    [ambientEnabled, tod, weather, season, weatherCode, weatherIsDay],
  );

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
        {hasCustomArt && singleBgSrc ? (
          <>
            {hasDualDayNightArt && dayImgSrc && nightImgSrc ? (
              <>
                <img
                  data-testid={showNightArt ? 'town-bg-day-img' : 'town-bg-img'}
                  src={dayImgSrc}
                  alt={`${worldName}全景底图`}
                  aria-hidden={showNightArt || undefined}
                  decoding="async"
                  className="town-bg-img town-bg-layer"
                />
                <img
                  data-testid={showNightArt ? 'town-bg-img' : 'town-bg-night-img'}
                  src={nightImgSrc}
                  alt={`${worldName}深夜全景底图`}
                  aria-hidden={!showNightArt || undefined}
                  decoding="async"
                  className={`town-bg-img town-bg-layer town-bg-layer--night ${
                    showNightArt ? 'is-active' : ''
                  }`}
                />
              </>
            ) : (
              <img
                data-testid="town-bg-img"
                src={singleBgSrc}
                alt={activeBgAlt}
                decoding="async"
                className="town-bg-img town-bg-layer"
              />
            )}
            <div className={`town-art-atmosphere ${showNightArt ? 'has-night-art' : ''}`} />
          </>
        ) : useBuiltinSeasideSvg ? (
          <svg
            data-testid="town-svg-fallback"
            role="img"
            className="town-map-svg"
            viewBox="0 0 1200 690"
            preserveAspectRatio="xMidYMid slice"
            aria-label={`${worldName}手绘俯视底图`}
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
        ) : (
          <GenericWorldMapSvg
            worldName={worldName}
            themeKey={worldThemeKey}
            tod={tod}
            nodes={genericMapNodes}
          />
        )}

        {!hasCustomArt && <div className="town-tint-overlay" />}

        <MapAmbientOverlay kind={ambientKind} />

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
                <span className="flex items-center gap-1.5 min-w-0">
                  {(() => {
                    const PlaceIcon = resolvePlaceIcon(place.icon);
                    return (
                      <span className="town-pin-icon-badge" aria-hidden="true">
                        <PlaceIcon className="w-3.5 h-3.5" />
                      </span>
                    );
                  })()}
                  <span className="text-[14px] font-bold truncate">{place.name}</span>
                </span>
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
