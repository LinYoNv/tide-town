/**
 * Pure client-side helpers for `tide-town-world-pack` (schema_version: 1).
 *
 * Kept strictly DOM-free at module load time so `node --test` can run directly
 * without a browser harness.
 */

export const WORLD_PACK_FORMAT = 'tide-town-world-pack' as const;
export const WORLD_PACK_SCHEMA_VERSION = 1 as const;
export const RECOMMENDED_WORLD_PROMPT_CHARS = 1200;
export const MAX_WORLD_PROMPT_CHARS = 20000;
export const MAX_PACK_PLACES = 50;
export const MAX_PACK_ROOMS = 300;
export const MAX_PACK_FLOORS_PER_PLACE = 20;
export const MAX_PACK_WORLDBOOK_ENTRIES = 200;

export const ALLOWED_THEME_KEYS = [
  'warm_paper',
  'cyber_neon',
  'ink_wash',
  'starry_academy',
  'gothic_crimson',
] as const;

export type WorldPackThemeKey = (typeof ALLOWED_THEME_KEYS)[number];

export const ALLOWED_ROOM_ROLES = [
  'general',
  'living',
  'kitchen',
  'bath',
  'user_bedroom',
  'char_bedroom',
  'public',
  'private_excluded',
] as const;

export type WorldPackRoomRole = (typeof ALLOWED_ROOM_ROLES)[number];

export const ALLOWED_PLACE_CATEGORIES = [
  'residential',
  'commercial',
  'outdoor',
  'public',
  'academy',
  'fantasy',
  'scifi',
  'landmark',
  'secret',
  'custom',
] as const;

export type WorldPackPlaceCategory = (typeof ALLOWED_PLACE_CATEGORIES)[number];

export const ROOM_ROLE_OPTIONS: ReadonlyArray<{
  value: WorldPackRoomRole;
  label: string;
  hint: string;
}> = [
  { value: 'living', label: '客厅 / 公共起居', hint: '多人自然聚集核心区，推荐作默认出生点' },
  { value: 'user_bedroom', label: '主角专属卧室', hint: '自动排班不擅闯，仅主动邀请进入' },
  { value: 'char_bedroom', label: '角色专属卧室', hint: '切换世界自动分配给角色作睡眠卧室' },
  { value: 'kitchen', label: '厨房 / 茶水间', hint: '备餐、泡茶与日常烟火气空间' },
  { value: 'bath', label: '浴室 / 洗漱区', hint: '洗漱类生活空间，保持私密礼仪' },
  { value: 'public', label: '公共外出场所', hint: '白天外出排班与自然偶遇池' },
  { value: 'private_excluded', label: '隐秘 / 禁排空间', hint: '地下室、密室等，自动排除日常随机排班' },
  { value: 'general', label: '通用空间', hint: '正常参与日常活动与自由漫游' },
];

export const PLACE_CATEGORY_OPTIONS: ReadonlyArray<{
  value: WorldPackPlaceCategory;
  label: string;
}> = [
  { value: 'residential', label: '居所 / 住宅' },
  { value: 'public', label: '公共场所' },
  { value: 'commercial', label: '商业 / 店铺' },
  { value: 'outdoor', label: '户外 / 庭院' },
  { value: 'academy', label: '学院 / 研究' },
  { value: 'fantasy', label: '奇幻 / 圣地' },
  { value: 'scifi', label: '科幻 / 枢纽' },
  { value: 'landmark', label: '地标建筑' },
  { value: 'secret', label: '隐秘空间' },
  { value: 'custom', label: '自定义' },
];

export const THEME_DEFAULT_VISUAL_STYLES: Record<WorldPackThemeKey, string> = {
  warm_paper:
    'watercolor (medium), storybook illustration, colored pencil, soft sunlit lighting, pastel warm cream and sage palette, hand-painted anime background art',
  cyber_neon:
    'cyberpunk anime background art, rain-slick reflections, glowing neon lights without text, cyan and magenta atmospheric lighting, detailed futuristic cityscape illustration',
  ink_wash:
    'chinese ink wash painting, traditional guofeng watercolor illustration, misty atmosphere, elegant brushwork, soft rice paper texture, poetic serene lighting',
  starry_academy:
    'fantasy magic academy anime background art, starry indigo night sky aesthetic, warm golden lantern light, stone arches and stained glass, painterly illustration',
  gothic_crimson:
    'gothic dark fantasy anime background art, baroque stone architecture, warm candlelight and moonlight, deep crimson and obsidian palette, painterly dramatic lighting',
};

export interface WorldConceptPreset {
  id: string;
  label: string;
  concept: string;
  theme_key: WorldPackThemeKey;
  visual_style_hint: string;
  place_count: number;
}

export const WORLD_CONCEPT_PRESETS: ReadonlyArray<WorldConceptPreset> = [
  {
    id: 'cyber_rain_city',
    label: '霓虹雨夜的赛博义体都会',
    concept:
      '一座常年细雨绵绵的近未来赛博港城，高架空中走廊连接着顶层安全屋公寓、义体维修诊所、24小时拉面霓虹档口与地下数据黑市，霓虹倒映在湿润雨街上，整体基调带点温柔松弛的雨夜陪伴感。',
    theme_key: 'cyber_neon',
    visual_style_hint: 'rainy night neon reflections, cozy futuristic loft, cyan and warm amber glow',
    place_count: 4,
  },
  {
    id: 'cloud_cultivation_academy',
    label: '云海之上的现代修仙学院',
    concept:
      '浮在青山云海之上的现代修仙研修院，青瓦飞檐与玻璃花房共存：大家同住松风竹舍小院，白天去御剑演武台、藏经茶楼与灵草温室散步修习，傍晚煮茶赏云海，氛围清雅治愈、无沉重宗门内斗。',
    theme_key: 'ink_wash',
    visual_style_hint: 'misty mountain clouds, modern guofeng pavilion, soft ink wash and warm sunlight',
    place_count: 4,
  },
  {
    id: 'gothic_steam_manor',
    label: '雾气缭绕的哥特蒸汽洋馆',
    concept:
      '坐落在秋雾山谷中的维多利亚风格蒸汽齿轮古堡洋馆，暖黄壁炉与黄铜天文钟运转不息：主洋馆有壁炉客厅与独立卧室，周边有玻璃植物温室、古老钟楼图书馆与隐秘地下炼金酒窖。',
    theme_key: 'gothic_crimson',
    visual_style_hint: 'victorian steampunk manor, warm candlelit library, crimson velvet and antique brass',
    place_count: 4,
  },
];

export interface WorldPackFloorDraft {
  id: string;
  name: string;
  sort_order?: number;
  floorplan_asset?: string | null;
  floorplan_prompt?: string;
}

export interface WorldPackRoomDraft {
  id: string;
  floor_id?: string;
  name: string;
  description?: string;
  room_role?: WorldPackRoomRole | string;
  auto_schedule_excluded?: boolean;
  room_x?: number;
  room_y?: number;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
  bg_asset?: string | null;
  bg_prompt?: string;
}

export interface WorldPackPlaceDraft {
  id: string;
  name: string;
  description?: string;
  category?: string;
  map_x?: number;
  map_y?: number;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
  cover_asset?: string | null;
  cover_prompt?: string;
  floors?: WorldPackFloorDraft[];
  rooms: WorldPackRoomDraft[];
}

export interface WorldPackWorldbookEntryDraft {
  id?: string;
  name: string;
  content: string;
  enabled?: boolean;
  trigger_mode?: 'constant' | 'keyword' | 'regex' | string;
  keywords?: string[];
  secondary_keys?: string[];
  secondary_logic?: string;
  scan_depth?: number;
  insertion_slot?: string | null;
  priority?: number;
  scope_place_id?: string | null;
  scope_room_id?: string | null;
}

export interface WorldPackDocument {
  format: typeof WORLD_PACK_FORMAT;
  schema_version: typeof WORLD_PACK_SCHEMA_VERSION;
  world: {
    id: string;
    name: string;
    badge_char?: string;
    subtitle?: string;
    genre_style?: string;
    theme_key?: WorldPackThemeKey | string;
    world_prompt?: string;
    visual_style_prompt?: string;
    map_negative_prompt?: string;
    home_place_id?: string | null;
    default_spawn_room_id?: string | null;
    user_bedroom_room_id?: string | null;
    time_of_day_override?: string | null;
    rules?: Record<string, unknown>;
  };
  overview?: {
    day_asset?: string | null;
    night_asset?: string | null;
    day_prompt?: string;
    night_prompt?: string;
  };
  places: WorldPackPlaceDraft[];
  worldbook_entries?: WorldPackWorldbookEntryDraft[];
}

export interface WorldPackValidationIssue {
  path: string;
  message: string;
}

export interface WorldPackSummary {
  worldId: string;
  worldName: string;
  themeKey: string;
  places: number;
  enabledPlaces: number;
  floors: number;
  rooms: number;
  enabledRooms: number;
  assets: number;
  worldbookEntries: number;
  promptCount: number;
}

export interface ClientWorldPackValidationResult {
  valid: boolean;
  errors: WorldPackValidationIssue[];
  warnings: WorldPackValidationIssue[];
  parsed: WorldPackDocument | null;
  summary: WorldPackSummary | null;
}

export interface StarterWorldPackOptions {
  id?: string;
  name?: string;
  badgeChar?: string;
  subtitle?: string;
  themeKey?: WorldPackThemeKey | string;
  worldPrompt?: string;
  visualStylePrompt?: string;
  mapNegativePrompt?: string;
  homePlaceName?: string;
  publicPlaceName?: string;
}

const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const SAFE_FLOOR_ID_RE = /^[a-z0-9_-]{1,24}$/;
const SAFE_CATEGORY_RE = /^[a-z0-9_-]{1,32}$/;
const THEME_KEY_SET = new Set<string>(ALLOWED_THEME_KEYS);
const ROOM_ROLE_SET = new Set<string>(ALLOWED_ROOM_ROLES);
const CATEGORY_SET = new Set<string>(ALLOWED_PLACE_CATEGORIES);

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function isNonEmptyAssetRef(value: unknown): boolean {
  return typeof value === 'string' && value.trim().length > 0;
}

/**
 * Clamp a numeric map coordinate (0..100 by default) and round to 1 decimal place.
 */
export function clampMapCoord(
  v: unknown,
  min = 0,
  max = 100,
  fallback = 50,
): number {
  const lo = Number.isFinite(min) ? min : 0;
  const hi = Number.isFinite(max) ? max : 100;
  const lowBound = Math.min(lo, hi);
  const highBound = Math.max(lo, hi);
  const parsed =
    typeof v === 'number'
      ? v
      : typeof v === 'string' && v.trim() !== ''
        ? Number(v)
        : Number.NaN;
  const safeVal = Number.isFinite(parsed) ? parsed : fallback;
  const clamped = Math.min(highBound, Math.max(lowBound, safeVal));
  return Math.round(clamped * 10) / 10;
}

/**
 * Convert arbitrary input text into a safe ASCII world/place/room slug.
 * Never returns the reserved built-in ID `tide_town`.
 */
export function sanitizeWorldSlug(
  raw: string,
  fallback = 'custom_world',
  maxLen = 48,
): string {
  const limit = Math.max(4, Math.min(64, Math.floor(maxLen)));
  const cleaned = String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[\s.]+/g, '_')
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/_+/g, '_')
    .replace(/^[_-]+|[_-]+$/g, '')
    .slice(0, limit)
    .replace(/^[_-]+|[_-]+$/g, '');

  const normalizedFallback =
    String(fallback || 'custom_world')
      .trim()
      .toLowerCase()
      .replace(/[\s.]+/g, '_')
      .replace(/[^a-z0-9_-]+/g, '_')
      .replace(/_+/g, '_')
      .replace(/^[_-]+|[_-]+$/g, '') || 'custom_world';

  const candidate = cleaned && /^[a-z0-9]/.test(cleaned) ? cleaned : normalizedFallback;
  if (candidate === 'tide_town') {
    return `${normalizedFallback}_custom`
      .replace(/_+/g, '_')
      .slice(0, limit)
      .replace(/^[_-]+|[_-]+$/g, '');
  }
  return candidate.slice(0, limit).replace(/^[_-]+|[_-]+$/g, '');
}

/**
 * Summarize key counts and metadata from a world-pack JSON object.
 */
export function summarizeWorldPack(pack: unknown): WorldPackSummary {
  const root = isRecord(pack) ? pack : {};
  const world = isRecord(root.world) ? root.world : {};
  const overview = isRecord(root.overview) ? root.overview : {};
  const rawPlaces = Array.isArray(root.places) ? root.places : [];
  const rawTopRooms = Array.isArray(root.rooms) ? root.rooms : [];
  const rawWorldbook = Array.isArray(root.worldbook_entries) ? root.worldbook_entries : [];

  let places = 0;
  let enabledPlaces = 0;
  let floors = 0;
  let rooms = 0;
  let enabledRooms = 0;
  let assets = 0;
  let promptCount = 0;

  if (isNonEmptyAssetRef(overview.day_asset)) assets += 1;
  if (isNonEmptyAssetRef(overview.night_asset)) assets += 1;
  if (typeof overview.day_prompt === 'string' && overview.day_prompt.trim()) promptCount += 1;
  if (typeof overview.night_prompt === 'string' && overview.night_prompt.trim()) promptCount += 1;

  const placeEnabledMap = new Map<string, boolean>();

  for (const item of rawPlaces) {
    if (!isRecord(item)) continue;
    places += 1;
    const placeEnabled = item.enabled !== false;
    if (placeEnabled) enabledPlaces += 1;
    if (typeof item.id === 'string' && item.id.trim()) {
      placeEnabledMap.set(item.id.trim(), placeEnabled);
    }

    if (isNonEmptyAssetRef(item.cover_asset)) assets += 1;
    if (typeof item.cover_prompt === 'string' && item.cover_prompt.trim()) promptCount += 1;

    const placeFloors = Array.isArray(item.floors) ? item.floors : [];
    if (placeFloors.length > 0) {
      for (const fl of placeFloors) {
        if (!isRecord(fl)) continue;
        floors += 1;
        if (isNonEmptyAssetRef(fl.floorplan_asset)) assets += 1;
        if (typeof fl.floorplan_prompt === 'string' && fl.floorplan_prompt.trim()) promptCount += 1;
      }
    } else {
      floors += 1;
    }

    const nestedRooms = Array.isArray(item.rooms) ? item.rooms : [];
    for (const rm of nestedRooms) {
      if (!isRecord(rm)) continue;
      rooms += 1;
      if (placeEnabled && rm.enabled !== false) enabledRooms += 1;
      if (isNonEmptyAssetRef(rm.bg_asset)) assets += 1;
      if (typeof rm.bg_prompt === 'string' && rm.bg_prompt.trim()) promptCount += 1;
    }
  }

  for (const rm of rawTopRooms) {
    if (!isRecord(rm)) continue;
    rooms += 1;
    const pid = typeof rm.place_id === 'string' ? rm.place_id.trim() : '';
    const parentEnabled = pid ? (placeEnabledMap.get(pid) ?? false) : false;
    if (parentEnabled && rm.enabled !== false) enabledRooms += 1;
    if (isNonEmptyAssetRef(rm.bg_asset)) assets += 1;
    if (typeof rm.bg_prompt === 'string' && rm.bg_prompt.trim()) promptCount += 1;
  }

  return {
    worldId: typeof world.id === 'string' ? world.id.trim() : '',
    worldName: typeof world.name === 'string' ? world.name.trim() : '',
    themeKey: typeof world.theme_key === 'string' && world.theme_key.trim() ? world.theme_key.trim() : 'warm_paper',
    places,
    enabledPlaces,
    floors,
    rooms,
    enabledRooms,
    assets,
    worldbookEntries: rawWorldbook.filter((entry) => isRecord(entry)).length,
    promptCount,
  };
}

/**
 * Fast client-side pre-validation matching backend `tide-town-world-pack` v1 rules.
 * Accepts either a raw JSON string or an already-parsed object.
 */
export function validateWorldPackClient(raw: unknown): ClientWorldPackValidationResult {
  const errors: WorldPackValidationIssue[] = [];
  const warnings: WorldPackValidationIssue[] = [];

  let payload: unknown = raw;
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) {
      return {
        valid: false,
        errors: [{ path: '$', message: '地图包 JSON 文本不能为空' }],
        warnings: [],
        parsed: null,
        summary: null,
      };
    }
    try {
      payload = JSON.parse(trimmed);
    } catch (err) {
      const detail = err instanceof Error ? err.message : '语法错误';
      return {
        valid: false,
        errors: [{ path: '$', message: `JSON 解析失败：${detail}` }],
        warnings: [],
        parsed: null,
        summary: null,
      };
    }
  }

  if (!isRecord(payload)) {
    return {
      valid: false,
      errors: [{ path: '$', message: '地图包顶层必须为 JSON 对象' }],
      warnings: [],
      parsed: null,
      summary: null,
    };
  }

  const summary = summarizeWorldPack(payload);

  if (payload.format !== WORLD_PACK_FORMAT) {
    errors.push({
      path: 'format',
      message: `format 必须为 "${WORLD_PACK_FORMAT}"（当前为 ${JSON.stringify(payload.format)}）`,
    });
  }

  if (typeof payload.schema_version !== 'number' || payload.schema_version !== WORLD_PACK_SCHEMA_VERSION) {
    errors.push({
      path: 'schema_version',
      message: `schema_version 必须为整数 ${WORLD_PACK_SCHEMA_VERSION}`,
    });
  }

  const worldObj = isRecord(payload.world) ? payload.world : null;
  if (!worldObj) {
    errors.push({ path: 'world', message: '缺少必填的 world 对象' });
  } else {
    const wid = typeof worldObj.id === 'string' ? worldObj.id.trim() : '';
    if (!wid || !SAFE_ID_RE.test(wid)) {
      errors.push({
        path: 'world.id',
        message: 'world.id 必须为 1~64 位英文/数字/下划线/短横线 slug',
      });
    } else if (wid.includes('__')) {
      errors.push({
        path: 'world.id',
        message: 'world.id 不能包含连续双下划线 "__"（系统保留作世界资产隔离分隔符）',
      });
    } else if (wid === 'tide_town') {
      errors.push({
        path: 'world.id',
        message: '禁止使用内置世界保留 ID：tide_town',
      });
    }

    const wname = typeof worldObj.name === 'string' ? worldObj.name.trim() : '';
    if (!wname || wname.length > 64) {
      errors.push({
        path: 'world.name',
        message: 'world.name 必须为 1~64 字的非空字符串',
      });
    }

    if (worldObj.badge_char !== undefined && worldObj.badge_char !== null) {
      if (typeof worldObj.badge_char !== 'string' || worldObj.badge_char.trim().length > 2) {
        errors.push({
          path: 'world.badge_char',
          message: 'world.badge_char 必须为 1~2 个字符',
        });
      }
    }

    if (worldObj.theme_key !== undefined && worldObj.theme_key !== null && worldObj.theme_key !== '') {
      if (typeof worldObj.theme_key !== 'string' || !THEME_KEY_SET.has(worldObj.theme_key.trim())) {
        errors.push({
          path: 'world.theme_key',
          message: `world.theme_key 不合法（允许：${ALLOWED_THEME_KEYS.join(', ')}）`,
        });
      }
    }

    if (worldObj.world_prompt !== undefined && worldObj.world_prompt !== null) {
      if (typeof worldObj.world_prompt !== 'string' || worldObj.world_prompt.length > MAX_WORLD_PROMPT_CHARS) {
        errors.push({
          path: 'world.world_prompt',
          message: `world.world_prompt 不能超过 ${MAX_WORLD_PROMPT_CHARS} 字`,
        });
      } else if (worldObj.world_prompt.length > RECOMMENDED_WORLD_PROMPT_CHARS) {
        warnings.push({
          path: 'world.world_prompt',
          message: `world_prompt 当前 ${worldObj.world_prompt.length} 字，超过建议上限 ${RECOMMENDED_WORLD_PROMPT_CHARS} 字，对话注入时末尾可能被截断`,
        });
      }
    }
  }

  const checkCoord = (val: unknown, path: string) => {
    if (val === undefined || val === null) return;
    if (typeof val !== 'number' || !Number.isFinite(val) || val < 0 || val > 100) {
      errors.push({
        path,
        message: '坐标必须为 0~100 范围内的有限数字',
      });
    }
  };

  const rawPlaces = payload.places;
  const placeIds = new Set<string>();
  const roomIds = new Set<string>();
  const enabledRoomIds = new Set<string>();
  const placeFloorIds = new Map<string, Set<string>>();

  if (!Array.isArray(rawPlaces) || rawPlaces.length === 0) {
    errors.push({ path: 'places', message: 'places 必须为包含至少 1 个场所的非空数组' });
  } else {
    if (rawPlaces.length > MAX_PACK_PLACES) {
      errors.push({ path: 'places', message: `场所总数不能超过 ${MAX_PACK_PLACES} 个` });
    }

    const topRoomsByPlace = new Map<string, Array<{ idx: number; item: Record<string, unknown> }>>();
    if (payload.rooms !== undefined && payload.rooms !== null) {
      if (!Array.isArray(payload.rooms)) {
        errors.push({ path: 'rooms', message: '顶层 rooms 若提供必须为数组' });
      } else {
        payload.rooms.forEach((rm, ridx) => {
          if (!isRecord(rm)) {
            errors.push({ path: `rooms[${ridx}]`, message: '房间项必须为对象' });
            return;
          }
          const pid = typeof rm.place_id === 'string' ? rm.place_id.trim() : '';
          if (!pid) {
            errors.push({ path: `rooms[${ridx}].place_id`, message: '顶层房间必须指定 place_id' });
            return;
          }
          const list = topRoomsByPlace.get(pid) ?? [];
          list.push({ idx: ridx, item: rm });
          topRoomsByPlace.set(pid, list);
        });
      }
    }

    let totalRooms = 0;

    rawPlaces.forEach((pItem, pidx) => {
      const pPath = `places[${pidx}]`;
      if (!isRecord(pItem)) {
        errors.push({ path: pPath, message: '场所项必须为对象' });
        return;
      }

      const pid = typeof pItem.id === 'string' ? pItem.id.trim() : '';
      if (!pid || !SAFE_ID_RE.test(pid)) {
        errors.push({ path: `${pPath}.id`, message: '场所 id 必须为 1~64 位安全 slug' });
        return;
      }
      if (placeIds.has(pid)) {
        errors.push({ path: `${pPath}.id`, message: `场所 id 重复：${pid}` });
        return;
      }
      placeIds.add(pid);

      const pname = typeof pItem.name === 'string' ? pItem.name.trim() : '';
      if (!pname || pname.length > 64) {
        errors.push({ path: `${pPath}.name`, message: '场所名称必须为 1~64 字非空字符串' });
      }

      if (pItem.category !== undefined && pItem.category !== null) {
        const cat = typeof pItem.category === 'string' ? pItem.category.trim() : '';
        if (!cat || (!CATEGORY_SET.has(cat) && !SAFE_CATEGORY_RE.test(cat))) {
          errors.push({ path: `${pPath}.category`, message: `不支持的场所分类：${String(pItem.category)}` });
        }
      }

      checkCoord(pItem.map_x, `${pPath}.map_x`);
      checkCoord(pItem.map_y, `${pPath}.map_y`);

      const floorSet = new Set<string>();
      if (pItem.floors !== undefined && pItem.floors !== null) {
        if (!Array.isArray(pItem.floors)) {
          errors.push({ path: `${pPath}.floors`, message: 'floors 必须为数组' });
        } else {
          if (pItem.floors.length > MAX_PACK_FLOORS_PER_PLACE) {
            errors.push({
              path: `${pPath}.floors`,
              message: `单个场所最多支持 ${MAX_PACK_FLOORS_PER_PLACE} 个楼层`,
            });
          }
          pItem.floors.forEach((fl, fidx) => {
            const fPath = `${pPath}.floors[${fidx}]`;
            if (!isRecord(fl)) {
              errors.push({ path: fPath, message: '楼层项必须为对象' });
              return;
            }
            const fid = typeof fl.id === 'string' ? fl.id.trim().toLowerCase() : '';
            if (!fid || !SAFE_FLOOR_ID_RE.test(fid)) {
              errors.push({ path: `${fPath}.id`, message: '楼层 id 仅支持小写字母/数字/_/-（1~24 位）' });
              return;
            }
            if (floorSet.has(fid)) {
              errors.push({ path: `${fPath}.id`, message: `同场所楼层 id 重复：${fid}` });
              return;
            }
            floorSet.add(fid);
            const fname = typeof fl.name === 'string' ? fl.name.trim() : '';
            if (!fname || fname.length > 64) {
              errors.push({ path: `${fPath}.name`, message: '楼层名称必须为 1~64 字非空字符串' });
            }
          });
        }
      }
      if (floorSet.size === 0) {
        floorSet.add('1f');
      }
      placeFloorIds.set(pid, floorSet);

      const combinedRooms: Array<{ path: string; item: Record<string, unknown> }> = [];
      if (pItem.rooms !== undefined && pItem.rooms !== null) {
        if (!Array.isArray(pItem.rooms)) {
          errors.push({ path: `${pPath}.rooms`, message: 'rooms 必须为数组' });
        } else {
          pItem.rooms.forEach((rm, ridx) => {
            if (!isRecord(rm)) {
              errors.push({ path: `${pPath}.rooms[${ridx}]`, message: '房间项必须为对象' });
              return;
            }
            combinedRooms.push({ path: `${pPath}.rooms[${ridx}]`, item: rm });
          });
        }
      }
      const extraTopRooms = topRoomsByPlace.get(pid);
      if (extraTopRooms) {
        for (const entry of extraTopRooms) {
          combinedRooms.push({ path: `rooms[${entry.idx}]`, item: entry.item });
        }
        topRoomsByPlace.delete(pid);
      }

      const placeEnabled = pItem.enabled !== false;

      for (const { path: rPath, item: rm } of combinedRooms) {
        totalRooms += 1;
        const rid = typeof rm.id === 'string' ? rm.id.trim() : '';
        if (!rid || !SAFE_ID_RE.test(rid)) {
          errors.push({ path: `${rPath}.id`, message: '房间 id 必须为 1~64 位安全 slug' });
          continue;
        }
        if (roomIds.has(rid)) {
          errors.push({ path: `${rPath}.id`, message: `包内房间 id 重复：${rid}` });
          continue;
        }
        roomIds.add(rid);

        const rname = typeof rm.name === 'string' ? rm.name.trim() : '';
        if (!rname || rname.length > 64) {
          errors.push({ path: `${rPath}.name`, message: '房间名称必须为 1~64 字非空字符串' });
        }

        if (rm.floor_id !== undefined && rm.floor_id !== null && rm.floor_id !== '') {
          const rfid = typeof rm.floor_id === 'string' ? rm.floor_id.trim().toLowerCase() : '';
          if (!rfid || !floorSet.has(rfid)) {
            errors.push({
              path: `${rPath}.floor_id`,
              message: `楼层 "${String(rm.floor_id)}" 未在场所 ${pid} 的 floors 中定义`,
            });
          }
        }

        if (rm.room_role !== undefined && rm.room_role !== null && rm.room_role !== '') {
          const role = typeof rm.room_role === 'string' ? rm.room_role.trim() : '';
          if (!ROOM_ROLE_SET.has(role)) {
            errors.push({
              path: `${rPath}.room_role`,
              message: `不支持的 room_role：${String(rm.room_role)}（允许：${ALLOWED_ROOM_ROLES.join(', ')}）`,
            });
          }
        }

        checkCoord(rm.room_x, `${rPath}.room_x`);
        checkCoord(rm.room_y, `${rPath}.room_y`);

        if (placeEnabled && rm.enabled !== false) {
          enabledRoomIds.add(rid);
        }
      }
    });

    for (const [orphanPid, list] of topRoomsByPlace.entries()) {
      for (const entry of list) {
        errors.push({
          path: `rooms[${entry.idx}].place_id`,
          message: `顶层房间引用的场所不存在：${orphanPid}`,
        });
      }
    }

    if (totalRooms > MAX_PACK_ROOMS) {
      errors.push({ path: 'places', message: `房间总数不能超过 ${MAX_PACK_ROOMS} 个` });
    }
    if (enabledRoomIds.size === 0) {
      errors.push({ path: 'places', message: '地图包至少需要包含 1 个启用状态的场所与房间' });
    }
  }

  if (worldObj && placeIds.size > 0) {
    const homePid = typeof worldObj.home_place_id === 'string' ? worldObj.home_place_id.trim() : '';
    if (homePid && !placeIds.has(homePid)) {
      errors.push({
        path: 'world.home_place_id',
        message: `home_place_id "${homePid}" 不在包内 places 中`,
      });
    }
    const spawnRid =
      typeof worldObj.default_spawn_room_id === 'string' ? worldObj.default_spawn_room_id.trim() : '';
    if (spawnRid && !enabledRoomIds.has(spawnRid)) {
      errors.push({
        path: 'world.default_spawn_room_id',
        message: `default_spawn_room_id "${spawnRid}" 必须指向包内已启用的房间`,
      });
    }
    const userBedRid =
      typeof worldObj.user_bedroom_room_id === 'string' ? worldObj.user_bedroom_room_id.trim() : '';
    if (userBedRid && !roomIds.has(userBedRid)) {
      errors.push({
        path: 'world.user_bedroom_room_id',
        message: `user_bedroom_room_id "${userBedRid}" 不在包内房间列表中`,
      });
    }
  }

  if (payload.worldbook_entries !== undefined && payload.worldbook_entries !== null) {
    if (!Array.isArray(payload.worldbook_entries)) {
      errors.push({ path: 'worldbook_entries', message: 'worldbook_entries 必须为数组' });
    } else {
      if (payload.worldbook_entries.length > MAX_PACK_WORLDBOOK_ENTRIES) {
        errors.push({
          path: 'worldbook_entries',
          message: `世界书词条不能超过 ${MAX_PACK_WORLDBOOK_ENTRIES} 条`,
        });
      }
      payload.worldbook_entries.forEach((wb, idx) => {
        const wPath = `worldbook_entries[${idx}]`;
        if (!isRecord(wb)) {
          errors.push({ path: wPath, message: '世界书词条必须为对象' });
          return;
        }
        if (typeof wb.name !== 'string' || !wb.name.trim()) {
          errors.push({ path: `${wPath}.name`, message: '词条标题不能为空' });
        }
        if (typeof wb.content !== 'string' || !wb.content.trim()) {
          errors.push({ path: `${wPath}.content`, message: '词条正文不能为空' });
        }
        if (typeof wb.scope_place_id === 'string' && wb.scope_place_id.trim() && !placeIds.has(wb.scope_place_id.trim())) {
          warnings.push({
            path: `${wPath}.scope_place_id`,
            message: `词条绑定场所 "${wb.scope_place_id}" 不在包内 places 中`,
          });
        }
        if (typeof wb.scope_room_id === 'string' && wb.scope_room_id.trim() && !roomIds.has(wb.scope_room_id.trim())) {
          warnings.push({
            path: `${wPath}.scope_room_id`,
            message: `词条绑定房间 "${wb.scope_room_id}" 不在包内房间中`,
          });
        }
      });
    }
  }

  const valid = errors.length === 0;
  return {
    valid,
    errors,
    warnings,
    parsed: valid ? (payload as unknown as WorldPackDocument) : null,
    summary,
  };
}

/**
 * Construct a clean, immediately-valid starter `tide-town-world-pack` draft
 * with 1 primary residence (living + user_bedroom + 2 char_bedrooms) and 1 public hangout place.
 */
export function createStarterWorldPack(opts: StarterWorldPackOptions = {}): WorldPackDocument {
  const worldName = (opts.name ?? '').trim() || '我的新世界';
  const rawTheme = (opts.themeKey ?? 'warm_paper').trim();
  const themeKey: WorldPackThemeKey = THEME_KEY_SET.has(rawTheme)
    ? (rawTheme as WorldPackThemeKey)
    : 'warm_paper';
  const badgeChar = (opts.badgeChar ?? '').trim().slice(0, 2) || worldName.slice(0, 1) || '世';
  const subtitle = (opts.subtitle ?? '').trim() || '等待探索的全新世界';
  const worldId = sanitizeWorldSlug(
    opts.id?.trim() || `world_${Date.now().toString(36).slice(-5)}`,
    'custom_world',
    44,
  );
  const visualStyle =
    (opts.visualStylePrompt ?? '').trim() || THEME_DEFAULT_VISUAL_STYLES[themeKey];
  const worldPrompt =
    (opts.worldPrompt ?? '').trim() ||
    `这里是「${worldName}」，一座氛围舒缓、适合长期共同生活的世界。主角与同伴同住在主居所里，各自拥有独立私密的卧室，白昼里可自由前往公共场所散步、闲谈与偶遇，夜晚回到公共客厅相聚后各自休息。`;
  const mapNegative = (opts.mapNegativePrompt ?? '').trim();

  const homePlaceName = (opts.homePlaceName ?? '').trim() || '主居所';
  const publicPlaceName = (opts.publicPlaceName ?? '').trim() || '中心广场';

  return {
    format: WORLD_PACK_FORMAT,
    schema_version: WORLD_PACK_SCHEMA_VERSION,
    world: {
      id: worldId,
      name: worldName,
      badge_char: badgeChar,
      subtitle,
      genre_style: themeKey,
      theme_key: themeKey,
      world_prompt: worldPrompt,
      visual_style_prompt: visualStyle,
      map_negative_prompt: mapNegative,
      home_place_id: 'home_residence',
      default_spawn_room_id: 'home_living',
      user_bedroom_room_id: 'home_user_bedroom',
    },
    overview: {
      day_asset: null,
      night_asset: null,
      day_prompt: `no humans, masterpiece, best quality, ${visualStyle}, gentle bird's-eye view top-down diorama map connecting a cozy main residence on the left and a scenic central plaza on the right with open pathways and breathing room, no text, no labels, no watermark, no ui`,
      night_prompt: `no humans, masterpiece, best quality, ${visualStyle}, serene night bird's-eye view top-down diorama map with warm glowing windows in the left residence and softly lit lanterns across the right plaza, no text, no labels, no watermark, no ui`,
    },
    places: [
      {
        id: 'home_residence',
        name: homePlaceName,
        description: '主角与同伴共同居住的温馨主居所，一楼是公共起居客厅，二楼分布着各自的独立卧室。',
        category: 'residential',
        map_x: 28,
        map_y: 44,
        icon: 'Home',
        sort_order: 1,
        enabled: true,
        cover_asset: null,
        cover_prompt: `no humans, masterpiece, best quality, ${visualStyle}, inviting exterior illustration of a cozy two-story residential house with warm windows and garden entrance, wide landscape view, no text, no labels, no watermark, no ui`,
        floors: [
          {
            id: '1f',
            name: '一楼 · 起居层',
            sort_order: 1,
            floorplan_asset: null,
            floorplan_prompt: `no humans, masterpiece, best quality, ${visualStyle}, 2D top-down architectural cutaway floorplan of a cozy residence first floor with spacious living lounge, sofas, tea table, and clear doorways, no text, no labels, no watermark, no ui`,
          },
          {
            id: '2f',
            name: '二楼 · 卧室层',
            sort_order: 2,
            floorplan_asset: null,
            floorplan_prompt: `no humans, masterpiece, best quality, ${visualStyle}, 2D top-down architectural cutaway floorplan of a cozy residence second floor hallway connecting three distinct private bedrooms with beds, desks, and windows, no text, no labels, no watermark, no ui`,
          },
        ],
        rooms: [
          {
            id: 'home_living',
            floor_id: '1f',
            name: '公共客厅',
            description: '宽敞温暖的一楼公共起居客厅，柔软沙发与茶几摆在窗边，适合随时聊天相聚。',
            room_role: 'living',
            auto_schedule_excluded: false,
            room_x: 50,
            room_y: 52,
            icon: 'Sofa',
            sort_order: 1,
            enabled: true,
            bg_asset: null,
            bg_prompt: `no humans, masterpiece, best quality, ${visualStyle}, cozy spacious living room interior with comfortable sofas, wooden coffee table, soft window light and warm decor, wide landscape view, no text, no labels, no watermark, no ui`,
          },
          {
            id: 'home_user_bedroom',
            floor_id: '2f',
            name: '我的卧室',
            description: '属于你自己的二楼独立私密卧室，书桌靠窗，安静而舒适。',
            room_role: 'user_bedroom',
            auto_schedule_excluded: false,
            room_x: 24,
            room_y: 50,
            icon: 'BedDouble',
            sort_order: 2,
            enabled: true,
            bg_asset: null,
            bg_prompt: `no humans, masterpiece, best quality, ${visualStyle}, quiet personal bedroom interior with neat bed, wooden study desk by window, warm lamp and bookshelf, wide landscape view, no text, no labels, no watermark, no ui`,
          },
          {
            id: 'home_char_bedroom_1',
            floor_id: '2f',
            name: '东侧卧室',
            description: '朝向晨光的二楼独立客房，整洁明亮，供同伴入住休息。',
            room_role: 'char_bedroom',
            auto_schedule_excluded: false,
            room_x: 52,
            room_y: 36,
            icon: 'BedSingle',
            sort_order: 3,
            enabled: true,
            bg_asset: null,
            bg_prompt: `no humans, masterpiece, best quality, ${visualStyle}, sunlit cozy east-wing bedroom interior with neat single bed, desk, curtains and potted plants, wide landscape view, no text, no labels, no watermark, no ui`,
          },
          {
            id: 'home_char_bedroom_2',
            floor_id: '2f',
            name: '西侧卧室',
            description: '能看见夕阳余晖的二楼独立客房，静谧雅致，供同伴入住休息。',
            room_role: 'char_bedroom',
            auto_schedule_excluded: false,
            room_x: 78,
            room_y: 62,
            icon: 'BedSingle',
            sort_order: 4,
            enabled: true,
            bg_asset: null,
            bg_prompt: `no humans, masterpiece, best quality, ${visualStyle}, calm west-wing bedroom interior with soft evening light, neat bed, reading chair and bookshelves, wide landscape view, no text, no labels, no watermark, no ui`,
          },
        ],
      },
      {
        id: 'central_plaza',
        name: publicPlaceName,
        description: '视野开阔的公共活动广场与休憩茶座，适合散步、放松和自然偶遇。',
        category: 'public',
        map_x: 72,
        map_y: 56,
        icon: 'Landmark',
        sort_order: 2,
        enabled: true,
        cover_asset: null,
        cover_prompt: `no humans, masterpiece, best quality, ${visualStyle}, scenic public plaza with stone walkways, benches, greenery and warm lanterns, wide landscape view, no text, no labels, no watermark, no ui`,
        floors: [
          {
            id: '1f',
            name: '广场全景',
            sort_order: 1,
            floorplan_asset: null,
            floorplan_prompt: `no humans, masterpiece, best quality, ${visualStyle}, 2D top-down architectural courtyard plaza map with central paved square, benches, trees and cozy tea terrace, no text, no labels, no watermark, no ui`,
          },
        ],
        rooms: [
          {
            id: 'plaza_main',
            floor_id: '1f',
            name: '露天漫步区',
            description: '微风拂过的开阔公共区域，长椅旁立着路灯，白昼与夜晚都别有风景。',
            room_role: 'public',
            auto_schedule_excluded: false,
            room_x: 50,
            room_y: 50,
            icon: 'Sparkles',
            sort_order: 1,
            enabled: true,
            bg_asset: null,
            bg_prompt: `no humans, masterpiece, best quality, ${visualStyle}, peaceful open-air public plaza promenade with carved benches, warm street lamps and scenic horizon, wide landscape view, no text, no labels, no watermark, no ui`,
          },
        ],
      },
    ],
    worldbook_entries: [
      {
        name: `${worldName} · 日常氛围`,
        content: `${worldName}的整体生活步调从容温和，大家白天在各自喜欢的场所活动与偶遇，傍晚常回到${homePlaceName}的一楼客厅小聚聊天。`,
        enabled: true,
        trigger_mode: 'constant',
        keywords: [],
        priority: 100,
      },
    ],
  };
}

/**
 * Build a ready-to-paste prompt template for external AI Agents (Claude / ChatGPT / Cursor / Antigravity).
 * Never embeds personal/private server addresses: falls back to `http://127.0.0.1:8410`.
 */
export function buildExternalAgentPromptTemplate(apiBaseUrl?: string): string {
  const cleanedBase = (apiBaseUrl ?? '').trim().replace(/\/+$/, '') || 'http://127.0.0.1:8410';
  return [
    '请你作为「潮汐小镇 · Tide Town」的世界观与地图包架构师，帮我设计并生成一套 100% 符合 `tide-town-world-pack`（`schema_version: 1`）规范的世界地图包，让我生成完就能直接导入游玩。',
    '',
    '### 第一步：先问我需求，不要直接盲猜',
    '在动手生成 JSON / ZIP 之前，请先用简洁清单向我确认以下 5 个问题（允许我一句话概括或直接让你自由发挥）：',
    '1. **世界观题材与氛围**：例如海滨小镇、星轨学园、赛博夜城、古风客栈、哥特庄园、现代合租公寓等，偏日常治愈还是悬疑奇幻？',
    '2. **主角与同伴的居住关系**：大家是否同住一处主居所（别墅 / 宿舍楼 / 客栈），需要预留几间角色独立卧室？',
    '3. **标志性外出场所**：除了住处外，希望包含哪 2~5 个有代表性的日常场所（是否需要 1 处秘密空间，如地下室/密室）？',
    '4. **视觉皮肤偏好**（5 选 1）：`warm_paper`（暖纸绘本）/ `cyber_neon`（赛博霓虹）/ `ink_wash`（水墨国风）/ `starry_academy`（星轨学院）/ `gothic_crimson`（哥特绯红）。',
    '5. **交付方式**：只需要纯 `.json` 地图包（零图会自动降级为动态通用简图 SVG 立即可玩，且带完整英文生图提示词），还是同时产出底图打包成 `.zip`（根目录 `manifest.json` + `assets/*`）？',
    '',
    '### 第二步：严格遵守协议规范（零容错）',
    `1. 如果你具备网络/终端权限，可先拉取实时 Schema：\`GET ${cleanedBase}/api/worlds/schema\`（Bearer Token 可用 \`POST ${cleanedBase}/api/auth/login\` 凭密码 \`<YOUR_PASSWORD>\` 获取）。`,
    '2. **顶层必填**：`"format": "tide-town-world-pack"`、`"schema_version": 1`、`world`、`overview`、`places`（≥1 启用场所且总计 ≥1 启用房间）、`worldbook_entries`（2~4 条）。',
    '3. **`world` 必填约束**：`id` 为 `^[A-Za-z0-9_-]{1,64}$`（禁止使用 `tide_town`，且不得包含连续双下划线 `__`）；`badge_char` 为 1 个代表单字；`theme_key` 严格 5 选 1；`world_prompt` 用中文写清世界观与生活日常，**控制在 300~1000 字**（适配默认 1200 字槽位不截断）；正确填写 `home_place_id`、`default_spawn_room_id`（推荐 `living`）、`user_bedroom_room_id`（指向 `user_bedroom`）。',
    '4. **`places[]` / `floors[]` / `rooms[]` 约束**：`floor.id` 遵循 `1f`、`2f`、`b1` 命名；每个 `room.floor_id` 必须存在于所属 `place.floors[].id`；坐标 `map_x`/`map_y` 与 `room_x`/`room_y` 均匀错开在 `16~84` 避免重叠；`room_role` 严格 8 选 1：`general | living | kitchen | bath | user_bedroom | char_bedroom | public | private_excluded`；主居所至少包含 1 间 `living`、1 间 `user_bedroom` 和 ≥2 间 `char_bedroom`；秘密空间设 `room_role: "private_excluded"` 且 `auto_schedule_excluded: true`。',
    '5. **英文生图提示词规则**：所有 `visual_style_prompt`、`map_negative_prompt`、`day_prompt`、`night_prompt`、`cover_prompt`、`floorplan_prompt`、`bg_prompt` 必须纯英文，以 `no humans,` 开头并以 `no text, no labels, no watermark, no ui` 结尾；总览与平面图按 16:9（`1344x768`）构图，房间图按 3:2（`1216x832`）构图。',
    '6. **ZIP 资源规则**（若打包 ZIP）：PNG/JPEG/WEBP/GIF，单图 ≤15MB，总文件 ≤60，解压总大小 ≤64MiB，严禁 `..` 或绝对路径。',
    '',
    '### 第三步：校验与交付',
    `- 若你可直接访问本机服务，请先调用 \`POST ${cleanedBase}/api/worlds/import?dry_run=true\` 预检（如有 \`errors\` 自动修复直至 \`valid: true\`），确认后再调用 \`POST ${cleanedBase}/api/worlds/import?activate=true\` 导入并激活。`,
    '- 若采用手动导入，请给我完整的 `<world_id>.json`（或 `.zip`），我将前往 Web 端 **「设置 → 世界与地图 → 创建 / 导入新世界 → 导入地图包」** 一键预检并导入！',
  ].join('\n');
}

/**
 * Trigger a browser file download for a Blob. Safely no-ops in non-DOM environments.
 */
export function downloadBlobFile(blob: Blob, filename: string): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined') {
    return;
  }
  const safeName = filename.trim() || 'world-pack.json';
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = safeName;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  try {
    anchor.click();
  } finally {
    anchor.remove();
    window.setTimeout(() => {
      URL.revokeObjectURL(objectUrl);
    }, 1000);
  }
}

/**
 * Check whether an ImageGenConfig snapshot represents a ready-to-use image generation engine.
 */
export function isImageGenConfigReady(
  config:
    | {
        enabled?: boolean;
        active_backend?: string;
        configured_backends?: {
          nai_native?: boolean;
          sta1n?: boolean;
          gpt_image?: boolean;
          moss_image?: boolean;
        };
        sta1n?: { base_url?: string; has_token?: boolean };
        nai_native?: { has_api_key?: boolean };
        gpt_image?: { has_api_key?: boolean };
        moss_image?: { has_api_key?: boolean };
      }
    | null
    | undefined,
): boolean {
  if (!config || !config.enabled) return false;
  const configured = config.configured_backends;
  const sta1nReady = configured?.sta1n ?? Boolean(config.sta1n?.has_token && config.sta1n?.base_url?.trim());
  const naiReady = configured?.nai_native ?? Boolean(config.nai_native?.has_api_key);
  const gptReady = configured?.gpt_image ?? Boolean(config.gpt_image?.has_api_key);
  const mossReady = configured?.moss_image ?? Boolean(config.moss_image?.has_api_key);
  if (config.active_backend === 'sta1n') return sta1nReady || naiReady || gptReady || mossReady;
  if (config.active_backend === 'nai_native') return naiReady || sta1nReady || gptReady || mossReady;
  if (config.active_backend === 'gpt_image') return gptReady || naiReady || sta1nReady || mossReady;
  if (config.active_backend === 'moss_image') return mossReady || naiReady || sta1nReady || gptReady;
  return sta1nReady || naiReady || gptReady || mossReady;
}
