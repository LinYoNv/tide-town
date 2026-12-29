import type { RoomRole, TimeOfDay, TimeOfDayChoice, WorldSummary, WorldThemeKey } from './types';

export interface WorldThemeMeta {
  key: WorldThemeKey;
  name: string;
  tagline: string;
  isDark: boolean;
  /** Four preview swatches: [bg, surface, accent, secondary] */
  swatches: readonly [string, string, string, string];
  defaultVisualStyle: string;
}

export const WORLD_THEMES: readonly WorldThemeMeta[] = [
  {
    key: 'warm_paper',
    name: '暖纸绘本',
    tagline: '温润米白与海湾鼠尾草，适合日常治愈与小镇生活',
    isDark: false,
    swatches: ['#F6F4EF', '#FFFFFF', '#5E836D', '#C86D4E'],
    defaultVisualStyle:
      'watercolor (medium), storybook illustration, colored pencil, soft sunlit lighting, pastel warm cream and sage palette, hand-painted anime background art',
  },
  {
    key: 'cyber_neon',
    name: '赛博霓虹',
    tagline: '深蓝雨夜与青品荧光，适合近未来都市与义体世界',
    isDark: true,
    swatches: ['#0B1120', '#131C31', '#22D3EE', '#F472B6'],
    defaultVisualStyle:
      'cyberpunk anime background art, rain-slick reflections, glowing neon lights without text, cyan and magenta atmospheric lighting, detailed futuristic cityscape illustration',
  },
  {
    key: 'ink_wash',
    name: '青山水墨',
    tagline: '素雅宣纸与黛青朱砂，适合仙侠古风与山水雅集',
    isDark: false,
    swatches: ['#F3F5F0', '#FAFBF8', '#2F6F65', '#B84A39'],
    defaultVisualStyle:
      'chinese ink wash painting, traditional guofeng watercolor illustration, misty atmosphere, elegant brushwork, soft rice paper texture, poetic serene lighting',
  },
  {
    key: 'starry_academy',
    name: '星轨学府',
    tagline: '深靛星幕与羊皮暖金，适合魔法学院与奇幻星海',
    isDark: true,
    swatches: ['#12152B', '#1C2140', '#E2B76B', '#9D8BF4'],
    defaultVisualStyle:
      'fantasy magic academy anime background art, starry indigo night sky aesthetic, warm golden lantern light, stone arches and stained glass, painterly illustration',
  },
  {
    key: 'gothic_crimson',
    name: '绯红古堡',
    tagline: '黑曜丝绒与酒红鎏金，适合维多利亚洋馆与暗黑奇幻',
    isDark: true,
    swatches: ['#151014', '#21181F', '#C44558', '#D4AF6A'],
    defaultVisualStyle:
      'gothic dark fantasy anime background art, baroque stone architecture, warm candlelight and moonlight, deep crimson and obsidian palette, painterly dramatic lighting',
  },
] as const;

export const WORLD_THEME_MAP: Readonly<Record<WorldThemeKey, WorldThemeMeta>> = {
  warm_paper: WORLD_THEMES[0],
  cyber_neon: WORLD_THEMES[1],
  ink_wash: WORLD_THEMES[2],
  starry_academy: WORLD_THEMES[3],
  gothic_crimson: WORLD_THEMES[4],
};

export function isValidWorldThemeKey(value: unknown): value is WorldThemeKey {
  return typeof value === 'string' && Object.prototype.hasOwnProperty.call(WORLD_THEME_MAP, value);
}

export function resolveWorldThemeKey(value: unknown): WorldThemeKey {
  return isValidWorldThemeKey(value) ? value : 'warm_paper';
}

export function getWorldThemeMeta(value: unknown): WorldThemeMeta {
  return WORLD_THEME_MAP[resolveWorldThemeKey(value)];
}

export type ThemeSurfaceMode = 'dark' | 'light';

export const TOD_STORAGE_KEY = 'rp_town_tod_choice';
export const NIGHT_UI_FOLLOW_STORAGE_KEY = 'rp_town_night_ui_follow';
export const WORLD_THEME_STORAGE_KEY = 'rp_town_last_world_theme';
export const LAST_WORLD_ID_STORAGE_KEY = 'rp_town_last_world_id';
export const LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY = 'rp_town_last_world_tod_override';
export const LAST_EFFECTIVE_TOD_STORAGE_KEY = 'rp_town_last_effective_tod';
export const LAST_TZ_STORAGE_KEY = 'rp_town_last_tz';

export interface StoredWorldTodOverride {
  worldId: string;
  tod: TimeOfDay;
}

function isValidTimeOfDay(value: unknown): value is TimeOfDay {
  return value === 'morning' || value === 'afternoon' || value === 'dusk' || value === 'night';
}

function isValidTimeOfDayChoice(value: unknown): value is TimeOfDayChoice {
  return value === 'auto' || isValidTimeOfDay(value);
}

function getSafeLocalStorage(): Storage | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function getLocalClockInfo(
  tz: string,
  now: Date = new Date(),
): { label: string; autoTod: TimeOfDay } {
  const trimmedTz = typeof tz === 'string' ? tz.trim() : '';
  let hour = now.getHours();
  let timeText = '';
  let formattedWithTz = false;

  if (trimmedTz) {
    try {
      const parts = new Intl.DateTimeFormat('zh-CN', {
        timeZone: trimmedTz,
        weekday: 'short',
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
      }).formatToParts(now);
      const weekday = parts.find((p) => p.type === 'weekday')?.value ?? '';
      const hStr = parts.find((p) => p.type === 'hour')?.value ?? '12';
      const mStr = parts.find((p) => p.type === 'minute')?.value ?? '00';
      const parsedHour = Number.parseInt(hStr, 10);
      if (Number.isFinite(parsedHour)) {
        hour = ((parsedHour % 24) + 24) % 24;
        const hh = String(hour).padStart(2, '0');
        timeText = weekday ? `${weekday} ${hh}:${mStr}` : `${hh}:${mStr}`;
        formattedWithTz = true;
      }
    } catch {
      // Invalid timezone string — safely fall back to local clock below.
    }
  }

  if (!formattedWithTz) {
    hour = now.getHours();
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

  return { label: timeText, autoTod };
}

export function readStoredTodChoice(): TimeOfDayChoice {
  try {
    const storage = getSafeLocalStorage();
    const raw = storage?.getItem(TOD_STORAGE_KEY);
    if (isValidTimeOfDayChoice(raw)) {
      return raw;
    }
  } catch {
    // Ignore storage read failures.
  }
  return 'auto';
}

export function writeStoredTodChoice(choice: TimeOfDayChoice): void {
  const safeChoice: TimeOfDayChoice = isValidTimeOfDayChoice(choice) ? choice : 'auto';
  try {
    const storage = getSafeLocalStorage();
    storage?.setItem(TOD_STORAGE_KEY, safeChoice);
  } catch {
    // Ignore storage write failures.
  }
}

export function readNightUiFollowEnabled(): boolean {
  try {
    const storage = getSafeLocalStorage();
    const raw = storage?.getItem(NIGHT_UI_FOLLOW_STORAGE_KEY);
    if (raw === null || raw === undefined) return true;
    const normalized = raw.trim().toLowerCase();
    return normalized !== '0' && normalized !== 'false';
  } catch {
    return true;
  }
}

export function writeNightUiFollowEnabled(enabled: boolean): void {
  try {
    const storage = getSafeLocalStorage();
    storage?.setItem(NIGHT_UI_FOLLOW_STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage write failures.
  }
}

export function extractWorldTodOverride(
  world: { map_config?: { time_of_day_override?: unknown } | null } | null | undefined,
): TimeOfDay | null {
  const raw = world?.map_config?.time_of_day_override;
  return isValidTimeOfDay(raw) ? raw : null;
}

export function readStoredWorldThemeKey(): WorldThemeKey | null {
  try {
    const storage = getSafeLocalStorage();
    const raw = storage?.getItem(WORLD_THEME_STORAGE_KEY);
    return isValidWorldThemeKey(raw) ? raw : null;
  } catch {
    return null;
  }
}

export function readStoredWorldId(): string | null {
  try {
    const storage = getSafeLocalStorage();
    const raw = storage?.getItem(LAST_WORLD_ID_STORAGE_KEY)?.trim();
    return raw ? raw : null;
  } catch {
    return null;
  }
}

export function readStoredWorldTodOverride(expectedWorldId?: string | null): TimeOfDay | null {
  try {
    const storage = getSafeLocalStorage();
    const raw = storage?.getItem(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    const record = parsed as Record<string, unknown>;
    const worldId = typeof record.worldId === 'string' ? record.worldId.trim() : '';
    const tod = record.tod;
    if (!worldId || !isValidTimeOfDay(tod)) return null;
    const expected = typeof expectedWorldId === 'string' ? expectedWorldId.trim() : '';
    if (expected && worldId !== expected) return null;
    return tod;
  } catch {
    return null;
  }
}

export function writeStoredWorldTodOverride(
  worldId: string | null | undefined,
  tod: TimeOfDay | null | undefined,
): void {
  try {
    const storage = getSafeLocalStorage();
    if (!storage) return;
    const cleanWorldId = typeof worldId === 'string' ? worldId.trim() : '';
    if (cleanWorldId && isValidTimeOfDay(tod)) {
      const payload: StoredWorldTodOverride = { worldId: cleanWorldId, tod };
      storage.setItem(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY, JSON.stringify(payload));
    } else {
      storage.removeItem(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY);
    }
  } catch {
    // Ignore storage write failures.
  }
}

export function clearStoredWorldTodOverride(): void {
  writeStoredWorldTodOverride(null, null);
}

export function readStoredLastTz(): string | null {
  try {
    const storage = getSafeLocalStorage();
    const raw = storage?.getItem(LAST_TZ_STORAGE_KEY)?.trim();
    return raw ? raw : null;
  } catch {
    return null;
  }
}

export function resolveEffectiveTod(
  choice: TimeOfDayChoice,
  mapOverride: TimeOfDay | null | undefined,
  tz: string,
  now?: Date,
): TimeOfDay {
  if (choice !== 'auto' && isValidTimeOfDay(choice)) {
    return choice;
  }
  if (isValidTimeOfDay(mapOverride)) {
    return mapOverride;
  }
  return getLocalClockInfo(tz, now).autoTod;
}

export function resolveThemeSurfaceMode(
  themeKey: unknown,
  effectiveTod?: TimeOfDay | null,
  nightUiFollowEnabled = true,
): ThemeSurfaceMode {
  if (getWorldThemeMeta(themeKey).isDark) {
    return 'dark';
  }
  if (effectiveTod === 'night' && nightUiFollowEnabled) {
    return 'dark';
  }
  return 'light';
}

export function resolveThemeMetaColor(
  themeKey: WorldThemeKey,
  surfaceMode: ThemeSurfaceMode,
): string {
  const safeKey = resolveWorldThemeKey(themeKey);
  switch (safeKey) {
    case 'cyber_neon':
      return '#0b1120';
    case 'starry_academy':
      return '#12152b';
    case 'gothic_crimson':
      return '#151014';
    case 'ink_wash':
      return surfaceMode === 'dark' ? '#141d1d' : '#f3f5f0';
    case 'warm_paper':
    default:
      return surfaceMode === 'dark' ? '#121a25' : '#faf7f2';
  }
}

function syncMetaTag(name: string, content: string): void {
  if (typeof document === 'undefined' || typeof document.querySelector !== 'function') {
    return;
  }
  let meta = document.querySelector(`meta[name="${name}"]`) as HTMLMetaElement | null;
  if (!meta && document.head && typeof document.createElement === 'function') {
    meta = document.createElement('meta');
    meta.setAttribute('name', name);
    document.head.appendChild(meta);
  }
  if (meta && typeof meta.setAttribute === 'function') {
    meta.setAttribute('content', content);
  }
}

function syncCachedWorldThemeState(
  themeKey: WorldThemeKey | null,
  worldId: string | null,
  effectiveTod: TimeOfDay | null,
  tz: string | null,
): void {
  try {
    const storage = getSafeLocalStorage();
    if (!storage) return;
    if (themeKey) {
      storage.setItem(WORLD_THEME_STORAGE_KEY, themeKey);
      const cleanWorldId = typeof worldId === 'string' ? worldId.trim() : '';
      if (cleanWorldId) {
        storage.setItem(LAST_WORLD_ID_STORAGE_KEY, cleanWorldId);
      }
    } else {
      storage.removeItem(WORLD_THEME_STORAGE_KEY);
      storage.removeItem(LAST_WORLD_ID_STORAGE_KEY);
      storage.removeItem(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY);
    }
    if (effectiveTod) {
      storage.setItem(LAST_EFFECTIVE_TOD_STORAGE_KEY, effectiveTod);
    }
    const cleanTz = typeof tz === 'string' ? tz.trim() : '';
    if (cleanTz) {
      storage.setItem(LAST_TZ_STORAGE_KEY, cleanTz);
    }
  } catch {
    // Ignore storage failures (private browsing / disabled storage / restricted webviews).
  }
}

export interface ApplyWorldThemeOptions {
  effectiveTod?: TimeOfDay | null;
  nightUiFollowEnabled?: boolean;
  tz?: string | null;
}

export function applyWorldThemeToDocument(
  world:
    | (Pick<WorldSummary, 'name' | 'theme_key'> &
        Partial<Pick<WorldSummary, 'id' | 'map_config'>>)
    | null
    | undefined,
  opts?: ApplyWorldThemeOptions,
): void {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  const themeKey = resolveWorldThemeKey(world?.theme_key);

  // Defensive fallback: only explicit `effectiveTod: null` clears `data-tod`.
  // Omitting `opts` or `opts.effectiveTod` preserves active TOD / stored preferences instead of flashing daytime.
  let effectiveTod: TimeOfDay | null;
  if (opts?.effectiveTod === null) {
    effectiveTod = null;
  } else if (isValidTimeOfDay(opts?.effectiveTod)) {
    effectiveTod = opts.effectiveTod;
  } else {
    const storedChoice = readStoredTodChoice();
    const worldOverride =
      world && world.map_config !== undefined
        ? extractWorldTodOverride(world)
        : world
          ? readStoredWorldTodOverride(world.id ?? readStoredWorldId())
          : null;
    const domTod = root.dataset.tod;
    if (storedChoice !== 'auto') {
      effectiveTod = storedChoice;
    } else if (worldOverride) {
      effectiveTod = worldOverride;
    } else if (isValidTimeOfDay(domTod)) {
      effectiveTod = domTod;
    } else {
      const fallbackTz = opts?.tz ?? readStoredLastTz() ?? '';
      effectiveTod = resolveEffectiveTod(storedChoice, null, fallbackTz);
    }
  }

  const nightUiFollowEnabled = opts?.nightUiFollowEnabled ?? readNightUiFollowEnabled();
  const surfaceMode = resolveThemeSurfaceMode(themeKey, effectiveTod, nightUiFollowEnabled);
  const metaColor = resolveThemeMetaColor(themeKey, surfaceMode);

  root.dataset.worldTheme = themeKey;
  if (effectiveTod) {
    root.dataset.tod = effectiveTod;
  } else {
    delete root.dataset.tod;
  }
  root.dataset.themeMode = surfaceMode;
  root.style.colorScheme = surfaceMode;
  // Clear pre-hydration inline canvas overrides so world-themes.css tokens drive runtime switching cleanly.
  root.style.backgroundColor = '';
  root.style.color = '';

  syncMetaTag('color-scheme', surfaceMode);
  syncMetaTag('theme-color', metaColor);
  syncCachedWorldThemeState(
    world ? themeKey : null,
    world?.id ?? null,
    effectiveTod,
    opts?.tz ?? null,
  );

  const worldName = world?.name?.trim();
  document.title = worldName ? `${worldName} · Tide Town` : '潮汐小镇 · Tide Town';
}

export interface RoomRoleOption {
  value: RoomRole;
  label: string;
  shortLabel: string;
  description: string;
  defaultExcluded: boolean;
}

export const ROOM_ROLE_OPTIONS: readonly RoomRoleOption[] = [
  {
    value: 'general',
    label: '通用房间',
    shortLabel: '通用',
    description: '常规功能空间，按角色日程与自由漫游正常访问',
    defaultExcluded: false,
  },
  {
    value: 'living',
    label: '起居 / 客厅',
    shortLabel: '客厅',
    description: '居家公共起居区，默认作为世界初始落位点与相聚空间',
    defaultExcluded: false,
  },
  {
    value: 'kitchen',
    label: '厨房 / 餐厨',
    shortLabel: '厨房',
    description: '用餐、下厨、泡茶或日常烟火互动空间',
    defaultExcluded: false,
  },
  {
    value: 'bath',
    label: '卫浴 / 洗漱',
    shortLabel: '卫浴',
    description: '洗漱与更衣区，日常时段短时访问',
    defaultExcluded: false,
  },
  {
    value: 'user_bedroom',
    label: '我的卧室（主角私室）',
    shortLabel: '我的卧室',
    description: '属于你的私人卧室，不参与其他角色默认卧室分配',
    defaultExcluded: false,
  },
  {
    value: 'char_bedroom',
    label: '角色卧室（可分配）',
    shortLabel: '角色卧室',
    description: '可供同居伙伴认领为专属卧室，供夜间睡眠与独处',
    defaultExcluded: false,
  },
  {
    value: 'public',
    label: '公共区域 / 外出场所',
    shortLabel: '公共',
    description: '店铺、学院、广场或户外等对外开放空间',
    defaultExcluded: false,
  },
  {
    value: 'private_excluded',
    label: '私密 / 隔离房间（禁止排班）',
    shortLabel: '私密隔离',
    description: '绝不进入角色每日自动排班，仅在你主动邀约或同行时进入',
    defaultExcluded: true,
  },
] as const;

export const ROOM_ROLE_MAP: Readonly<Record<RoomRole, RoomRoleOption>> = Object.fromEntries(
  ROOM_ROLE_OPTIONS.map((item) => [item.value, item]),
) as Record<RoomRole, RoomRoleOption>;

export function isValidRoomRole(value: unknown): value is RoomRole {
  return typeof value === 'string' && Object.prototype.hasOwnProperty.call(ROOM_ROLE_MAP, value);
}

export function getRoomRoleMeta(role: string | null | undefined): RoomRoleOption {
  if (isValidRoomRole(role)) {
    return ROOM_ROLE_MAP[role];
  }
  return ROOM_ROLE_MAP.general;
}

export interface PlaceCategoryOption {
  value: string;
  label: string;
  description: string;
}

export const PLACE_CATEGORY_OPTIONS: readonly PlaceCategoryOption[] = [
  { value: 'residential', label: '居所 / 宿舍', description: '主角与伙伴共同居住的住宅、宿舍或据点' },
  { value: 'commercial', label: '商业 / 餐饮', description: '咖啡馆、酒馆、市集、商店与工坊' },
  { value: 'outdoor', label: '户外 / 自然', description: '公园、海岸、山林、庭院与露天观景处' },
  { value: 'public', label: '公共 / 枢纽', description: '广场、车站、市政厅、会客厅与公共大厅' },
  { value: 'academy', label: '学院 / 藏馆', description: '图书馆、教室、实验室、书院与研究所' },
  { value: 'fantasy', label: '奇幻 / 灵境', description: '魔法塔、宗门、秘境、神殿与炼金室' },
  { value: 'scifi', label: '科幻 / 赛博', description: '义体诊所、控制舰桥、数据中心与霓虹街区' },
  { value: 'landmark', label: '地标 / 景致', description: '灯塔、钟楼、观星台与标志性建筑' },
  { value: 'secret', label: '隐秘 / 禁区', description: '地下室、密道、结界空间与秘密基地' },
  { value: 'custom', label: '自定义场所', description: '任意其他跨题材特色地点' },
] as const;

export const PLACE_CATEGORY_LABEL_MAP: Readonly<Record<string, string>> = Object.fromEntries(
  PLACE_CATEGORY_OPTIONS.map((item) => [item.value, item.label]),
);

export function getPlaceCategoryLabel(category: string | null | undefined): string {
  if (!category) return '场所';
  return PLACE_CATEGORY_LABEL_MAP[category] ?? category;
}
