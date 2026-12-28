import type { RoomRole, WorldSummary, WorldThemeKey } from './types';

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

export const WORLD_THEME_STORAGE_KEY = 'rp_town_last_world_theme';

export function resolveThemeSurfaceMode(themeKey: unknown): ThemeSurfaceMode {
  return getWorldThemeMeta(themeKey).isDark ? 'dark' : 'light';
}

function syncCachedWorldTheme(themeKey: WorldThemeKey | null): void {
  try {
    if (typeof window === 'undefined') return;
    const storage = window.localStorage;
    if (!storage) return;
    if (themeKey) {
      storage.setItem(WORLD_THEME_STORAGE_KEY, themeKey);
    } else {
      storage.removeItem(WORLD_THEME_STORAGE_KEY);
    }
  } catch {
    // Ignore storage failures (private browsing / disabled storage / restricted webviews).
  }
}

export function applyWorldThemeToDocument(
  world: Pick<WorldSummary, 'name' | 'theme_key'> | null | undefined,
): void {
  if (typeof document === 'undefined') return;
  const themeKey = resolveWorldThemeKey(world?.theme_key);
  const surfaceMode = resolveThemeSurfaceMode(themeKey);
  document.documentElement.dataset.worldTheme = themeKey;
  document.documentElement.dataset.themeMode = surfaceMode;
  document.documentElement.style.colorScheme = surfaceMode;
  // Clear pre-hydration inline canvas overrides so world-themes.css tokens drive runtime switching cleanly.
  document.documentElement.style.backgroundColor = '';
  document.documentElement.style.color = '';
  syncCachedWorldTheme(world ? themeKey : null);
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
