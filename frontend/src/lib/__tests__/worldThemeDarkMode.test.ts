import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import {
  LAST_EFFECTIVE_TOD_STORAGE_KEY,
  LAST_TZ_STORAGE_KEY,
  LAST_WORLD_ID_STORAGE_KEY,
  LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY,
  NIGHT_UI_FOLLOW_STORAGE_KEY,
  TOD_STORAGE_KEY,
  WORLD_THEMES,
  WORLD_THEME_STORAGE_KEY,
  applyWorldThemeToDocument,
  clearStoredWorldTodOverride,
  extractWorldTodOverride,
  getLocalClockInfo,
  readNightUiFollowEnabled,
  readStoredTodChoice,
  readStoredWorldId,
  readStoredWorldTodOverride,
  resolveEffectiveTod,
  resolveThemeMetaColor,
  resolveThemeSurfaceMode,
  writeNightUiFollowEnabled,
  writeStoredTodChoice,
  writeStoredWorldTodOverride,
} from '../worldThemes.ts';

// Allow Node's native TS loader to resolve extensionless relative TS imports inside appStore.ts
registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (err) {
      if (
        (specifier.startsWith('./') || specifier.startsWith('../')) &&
        !specifier.endsWith('.ts') &&
        !specifier.endsWith('.tsx') &&
        !specifier.endsWith('.js') &&
        context.parentURL?.startsWith('file:')
      ) {
        const base = path.resolve(path.dirname(fileURLToPath(context.parentURL)), specifier);
        if (fs.existsSync(`${base}.ts`)) {
          return nextResolve(`${specifier}.ts`, context);
        }
      }
      throw err;
    }
  },
});

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const INDEX_HTML_PATH = path.join(FRONTEND_ROOT, 'index.html');
const WORLD_THEMES_CSS_PATH = path.join(FRONTEND_ROOT, 'src', 'styles', 'world-themes.css');
const PROVIDER_MODEL_LIST_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'components',
  'settings',
  'ProviderModelList.tsx',
);

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, '');
}

function srgbChannelToLinear(channel255: number): number {
  const c = channel255 / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.trim().replace(/^#/, '');
  assert.match(clean, /^[0-9a-fA-F]{6}$/, `Expected 6-digit hex color, got ${hex}`);
  return [
    Number.parseInt(clean.slice(0, 2), 16),
    Number.parseInt(clean.slice(2, 4), 16),
    Number.parseInt(clean.slice(4, 6), 16),
  ];
}

function contrastRatio(hexA: string, hexB: string): number {
  const lum = (rgb: [number, number, number]) =>
    0.2126 * srgbChannelToLinear(rgb[0]) +
    0.7152 * srgbChannelToLinear(rgb[1]) +
    0.0722 * srgbChannelToLinear(rgb[2]);
  const l1 = lum(hexToRgb(hexA));
  const l2 = lum(hexToRgb(hexB));
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

function extractSelectorBlockVars(css: string, selector: string): Record<string, string> {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`^\\s*${escaped}\\s*\\{([\\s\\S]*?)\\}`, 'm');
  const match = css.match(re);
  assert.ok(match, `Missing root variable block for ${selector}`);
  const vars: Record<string, string> = {};
  for (const line of match[1].split('\n')) {
    const m = line.match(/^\s*(--[a-z0-9-]+)\s*:\s*([^;]+);/i);
    if (m) vars[m[1]] = m[2].trim();
  }
  return vars;
}

function createFakeMetaDocument(initialMetas: Record<string, string> = {}) {
  const metas = new Map<string, { name: string; content: string; setAttribute: (k: string, v: string) => void; getAttribute: (k: string) => string | null }>();
  const makeMeta = (name: string, content = '') => {
    const el = {
      name,
      content,
      setAttribute(k: string, v: string) {
        if (k === 'name') {
          this.name = String(v);
        } else if (k === 'content') {
          this.content = String(v);
        }
      },
      getAttribute(k: string) {
        if (k === 'name') return this.name;
        if (k === 'content') return this.content;
        return null;
      },
    };
    return el;
  };
  for (const [name, content] of Object.entries(initialMetas)) {
    metas.set(name, makeMeta(name, content));
  }
  return {
    metas,
    documentElement: {
      dataset: {} as Record<string, string>,
      style: { colorScheme: '', backgroundColor: '', color: '' },
    },
    head: {
      appendChild(el: ReturnType<typeof makeMeta>) {
        if (el.name) metas.set(el.name, el);
      },
    },
    createElement(tag: string) {
      assert.equal(tag, 'meta');
      return makeMeta('', '');
    },
    querySelector(selector: string) {
      const m = selector.match(/^meta\[name="([^"]+)"\]$/);
      return m ? (metas.get(m[1]) ?? null) : null;
    },
    title: '',
  };
}

function createFakeStorage(initial: Record<string, string> = {}) {
  const store = new Map<string, string>(Object.entries(initial));
  return {
    store,
    storage: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => {
        store.set(key, String(value));
      },
      removeItem: (key: string) => {
        store.delete(key);
      },
    },
  };
}

test('getLocalClockInfo and resolveEffectiveTod bucket hours accurately across timezones and overrides', () => {
  // Asia/Shanghai = UTC+8
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T21:00:00Z')).autoTod, 'morning'); // 05:00
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T02:59:00Z')).autoTod, 'morning'); // 10:59
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T03:00:00Z')).autoTod, 'afternoon'); // 11:00
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T08:59:00Z')).autoTod, 'afternoon'); // 16:59
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T09:00:00Z')).autoTod, 'dusk'); // 17:00
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T11:59:00Z')).autoTod, 'dusk'); // 19:59
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T12:00:00Z')).autoTod, 'night'); // 20:00
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T16:05:00Z')).autoTod, 'night'); // 00:05
  assert.equal(getLocalClockInfo('Asia/Shanghai', new Date('2026-06-15T20:59:00Z')).autoTod, 'night'); // 04:59

  // Invalid timezone safely falls back to local clock without throwing
  const fallback = getLocalClockInfo('Invalid/Nowhere_TZ', new Date('2026-06-15T12:00:00Z'));
  assert.ok(['morning', 'afternoon', 'dusk', 'night'].includes(fallback.autoTod));
  assert.ok(fallback.label.length > 0);

  // Precedence: manual choice > mapOverride > clock autoTod
  const shanghaiNoon = new Date('2026-06-15T04:00:00Z'); // 12:00 Shanghai (afternoon)
  assert.equal(resolveEffectiveTod('night', 'morning', 'Asia/Shanghai', shanghaiNoon), 'night');
  assert.equal(resolveEffectiveTod('auto', 'dusk', 'Asia/Shanghai', shanghaiNoon), 'dusk');
  assert.equal(resolveEffectiveTod('auto', null, 'Asia/Shanghai', shanghaiNoon), 'afternoon');
  assert.equal(
    resolveEffectiveTod('auto', undefined, 'Asia/Shanghai', new Date('2026-06-15T14:30:00Z')),
    'night',
  );
});

test('storage helpers validate TOD choices and night-UI-follow defaults safely', () => {
  const prevWindow = (globalThis as { window?: unknown }).window;
  const { store, storage } = createFakeStorage();
  (globalThis as { window?: unknown }).window = { localStorage: storage };
  try {
    assert.equal(readStoredTodChoice(), 'auto');
    assert.equal(readNightUiFollowEnabled(), true);

    writeStoredTodChoice('night');
    assert.equal(store.get(TOD_STORAGE_KEY), 'night');
    assert.equal(readStoredTodChoice(), 'night');

    store.set(TOD_STORAGE_KEY, 'invalid_tod');
    assert.equal(readStoredTodChoice(), 'auto');

    writeNightUiFollowEnabled(false);
    assert.equal(store.get(NIGHT_UI_FOLLOW_STORAGE_KEY), '0');
    assert.equal(readNightUiFollowEnabled(), false);

    store.set(NIGHT_UI_FOLLOW_STORAGE_KEY, 'false');
    assert.equal(readNightUiFollowEnabled(), false);

    writeNightUiFollowEnabled(true);
    assert.equal(store.get(NIGHT_UI_FOLLOW_STORAGE_KEY), '1');
    assert.equal(readNightUiFollowEnabled(), true);

    store.set(NIGHT_UI_FOLLOW_STORAGE_KEY, 'anything_else');
    assert.equal(readNightUiFollowEnabled(), true);

    // Storage errors never throw
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: () => {
          throw new Error('SecurityError');
        },
        setItem: () => {
          throw new Error('SecurityError');
        },
      },
    };
    assert.equal(readStoredTodChoice(), 'auto');
    assert.equal(readNightUiFollowEnabled(), true);
    assert.doesNotThrow(() => writeStoredTodChoice('dusk'));
    assert.doesNotThrow(() => writeNightUiFollowEnabled(false));
  } finally {
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});

test('resolveThemeSurfaceMode and resolveThemeMetaColor handle daytime, night follow, toggle-off, and dark skins', () => {
  // Without effectiveTod (default light for light themes, dark for dark themes)
  assert.equal(resolveThemeSurfaceMode('warm_paper'), 'light');
  assert.equal(resolveThemeSurfaceMode('ink_wash'), 'light');
  assert.equal(resolveThemeSurfaceMode('cyber_neon'), 'dark');
  assert.equal(resolveThemeSurfaceMode('starry_academy'), 'dark');
  assert.equal(resolveThemeSurfaceMode('gothic_crimson'), 'dark');

  for (const meta of WORLD_THEMES) {
    assert.equal(
      resolveThemeSurfaceMode(meta.key),
      meta.isDark ? 'dark' : 'light',
      `Mismatch between WORLD_THEMES[${meta.key}].isDark and resolveThemeSurfaceMode`,
    );
  }

  // Light skins enter dark mode at night ONLY when nightUiFollowEnabled is true
  for (const lightTheme of ['warm_paper', 'ink_wash'] as const) {
    assert.equal(resolveThemeSurfaceMode(lightTheme, 'morning', true), 'light');
    assert.equal(resolveThemeSurfaceMode(lightTheme, 'afternoon', true), 'light');
    assert.equal(resolveThemeSurfaceMode(lightTheme, 'dusk', true), 'light');
    assert.equal(resolveThemeSurfaceMode(lightTheme, 'night', true), 'dark');
    assert.equal(resolveThemeSurfaceMode(lightTheme, 'night', false), 'light');
  }

  // Inherently dark skins stay dark regardless of time of day or nightUiFollowEnabled toggle
  for (const darkTheme of ['cyber_neon', 'starry_academy', 'gothic_crimson'] as const) {
    assert.equal(resolveThemeSurfaceMode(darkTheme, 'morning', false), 'dark');
    assert.equal(resolveThemeSurfaceMode(darkTheme, 'afternoon', true), 'dark');
    assert.equal(resolveThemeSurfaceMode(darkTheme, 'night', false), 'dark');
  }

  // Invalid theme keys safely fall back to warm_paper behavior
  for (const invalid of [null, undefined, '', 'unknown_theme', 42, {}, []]) {
    assert.equal(resolveThemeSurfaceMode(invalid), 'light');
    assert.equal(resolveThemeSurfaceMode(invalid, 'night', true), 'dark');
    assert.equal(resolveThemeSurfaceMode(invalid, 'night', false), 'light');
  }

  // Exact <meta name="theme-color"> mapping
  assert.equal(resolveThemeMetaColor('warm_paper', 'dark'), '#121a25');
  assert.equal(resolveThemeMetaColor('warm_paper', 'light'), '#faf7f2');
  assert.equal(resolveThemeMetaColor('ink_wash', 'dark'), '#141d1d');
  assert.equal(resolveThemeMetaColor('ink_wash', 'light'), '#f3f5f0');
  assert.equal(resolveThemeMetaColor('cyber_neon', 'dark'), '#0b1120');
  assert.equal(resolveThemeMetaColor('starry_academy', 'dark'), '#12152b');
  assert.equal(resolveThemeMetaColor('gothic_crimson', 'dark'), '#151014');
});

test('applyWorldThemeToDocument synchronizes dataset, meta color-scheme/theme-color, title, and storage cache', () => {
  const prevDocument = (globalThis as { document?: unknown }).document;
  const prevWindow = (globalThis as { window?: unknown }).window;
  const fakeDoc = createFakeMetaDocument({ 'color-scheme': 'light dark' });
  const { store, storage } = createFakeStorage();

  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = { localStorage: storage };
  try {
    // Pre-hydration inline styles should be cleared on runtime apply
    fakeDoc.documentElement.style.backgroundColor = '#121a25';
    fakeDoc.documentElement.style.color = '#f2f6fb';

    // warm_paper at night with nightUiFollow=true enters dark mode and creates missing theme-color meta
    applyWorldThemeToDocument(
      { name: '潮汐小镇', theme_key: 'warm_paper' },
      { effectiveTod: 'night', nightUiFollowEnabled: true, tz: 'Asia/Shanghai' },
    );
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'warm_paper');
    assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'dark');
    assert.equal(fakeDoc.documentElement.style.backgroundColor, '');
    assert.equal(fakeDoc.documentElement.style.color, '');
    assert.equal(fakeDoc.metas.get('color-scheme')?.content, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#121a25');
    assert.equal(fakeDoc.title, '潮汐小镇 · Tide Town');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'warm_paper');
    assert.equal(store.get(LAST_EFFECTIVE_TOD_STORAGE_KEY), 'night');
    assert.equal(store.get(LAST_TZ_STORAGE_KEY), 'Asia/Shanghai');

    // warm_paper at night with nightUiFollow=false stays light
    applyWorldThemeToDocument(
      { name: '潮汐小镇', theme_key: 'warm_paper' },
      { effectiveTod: 'night', nightUiFollowEnabled: false, tz: 'Asia/Shanghai' },
    );
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'light');
    assert.equal(fakeDoc.metas.get('color-scheme')?.content, 'light');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#faf7f2');

    // warm_paper in daytime stays light
    applyWorldThemeToDocument(
      { name: '潮汐小镇', theme_key: 'warm_paper' },
      { effectiveTod: 'afternoon', nightUiFollowEnabled: true, tz: 'Asia/Shanghai' },
    );
    assert.equal(fakeDoc.documentElement.dataset.tod, 'afternoon');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#faf7f2');

    // ink_wash at night -> moonlit pine-ink dark (#141d1d)
    applyWorldThemeToDocument(
      { id: 'w_ink', name: '水墨清溪', theme_key: 'ink_wash' },
      { effectiveTod: 'night', nightUiFollowEnabled: true, tz: 'Asia/Shanghai' },
    );
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'ink_wash');
    assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#141d1d');
    assert.equal(store.get(LAST_WORLD_ID_STORAGE_KEY), 'w_ink');

    // P2-09 defense: calling applyWorldThemeToDocument WITHOUT opts during active night mode
    // must preserve data-tod="night" and keep dark mode instead of flashing back to daytime!
    applyWorldThemeToDocument({ id: 'w_ink', name: '水墨清溪', theme_key: 'ink_wash' });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'ink_wash');
    assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#141d1d');

    // Only explicit `{ effectiveTod: null }` clears data-tod and restores daytime light mode
    applyWorldThemeToDocument(
      { id: 'w_ink', name: '水墨清溪', theme_key: 'ink_wash' },
      { effectiveTod: null },
    );
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'ink_wash');
    assert.equal(fakeDoc.documentElement.dataset.tod, undefined);
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'light');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#f3f5f0');

    // Omitting opts when world has map_config.time_of_day_override="night" applies night dark mode
    applyWorldThemeToDocument({
      id: 'w_night_world',
      name: '永夜书城',
      theme_key: 'warm_paper',
      map_config: { time_of_day_override: 'night' },
    });
    assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#121a25');

    // Inherently dark themes stay dark even with nightUiFollowEnabled=false in morning
    applyWorldThemeToDocument(
      { name: '霓虹雨城', theme_key: 'cyber_neon' },
      { effectiveTod: 'morning', nightUiFollowEnabled: false, tz: 'Asia/Shanghai' },
    );
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'cyber_neon');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#0b1120');

    applyWorldThemeToDocument({ name: '星轨学院', theme_key: 'starry_academy' });
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#12152b');

    applyWorldThemeToDocument({ name: '绯红古堡', theme_key: 'gothic_crimson' });
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#151014');

    // Invalid theme_key on a live world sanitizes to warm_paper in cache
    applyWorldThemeToDocument(
      { name: '未知主题世界', theme_key: 'malicious<script>' as never },
      { effectiveTod: 'afternoon' },
    );
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'warm_paper');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'warm_paper');

    // Logout (null) clears WORLD_THEME_STORAGE_KEY, LAST_WORLD_ID_STORAGE_KEY, and LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY
    writeStoredWorldTodOverride('w_night_world', 'night');
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), true);
    applyWorldThemeToDocument(null, { effectiveTod: null });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'warm_paper');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'light');
    assert.equal(fakeDoc.title, '潮汐小镇 · Tide Town');
    assert.equal(store.has(WORLD_THEME_STORAGE_KEY), false);
    assert.equal(store.has(LAST_WORLD_ID_STORAGE_KEY), false);
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);

    // Logout at night keeps eye-friendly night login gate while still clearing world cache keys
    store.set(WORLD_THEME_STORAGE_KEY, 'ink_wash');
    store.set(LAST_WORLD_ID_STORAGE_KEY, 'w_ink');
    writeStoredWorldTodOverride('w_ink', 'night');
    applyWorldThemeToDocument(null, { effectiveTod: 'night', nightUiFollowEnabled: true });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'warm_paper');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.metas.get('theme-color')?.content, '#121a25');
    assert.equal(store.has(WORLD_THEME_STORAGE_KEY), false);
    assert.equal(store.has(LAST_WORLD_ID_STORAGE_KEY), false);
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);

    // Storage exceptions never break theme application
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: () => {
          throw new Error('SecurityError');
        },
        setItem: () => {
          throw new Error('SecurityError');
        },
        removeItem: () => {
          throw new Error('SecurityError');
        },
      },
    };
    applyWorldThemeToDocument({ name: '离线星海', theme_key: 'starry_academy' });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'starry_academy');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
  } finally {
    if (prevDocument === undefined) {
      delete (globalThis as { document?: unknown }).document;
    } else {
      (globalThis as { document?: unknown }).document = prevDocument;
    }
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});

test('frontend/index.html declares color-scheme & theme-color metadata and runs night-aware zero-FOUC guard script', () => {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  assert.match(
    html,
    /<meta\s+name="color-scheme"\s+content="light dark"\s*\/?>/i,
    'index.html <head> must declare <meta name="color-scheme" content="light dark" />',
  );
  assert.match(
    html,
    /<meta\s+name="theme-color"\s+content="#faf7f2"\s*\/?>/i,
    'index.html <head> must declare <meta name="theme-color" content="#faf7f2" />',
  );

  // Never embed inline <style> inside index.html (breaks Vite 6 html-inline-proxy on Windows)
  assert.doesNotMatch(html, /<style[\s>]/i);

  const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, 'index.html <head> must include synchronous pre-hydration theme script');
  const scriptBody = scriptMatch[1];
  for (const key of [
    WORLD_THEME_STORAGE_KEY,
    LAST_WORLD_ID_STORAGE_KEY,
    LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY,
    TOD_STORAGE_KEY,
    NIGHT_UI_FOLLOW_STORAGE_KEY,
    LAST_TZ_STORAGE_KEY,
    LAST_EFFECTIVE_TOD_STORAGE_KEY,
  ]) {
    assert.ok(scriptBody.includes(key), `Pre-hydration script must read ${key}`);
  }
  assert.doesNotMatch(
    scriptBody,
    /\b(innerHTML|outerHTML|eval|Function|document\.write)\b/,
    'Pre-hydration script must stay purely static without dynamic HTML/code execution',
  );

  const RealDate = Date;
  const runPreHydration = (
    storageMap: Record<string, string | null>,
    fixedIso: string,
    throwOnRead = false,
  ) => {
    const fixedTime = new RealDate(fixedIso).getTime();
    class FixedDate extends RealDate {
      constructor(...args: unknown[]) {
        if (args.length === 0) {
          super(fixedTime);
        } else {
          // @ts-expect-error passthrough constructor for VM sandbox
          super(...args);
        }
      }
      static override now() {
        return fixedTime;
      }
    }

    const fakeDoc = createFakeMetaDocument({
      'color-scheme': 'light dark',
      'theme-color': '#faf7f2',
    });
    const fakeWindow = {
      localStorage: {
        getItem: (key: string) => {
          if (throwOnRead) throw new Error('blocked');
          return Object.prototype.hasOwnProperty.call(storageMap, key) ? storageMap[key] : null;
        },
      },
    };
    vm.runInNewContext(scriptBody, {
      window: fakeWindow,
      document: fakeDoc,
      Date: FixedDate,
      Intl,
    });
    return {
      el: fakeDoc.documentElement,
      colorSchemeMeta: fakeDoc.metas.get('color-scheme')?.content,
      themeColorMeta: fakeDoc.metas.get('theme-color')?.content,
    };
  };

  const SHANGHAI_DAY = '2026-06-15T06:00:00Z'; // 14:00 Asia/Shanghai (afternoon)
  const SHANGHAI_NIGHT = '2026-06-15T14:30:00Z'; // 22:30 Asia/Shanghai (night)
  const SHANGHAI_LATE_NIGHT = '2026-06-15T18:30:00Z'; // 02:30 Asia/Shanghai (night)

  // 1) warm_paper in Shanghai night (auto) hydrates dark before first paint (zero white flash!)
  for (const nightIso of [SHANGHAI_NIGHT, SHANGHAI_LATE_NIGHT]) {
    const res = runPreHydration(
      { [WORLD_THEME_STORAGE_KEY]: 'warm_paper', [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai' },
      nightIso,
    );
    assert.equal(res.el.dataset.worldTheme, 'warm_paper');
    assert.equal(res.el.dataset.tod, 'night');
    assert.equal(res.el.dataset.themeMode, 'dark');
    assert.equal(res.el.style.colorScheme, 'dark');
    assert.equal(res.el.style.backgroundColor, '#121a25');
    assert.equal(res.el.style.color, '#f2f6fb');
    assert.equal(res.colorSchemeMeta, 'dark');
    assert.equal(res.themeColorMeta, '#121a25');
  }

  // 2) warm_paper in Shanghai daytime (auto) stays light with untouched inline canvas
  {
    const res = runPreHydration(
      { [WORLD_THEME_STORAGE_KEY]: 'warm_paper', [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai' },
      SHANGHAI_DAY,
    );
    assert.equal(res.el.dataset.worldTheme, 'warm_paper');
    assert.equal(res.el.dataset.tod, 'afternoon');
    assert.equal(res.el.dataset.themeMode, 'light');
    assert.equal(res.el.style.colorScheme, 'light');
    assert.equal(res.el.style.backgroundColor, '');
    assert.equal(res.themeColorMeta, '#faf7f2');
  }

  // 3) warm_paper with manual todChoice="night" during daytime still hydrates dark
  {
    const res = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [TOD_STORAGE_KEY]: 'night',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(res.el.dataset.themeMode, 'dark');
    assert.equal(res.el.style.backgroundColor, '#121a25');
    assert.equal(res.themeColorMeta, '#121a25');
  }

  // 4) warm_paper at night with nightUiFollow disabled ('0' or 'false') stays light
  for (const offVal of ['0', 'false']) {
    const res = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [NIGHT_UI_FOLLOW_STORAGE_KEY]: offVal,
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_NIGHT,
    );
    assert.equal(res.el.dataset.tod, 'night');
    assert.equal(res.el.dataset.themeMode, 'light');
    assert.equal(res.el.style.backgroundColor, '');
    assert.equal(res.themeColorMeta, '#faf7f2');
  }

  // 5) ink_wash switches cleanly between moonlit dark (#141d1d) at night and xuan light (#f3f5f0) in daytime
  {
    const nightInk = runPreHydration(
      { [WORLD_THEME_STORAGE_KEY]: 'ink_wash', [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai' },
      SHANGHAI_NIGHT,
    );
    assert.equal(nightInk.el.dataset.worldTheme, 'ink_wash');
    assert.equal(nightInk.el.dataset.themeMode, 'dark');
    assert.equal(nightInk.el.style.backgroundColor, '#141d1d');
    assert.equal(nightInk.el.style.color, '#edf3ee');
    assert.equal(nightInk.themeColorMeta, '#141d1d');

    const dayInk = runPreHydration(
      { [WORLD_THEME_STORAGE_KEY]: 'ink_wash', [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai' },
      SHANGHAI_DAY,
    );
    assert.equal(dayInk.el.dataset.worldTheme, 'ink_wash');
    assert.equal(dayInk.el.dataset.themeMode, 'light');
    assert.equal(dayInk.el.style.backgroundColor, '#f3f5f0');
    assert.equal(dayInk.themeColorMeta, '#f3f5f0');
  }

  // 6) Inherently dark themes stay dark even in daytime with nightUiFollow='0'
  const expectedDarkBg: Record<string, string> = {
    cyber_neon: '#0b1120',
    starry_academy: '#12152b',
    gothic_crimson: '#151014',
  };
  for (const darkKey of ['cyber_neon', 'starry_academy', 'gothic_crimson'] as const) {
    const res = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: darkKey,
        [NIGHT_UI_FOLLOW_STORAGE_KEY]: '0',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(res.el.dataset.worldTheme, darkKey);
    assert.equal(res.el.dataset.themeMode, 'dark');
    assert.equal(res.el.style.colorScheme, 'dark');
    assert.equal(res.el.style.backgroundColor, expectedDarkBg[darkKey]);
    assert.equal(res.themeColorMeta, expectedDarkBg[darkKey]);
  }

  // 7) First visit in daytime, unknown/injected cache values, and storage errors leave DOM untouched
  for (const invalid of [null, '', 'evil" onclick="alert(1)', 'dark', 'CYBER_NEON']) {
    const res = runPreHydration(
      { [WORLD_THEME_STORAGE_KEY]: invalid, [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai' },
      SHANGHAI_DAY,
    );
    assert.equal(res.el.dataset.worldTheme, undefined);
    assert.equal(res.el.dataset.themeMode, undefined);
    assert.equal(res.el.style.colorScheme, '');
  }
  const blocked = runPreHydration({ [WORLD_THEME_STORAGE_KEY]: 'cyber_neon' }, SHANGHAI_NIGHT, true);
  assert.equal(blocked.el.dataset.worldTheme, undefined);

  // 8) First visit / logged-out at night prevents white flash without setting bogus worldTheme
  {
    const res = runPreHydration(
      { [WORLD_THEME_STORAGE_KEY]: null, [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai' },
      SHANGHAI_NIGHT,
    );
    assert.equal(res.el.dataset.worldTheme, undefined);
    assert.equal(res.el.dataset.themeMode, 'dark');
    assert.equal(res.el.style.backgroundColor, '#121a25');
    assert.equal(res.themeColorMeta, '#121a25');
  }

  // 9) P2-08: Per-world server time_of_day_override takes precedence over clock when todChoice is auto
  {
    // Daytime clock + world override "night" -> hydrates dark on /settings refresh (zero white flash)
    const nightOverride = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [LAST_WORLD_ID_STORAGE_KEY]: 'w_midnight',
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: JSON.stringify({
          worldId: 'w_midnight',
          tod: 'night',
        }),
        [TOD_STORAGE_KEY]: 'auto',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(nightOverride.el.dataset.worldTheme, 'warm_paper');
    assert.equal(nightOverride.el.dataset.tod, 'night');
    assert.equal(nightOverride.el.dataset.themeMode, 'dark');
    assert.equal(nightOverride.el.style.backgroundColor, '#121a25');
    assert.equal(nightOverride.themeColorMeta, '#121a25');

    // Nighttime clock + world override "morning" -> hydrates light (zero wrong dark flash)
    const morningOverride = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [LAST_WORLD_ID_STORAGE_KEY]: 'w_dawn',
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: JSON.stringify({
          worldId: 'w_dawn',
          tod: 'morning',
        }),
        [TOD_STORAGE_KEY]: 'auto',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_NIGHT,
    );
    assert.equal(morningOverride.el.dataset.tod, 'morning');
    assert.equal(morningOverride.el.dataset.themeMode, 'light');
    assert.equal(morningOverride.el.style.backgroundColor, '');
    assert.equal(morningOverride.themeColorMeta, '#faf7f2');

    // Mismatched worldId is strictly ignored (per-world isolation) -> falls back to daytime clock
    const mismatchedWorld = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [LAST_WORLD_ID_STORAGE_KEY]: 'w_other',
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: JSON.stringify({
          worldId: 'w_midnight',
          tod: 'night',
        }),
        [TOD_STORAGE_KEY]: 'auto',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(mismatchedWorld.el.dataset.tod, 'afternoon');
    assert.equal(mismatchedWorld.el.dataset.themeMode, 'light');

    // Cached theme without LAST_WORLD_ID_STORAGE_KEY still honors valid override JSON
    const themeWithoutId = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'ink_wash',
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: JSON.stringify({
          worldId: 'w_midnight',
          tod: 'night',
        }),
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(themeWithoutId.el.dataset.tod, 'night');
    assert.equal(themeWithoutId.el.dataset.themeMode, 'dark');
    assert.equal(themeWithoutId.el.style.backgroundColor, '#141d1d');

    // Manual todChoice still overrides server world override
    const manualChoiceWins = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [LAST_WORLD_ID_STORAGE_KEY]: 'w_midnight',
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: JSON.stringify({
          worldId: 'w_midnight',
          tod: 'night',
        }),
        [TOD_STORAGE_KEY]: 'morning',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_NIGHT,
    );
    assert.equal(manualChoiceWins.el.dataset.tod, 'morning');
    assert.equal(manualChoiceWins.el.dataset.themeMode, 'light');

    // Logged-out (no cached theme) or malformed override JSON safely falls back to clock
    const loggedOutStale = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: null,
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: JSON.stringify({
          worldId: 'w_midnight',
          tod: 'night',
        }),
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(loggedOutStale.el.dataset.themeMode, undefined);

    const malformedOverride = runPreHydration(
      {
        [WORLD_THEME_STORAGE_KEY]: 'warm_paper',
        [LAST_WORLD_ID_STORAGE_KEY]: 'w_midnight',
        [LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY]: '{not-json',
        [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
      },
      SHANGHAI_DAY,
    );
    assert.equal(malformedOverride.el.dataset.tod, 'afternoon');
    assert.equal(malformedOverride.el.dataset.themeMode, 'light');
  }
});

test('world-themes.css adheres to dark-mode Web Guidance, zero daytime warm_paper pollution, and WCAG AA contrast', () => {
  const rawCss = fs.readFileSync(WORLD_THEMES_CSS_PATH, 'utf8');
  const css = stripCssComments(rawCss);

  // 1) Never use color-mix(in oklch, ...)
  assert.doesNotMatch(
    css,
    /color-mix\(\s*in\s+oklch/i,
    'world-themes.css must not use color-mix(in oklch, ...) for color mixing',
  );

  // 2) Never transition scrollbar-color, and never emit empty :is() selectors
  assert.doesNotMatch(
    css,
    /transition[^;{}]*scrollbar-color/i,
    'world-themes.css must never apply CSS transition to scrollbar-color',
  );
  assert.doesNotMatch(
    css,
    /:is\(\s*\)/,
    'world-themes.css must not contain empty :is() selectors',
  );

  // 3) Root dark selector syncs color-scheme, accent-color, and scrollbar-color
  assert.match(css, /color-scheme:\s*dark\s*;/);
  assert.match(css, /accent-color:\s*var\(--w-accent\)\s*;/);
  assert.match(css, /scrollbar-color:\s*var\(--w-scrollbar-thumb\)\s+var\(--w-scrollbar-track\)\s*;/);

  // 4) ZERO daytime warm_paper rules: every warm_paper selector must be qualified by [data-theme-mode="dark"]
  assert.doesNotMatch(
    css,
    /data-world-theme="warm_paper"\](?!\[data-theme-mode="dark"\])/,
    'world-themes.css must never target daytime warm_paper without [data-theme-mode="dark"]',
  );
  assert.doesNotMatch(
    css,
    /\.tide-confirm-dialog[\s\S]{0,220}#fffdf9/i,
    'Native modal dialogs must no longer be locked to #fffdf9 light surface under dark themes',
  );
  assert.match(
    css,
    /:is\(\.tide-confirm-dialog,\s*\.tide-sheet-dialog\)\s*\{[\s\S]*?color-scheme:\s*dark;[\s\S]*?background-color:\s*var\(--w-surface\);[\s\S]*?color:\s*var\(--w-ink\);/,
  );

  // 5) Specificity & cascade order checks for ink_wash night, warm_paper night, and app chrome lock
  const inkWashLightIdx = css.indexOf('html[data-world-theme="ink_wash"] {');
  const inkWashDarkIdx = css.indexOf('html[data-world-theme="ink_wash"][data-theme-mode="dark"] {');
  assert.ok(inkWashLightIdx !== -1 && inkWashDarkIdx !== -1, 'Both daytime and moonlit ink_wash token blocks must exist');
  assert.ok(
    inkWashDarkIdx > inkWashLightIdx,
    'html[data-world-theme="ink_wash"][data-theme-mode="dark"] must appear after daytime ink_wash block',
  );
  assert.match(
    css,
    /:is\(aside\.app-desktop-sidebar,\s*header\.app-mobile-header,\s*nav\.app-mobile-bottom-nav\)\s*\{[\s\S]*?background-color:\s*var\(--w-surface\);/,
    'Dark mode must lock app chrome bars (sidebar, mobile header, mobile bottom nav) to --w-surface above bg-white/95',
  );
  assert.match(
    css,
    /html\[data-world-theme="ink_wash"\]:not\(\[data-theme-mode="dark"\]\)\s+\.world-brand-badge/,
    'ink_wash daytime brand badge polish must not override moonlit night mode',
  );

  // 6) Every [class~="..."] utility override block must be strictly scoped to dark themes (never warm_paper/ink_wash)
  const ruleMatches = css.matchAll(/([^{}@]+)\{[^{}]*\}/g);
  let utilityRuleCount = 0;
  for (const m of ruleMatches) {
    const selector = m[1].trim();
    if (!selector.includes('[class~="')) continue;
    utilityRuleCount += 1;
    assert.ok(
      selector.includes('[data-theme-mode="dark"]') &&
        selector.includes('[data-world-theme="cyber_neon"]') &&
        selector.includes('[data-world-theme="starry_academy"]') &&
        selector.includes('[data-world-theme="gothic_crimson"]'),
      `Utility override rule must be strictly scoped to dark themes, got: ${selector.slice(0, 140)}`,
    );
    assert.ok(
      !selector.includes('ink_wash') && !selector.includes('warm_paper'),
      `Utility override rule must never match light themes, got: ${selector.slice(0, 140)}`,
    );
  }
  assert.ok(utilityRuleCount >= 30, `Expected comprehensive dark utility rules, found ${utilityRuleCount}`);

  // 7) Verify key high-frequency surfaces, forms, custom cards, and forced-colors are covered
  for (const requiredToken of [
    '[class~="bg-white"]',
    '[class~="bg-white/95"]',
    '[class~="bg-white/90"]',
    '[class~="bg-[#FAF7F2]"]',
    '[class~="bg-[#FFFDFA]"]',
    '[class~="bg-[#FCFBF8]"]',
    '[class~="bg-[#EFE9DF]"]',
    '[class~="bg-[#FCEEE8]"]',
    '[class~="bg-[#ECF4EE]"]',
    '[class~="bg-[#FDF0EF]"]',
    '[class~="bg-[#FDF5F4]"]',
    '[class~="bg-[#FEF3E6]"]',
    '[class~="bg-[#EEF2F7]"]',
    '[class~="text-[#2C2520]"]',
    '[class~="text-[#6E6259]"]',
    '[class~="text-[#C86D4E]"]',
    '[class~="border-[#E8E0D5]"]',
    '[class~="divide-[#EFE8DC]"]',
    '[class~="placeholder:text-[#8A7D72]"]',
    '.tv-share-card',
    '.phone-transit-banner',
    '@media (forced-colors: active)',
  ]) {
    assert.ok(
      css.includes(requiredToken),
      `world-themes.css must cover ${requiredToken} in dark themes`,
    );
  }

  // 8) Verify all 5 dark token blocks (3 dark skins + warm_paper night + ink_wash night) satisfy WCAG AA contrast
  const requiredVars = [
    '--w-bg',
    '--w-surface',
    '--w-card',
    '--w-card-subtle',
    '--w-card-hover',
    '--w-input-bg',
    '--w-input-border',
    '--w-ink',
    '--w-ink-soft',
    '--w-ink-muted',
    '--w-divider',
    '--w-accent',
    '--w-accent-btn-bg',
    '--w-accent-btn-hover',
    '--w-accent-btn-ink',
    '--w-success-bg',
    '--w-success-border',
    '--w-success-ink',
    '--w-danger-bg',
    '--w-danger-border',
    '--w-danger-ink',
    '--w-warning-bg',
    '--w-warning-border',
    '--w-warning-ink',
    '--w-info-bg',
    '--w-info-border',
    '--w-info-ink',
    '--w-purple-bg',
    '--w-purple-border',
    '--w-purple-ink',
  ];

  const darkSelectors = [
    'html[data-world-theme="warm_paper"][data-theme-mode="dark"]',
    'html[data-world-theme="ink_wash"][data-theme-mode="dark"]',
    'html[data-world-theme="cyber_neon"]',
    'html[data-world-theme="starry_academy"]',
    'html[data-world-theme="gothic_crimson"]',
  ];

  for (const selector of darkSelectors) {
    const vars = extractSelectorBlockVars(css, selector);
    for (const token of requiredVars) {
      assert.ok(vars[token], `${selector} must define ${token}`);
    }

    // Text contrast >= 4.5:1 (WCAG AA)
    const aaTextPairs: Array<[string, string, string]> = [
      ['ink on bg', vars['--w-ink'], vars['--w-bg']],
      ['ink on card', vars['--w-ink'], vars['--w-card']],
      ['ink on card-subtle', vars['--w-ink'], vars['--w-card-subtle']],
      ['ink on input-bg', vars['--w-ink'], vars['--w-input-bg']],
      ['ink-soft on card', vars['--w-ink-soft'], vars['--w-card']],
      ['ink-soft on card-subtle', vars['--w-ink-soft'], vars['--w-card-subtle']],
      ['ink-muted on card', vars['--w-ink-muted'], vars['--w-card']],
      ['ink-muted on card-hover', vars['--w-ink-muted'], vars['--w-card-hover']],
      ['ink-muted on input-bg', vars['--w-ink-muted'], vars['--w-input-bg']],
      ['accent on card', vars['--w-accent'], vars['--w-card']],
      ['accent on card-subtle', vars['--w-accent'], vars['--w-card-subtle']],
      ['accent-btn-ink on accent-btn-bg', vars['--w-accent-btn-ink'], vars['--w-accent-btn-bg']],
      ['accent-btn-ink on accent-btn-hover', vars['--w-accent-btn-ink'], vars['--w-accent-btn-hover']],
      ['success-ink on success-bg', vars['--w-success-ink'], vars['--w-success-bg']],
      ['danger-ink on danger-bg', vars['--w-danger-ink'], vars['--w-danger-bg']],
      ['warning-ink on warning-bg', vars['--w-warning-ink'], vars['--w-warning-bg']],
      ['info-ink on info-bg', vars['--w-info-ink'], vars['--w-info-bg']],
      ['purple-ink on purple-bg', vars['--w-purple-ink'], vars['--w-purple-bg']],
    ];
    for (const [label, fg, bg] of aaTextPairs) {
      const ratio = contrastRatio(fg, bg);
      assert.ok(
        ratio >= 4.5,
        `${selector} ${label} (${fg} on ${bg}) contrast ${ratio.toFixed(2)}:1 < 4.5:1`,
      );
    }

    // Input/control border contrast >= 3.0:1 (WCAG non-text UI boundary)
    for (const [label, fg, bg] of [
      ['input-border on card', vars['--w-input-border'], vars['--w-card']],
      ['input-border on input-bg', vars['--w-input-border'], vars['--w-input-bg']],
    ] as Array<[string, string, string]>) {
      const ratio = contrastRatio(fg, bg);
      assert.ok(
        ratio >= 3.0,
        `${selector} ${label} (${fg} on ${bg}) contrast ${ratio.toFixed(2)}:1 < 3.0:1`,
      );
    }
  }
});

test('ProviderModelList toolbar button group uses responsive sm:ml-auto alignment instead of bare ml-auto', () => {
  const source = fs.readFileSync(PROVIDER_MODEL_LIST_PATH, 'utf8');

  assert.doesNotMatch(
    source,
    /(?<![a-z0-9:-])ml-auto\b/,
    'ProviderModelList.tsx must not use un-prefixed ml-auto (causes right-floating misalignment on mobile wrap)',
  );

  assert.match(
    source,
    /className="w-full sm:w-auto sm:ml-auto flex flex-wrap items-center gap-2"/,
    'Toolbar button group must wrap flush-left on mobile (w-full) and right-align on sm+ (sm:w-auto sm:ml-auto)',
  );
});

test('extractWorldTodOverride and per-world override storage helpers isolate worlds and handle invalid inputs safely', () => {
  assert.equal(extractWorldTodOverride(null), null);
  assert.equal(extractWorldTodOverride(undefined), null);
  assert.equal(extractWorldTodOverride({}), null);
  assert.equal(extractWorldTodOverride({ map_config: { time_of_day_override: null } }), null);
  assert.equal(extractWorldTodOverride({ map_config: { time_of_day_override: 'invalid' } }), null);
  assert.equal(extractWorldTodOverride({ map_config: { time_of_day_override: 'night' } }), 'night');
  assert.equal(extractWorldTodOverride({ map_config: { time_of_day_override: 'dusk' } }), 'dusk');

  const prevWindow = (globalThis as { window?: unknown }).window;
  const { store, storage } = createFakeStorage();
  (globalThis as { window?: unknown }).window = { localStorage: storage };
  try {
    assert.equal(readStoredWorldId(), null);
    assert.equal(readStoredWorldTodOverride(), null);

    writeStoredWorldTodOverride('w_night', 'night');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_night', tod: 'night' }),
    );
    assert.equal(readStoredWorldTodOverride(), 'night');
    assert.equal(readStoredWorldTodOverride('w_night'), 'night');
    assert.equal(readStoredWorldTodOverride('w_other'), null);

    // Clearing via null tod or clearStoredWorldTodOverride removes the key cleanly
    writeStoredWorldTodOverride('w_night', null);
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);

    writeStoredWorldTodOverride('w_dusk', 'dusk');
    clearStoredWorldTodOverride();
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);

    // Malformed payloads are ignored safely
    for (const bad of ['not-json', '[]', '{"worldId":"","tod":"night"}', '{"worldId":"w1","tod":"midnight"}']) {
      store.set(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY, bad);
      assert.equal(readStoredWorldTodOverride(), null);
    }
  } finally {
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});

test('P2-09: WorldSettingsPanel and all production UI components never bypass appStore to call applyWorldThemeToDocument directly', () => {
  const walkTsx = (dir: string, acc: string[] = []): string[] => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === '__tests__') continue;
        walkTsx(full, acc);
      } else if (entry.isFile() && /\.(?:ts|tsx)$/.test(entry.name) && !entry.name.endsWith('.test.ts')) {
        acc.push(full);
      }
    }
    return acc;
  };

  const srcRoot = path.join(FRONTEND_ROOT, 'src');
  const callers: string[] = [];
  for (const file of walkTsx(srcRoot)) {
    const content = fs.readFileSync(file, 'utf8');
    if (/\bapplyWorldThemeToDocument\s*\(/.test(content)) {
      callers.push(path.relative(srcRoot, file).replace(/\\/g, '/'));
    }
  }
  assert.deepEqual(
    callers.sort(),
    ['lib/worldThemes.ts', 'stores/appStore.ts'],
    `Only appStore.ts (and worldThemes.ts definition) may call applyWorldThemeToDocument, found: ${callers.join(', ')}`,
  );

  const worldSettingsSrc = fs.readFileSync(
    path.join(srcRoot, 'components', 'settings', 'WorldSettingsPanel.tsx'),
    'utf8',
  );
  assert.doesNotMatch(
    worldSettingsSrc,
    /\bapplyWorldThemeToDocument\b/,
    'WorldSettingsPanel.tsx must not import or call applyWorldThemeToDocument directly',
  );
});

test('P2-08: appStore atomically syncs map_config.time_of_day_override across loadBootstrap, setActiveWorld, handleWorldSwitched, loadWorlds, WS world.switched, setMapTodOverride, and logout', async () => {
  const prevWindow = (globalThis as { window?: unknown }).window;
  const prevDocument = (globalThis as { document?: unknown }).document;
  const prevFetch = globalThis.fetch;

  const fakeDoc = createFakeMetaDocument({
    'color-scheme': 'light dark',
    'theme-color': '#faf7f2',
  });
  const { store, storage } = createFakeStorage({
    [TOD_STORAGE_KEY]: 'auto',
    [NIGHT_UI_FOLLOW_STORAGE_KEY]: '1',
    [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
  });

  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = {
    localStorage: storage,
    location: { origin: 'http://127.0.0.1:8410', protocol: 'http:', host: '127.0.0.1:8410' },
    addEventListener: () => {},
    removeEventListener: () => {},
  };

  const makeWorld = (
    id: string,
    name: string,
    themeKey: 'warm_paper' | 'ink_wash',
    todOverride: 'morning' | 'afternoon' | 'dusk' | 'night' | null,
  ) => ({
    id,
    name,
    badge_char: name[0],
    subtitle: '',
    genre_style: 'slice_of_life',
    theme_key: themeKey,
    visual_style_prompt: '',
    map_config: {
      bg_asset_id: null,
      bg_image_url: null,
      bg_night_asset_id: null,
      bg_night_image_url: null,
      time_of_day_override: todOverride,
      day_prompt: '',
      night_prompt: '',
    },
    default_spawn_room_id: 'living',
    user_bedroom_room_id: 'bed',
    home_place_id: 'home',
    is_builtin: id === 'tide_town',
    is_active: true,
  });

  let mockWorldsPayload = {
    active_world_id: 'w_night',
    worlds: [
      makeWorld('w_night', '永夜海岸', 'warm_paper', 'night'),
      makeWorld('w_day', '晴日小镇', 'warm_paper', null),
      makeWorld('w_dusk', '黄昏山谷', 'ink_wash', 'dusk'),
    ],
  };

  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    const jsonResp = (data: unknown) =>
      new Response(JSON.stringify(data), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    if (url.includes('/api/system/config')) {
      return jsonResp({ system_timezone: 'Asia/Shanghai', user_room_id: 'living' });
    }
    if (url.includes('/api/places')) {
      return jsonResp({ places: [], user_room_id: 'living' });
    }
    if (url.includes('/api/characters')) {
      return jsonResp({ characters: [] });
    }
    if (url.includes('/api/worlds')) {
      return jsonResp(mockWorldsPayload);
    }
    if (url.includes('/api/phone/summaries')) {
      return jsonResp({ summaries: [], total_unread: 0 });
    }
    if (url.includes('/api/auth/logout')) {
      return jsonResp({ ok: true });
    }
    return jsonResp({});
  }) as typeof fetch;

  try {
    const { useAppStore } = await import('../../stores/appStore.ts');
    const { townWs } = await import('../ws.ts');

    // Reset store cleanly to authenticated pre-bootstrap state
    useAppStore.setState({
      authStatus: 'authenticated',
      bootstrapLoaded: false,
      bootstrapLoading: false,
      activeWorld: null,
      worlds: [],
      todChoice: 'auto',
      mapTodOverride: null,
      nightUiFollowEnabled: true,
    });

    // 1) loadBootstrap atomically derives mapTodOverride="night" from activeWorld.map_config.time_of_day_override
    await useAppStore.getState().loadBootstrap(true);
    assert.equal(useAppStore.getState().activeWorld?.id, 'w_night');
    assert.equal(useAppStore.getState().mapTodOverride, 'night');
    assert.equal(useAppStore.getState().effectiveTod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(store.get(LAST_WORLD_ID_STORAGE_KEY), 'w_night');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_night', tod: 'night' }),
    );

    // 2) setActiveWorld switching to a world with time_of_day_override="morning" atomically updates override & storage
    const morningWorld = makeWorld('w_morning', '晨光港口', 'warm_paper', 'morning');
    useAppStore.getState().setActiveWorld(morningWorld);
    assert.equal(useAppStore.getState().mapTodOverride, 'morning');
    assert.equal(useAppStore.getState().effectiveTod, 'morning');
    assert.equal(fakeDoc.documentElement.dataset.tod, 'morning');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_morning', tod: 'morning' }),
    );

    // 3) setActiveWorld switching to a world with null override clears mapTodOverride & storage key
    const normalWorld = makeWorld('w_day', '晴日小镇', 'warm_paper', null);
    useAppStore.getState().setActiveWorld(normalWorld);
    assert.equal(useAppStore.getState().mapTodOverride, null);
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);

    // 4) handleWorldSwitched atomically derives override from target world
    const duskWorld = makeWorld('w_dusk', '黄昏山谷', 'ink_wash', 'dusk');
    useAppStore.getState().handleWorldSwitched({ world: duskWorld, userRoomId: 'living' });
    assert.equal(useAppStore.getState().activeWorld?.id, 'w_dusk');
    assert.equal(useAppStore.getState().mapTodOverride, 'dusk');
    assert.equal(useAppStore.getState().effectiveTod, 'dusk');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'dusk' }),
    );

    // 5) WS world.switched with top-level map_config (backend payload shape) atomically applies override
    const wsListeners = (
      townWs as unknown as { listeners: Set<(msg: Record<string, unknown>) => void> }
    ).listeners;
    for (const listener of wsListeners) {
      listener({
        type: 'world.switched',
        world_id: 'w_night',
        world: {
          id: 'w_night',
          name: '永夜海岸',
          badge_char: '永',
          subtitle: '',
          theme_key: 'warm_paper',
          genre_style: 'slice_of_life',
          visual_style_prompt: '',
          is_builtin: false,
        },
        map_config: { time_of_day_override: 'night' },
        user_room_id: 'living',
      });
    }
    assert.equal(useAppStore.getState().activeWorld?.id, 'w_night');
    assert.equal(useAppStore.getState().mapTodOverride, 'night');
    assert.equal(useAppStore.getState().effectiveTod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_night', tod: 'night' }),
    );

    // 6) loadWorlds discovering a new active world (or updated override) syncs mapTodOverride & storage
    mockWorldsPayload = {
      active_world_id: 'w_dusk',
      worlds: [
        makeWorld('w_night', '永夜海岸', 'warm_paper', 'night'),
        makeWorld('w_dusk', '黄昏山谷', 'ink_wash', 'dusk'),
      ],
    };
    await useAppStore.getState().loadWorlds();
    assert.equal(useAppStore.getState().activeWorld?.id, 'w_dusk');
    assert.equal(useAppStore.getState().mapTodOverride, 'dusk');
    assert.equal(useAppStore.getState().effectiveTod, 'dusk');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'dusk' }),
    );

    // 7) setMapTodOverride (TownMapPage path) syncs activeWorld.map_config and persists per-world override
    useAppStore.getState().setMapTodOverride('night');
    assert.equal(useAppStore.getState().mapTodOverride, 'night');
    assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'night' }),
    );

    // 8) logout clears mapTodOverride and all cached world storage keys
    await useAppStore.getState().logout();
    assert.equal(useAppStore.getState().activeWorld, null);
    assert.equal(useAppStore.getState().mapTodOverride, null);
    assert.equal(store.has(WORLD_THEME_STORAGE_KEY), false);
    assert.equal(store.has(LAST_WORLD_ID_STORAGE_KEY), false);
    assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);
  } finally {
    globalThis.fetch = prevFetch;
    if (prevDocument === undefined) {
      delete (globalThis as { document?: unknown }).document;
    } else {
      (globalThis as { document?: unknown }).document = prevDocument;
    }
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});

test('P2-R2-05: delayed loadWorlds/loadBootstrap HTTP responses cannot regress same-world time_of_day_override after local or WS updates, while still adopting cross-world switches', async () => {
  const prevWindow = (globalThis as { window?: unknown }).window;
  const prevDocument = (globalThis as { document?: unknown }).document;
  const prevFetch = globalThis.fetch;

  const fakeDoc = createFakeMetaDocument({
    'color-scheme': 'light dark',
    'theme-color': '#faf7f2',
  });
  const { store, storage } = createFakeStorage({
    [TOD_STORAGE_KEY]: 'auto',
    [NIGHT_UI_FOLLOW_STORAGE_KEY]: '1',
    [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
  });

  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = {
    localStorage: storage,
    location: { origin: 'http://127.0.0.1:8410', protocol: 'http:', host: '127.0.0.1:8410' },
    addEventListener: () => {},
    removeEventListener: () => {},
  };

  const makeWorld = (
    id: string,
    name: string,
    themeKey: 'warm_paper' | 'ink_wash',
    todOverride: 'morning' | 'afternoon' | 'dusk' | 'night' | null,
    isActive = false,
  ) => ({
    id,
    name,
    badge_char: name[0],
    subtitle: '',
    genre_style: 'slice_of_life',
    theme_key: themeKey,
    visual_style_prompt: '',
    map_config: {
      bg_asset_id: null,
      bg_image_url: null,
      bg_night_asset_id: null,
      bg_night_image_url: null,
      time_of_day_override: todOverride,
      day_prompt: '',
      night_prompt: '',
    },
    default_spawn_room_id: 'living',
    user_bedroom_room_id: 'bed',
    home_place_id: 'home',
    is_builtin: id === 'tide_town',
    is_active: isActive,
  });

  const jsonResp = (data: unknown) =>
    new Response(JSON.stringify(data), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });

  const createDeferred = <T,>() => {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((res) => {
      resolve = res;
    });
    return { promise, resolve };
  };

  let worldsFetchHandler: () => Promise<Response> = async () =>
    jsonResp({ active_world_id: 'w_dusk', worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)] });

  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes('/api/worlds')) {
      return worldsFetchHandler();
    }
    if (url.includes('/api/system/config')) {
      return jsonResp({ system_timezone: 'Asia/Shanghai', user_room_id: 'living' });
    }
    if (url.includes('/api/places')) {
      return jsonResp({ places: [], user_room_id: 'living' });
    }
    if (url.includes('/api/characters')) {
      return jsonResp({ characters: [] });
    }
    if (url.includes('/api/phone/summaries')) {
      return jsonResp({ summaries: [], total_unread: 0 });
    }
    if (url.includes('/api/auth/logout')) {
      return jsonResp({ ok: true });
    }
    return jsonResp({});
  }) as typeof fetch;

  try {
    const { useAppStore } = await import('../../stores/appStore.ts');
    const { townWs } = await import('../ws.ts');
    const wsListeners = (
      townWs as unknown as { listeners: Set<(msg: Record<string, unknown>) => void> }
    ).listeners;
    const emitWs = (msg: Record<string, unknown>) => {
      for (const listener of wsListeners) {
        listener(msg);
      }
    };

    const initialDuskWorld = makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true);
    const otherNightWorld = makeWorld('w_night', '永夜海岸', 'warm_paper', 'night', false);

    useAppStore.setState({
      authStatus: 'authenticated',
      bootstrapLoaded: true,
      bootstrapLoading: false,
      activeWorld: initialDuskWorld,
      worlds: [initialDuskWorld, otherNightWorld],
      todChoice: 'auto',
      mapTodOverride: 'dusk',
      effectiveTod: 'dusk',
      nightUiFollowEnabled: true,
    });
    writeStoredWorldTodOverride('w_dusk', 'dusk');

    // 1) Delayed loadWorlds() carrying stale 'dusk' + in-flight setMapTodOverride('morning') -> must stay 'morning'
    {
      const staleWorlds = createDeferred<Response>();
      worldsFetchHandler = () => staleWorlds.promise;

      const loadPromise = useAppStore.getState().loadWorlds();
      useAppStore.getState().setMapTodOverride('morning');

      assert.equal(useAppStore.getState().mapTodOverride, 'morning');
      assert.equal(useAppStore.getState().effectiveTod, 'morning');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
      );

      staleWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [
            makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true),
            makeWorld('w_night', '永夜海岸', 'warm_paper', 'night', false),
          ],
        }),
      );
      await loadPromise;

      assert.equal(useAppStore.getState().activeWorld?.id, 'w_dusk');
      assert.equal(useAppStore.getState().mapTodOverride, 'morning');
      assert.equal(useAppStore.getState().effectiveTod, 'morning');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
      assert.equal(
        useAppStore.getState().worlds.find((w) => w.id === 'w_dusk')?.map_config?.time_of_day_override,
        'morning',
      );
      assert.equal(
        useAppStore.getState().worlds.find((w) => w.id === 'w_night')?.map_config?.time_of_day_override,
        'night',
      );
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'morning');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    }

    // 2) Delayed loadWorlds() carrying stale 'dusk' + in-flight WS map.updated('night') -> must stay 'night'
    {
      const staleWorlds = createDeferred<Response>();
      worldsFetchHandler = () => staleWorlds.promise;

      const loadPromise = useAppStore.getState().loadWorlds();
      emitWs({
        type: 'map.updated',
        world_id: 'w_dusk',
        map_config: { time_of_day_override: 'night' },
      });

      staleWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)],
        }),
      );
      await loadPromise;

      assert.equal(useAppStore.getState().mapTodOverride, 'night');
      assert.equal(useAppStore.getState().effectiveTod, 'night');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'night' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    }

    // 3) Delayed loadWorlds() carrying stale 'dusk' + in-flight setMapTodOverride(null) -> stays cleared (null)
    {
      const staleWorlds = createDeferred<Response>();
      worldsFetchHandler = () => staleWorlds.promise;

      const loadPromise = useAppStore.getState().loadWorlds();
      useAppStore.getState().setMapTodOverride(null);

      staleWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)],
        }),
      );
      await loadPromise;

      assert.equal(useAppStore.getState().mapTodOverride, null);
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, null);
      assert.equal(
        useAppStore.getState().worlds.find((w) => w.id === 'w_dusk')?.map_config?.time_of_day_override,
        null,
      );
      assert.equal(store.has(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY), false);
    }

    // 4) Delayed loadWorlds() carrying stale 'dusk' + in-flight WS world.updated('morning') -> stays 'morning'
    {
      const staleWorlds = createDeferred<Response>();
      let callIndex = 0;
      worldsFetchHandler = () => {
        callIndex += 1;
        if (callIndex === 1) return staleWorlds.promise;
        return Promise.resolve(
          jsonResp({
            active_world_id: 'w_dusk',
            worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'morning', true)],
          }),
        );
      };

      const staleLoadPromise = useAppStore.getState().loadWorlds();
      emitWs({
        type: 'world.updated',
        world_id: 'w_dusk',
        world: makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'morning', true),
      });

      staleWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)],
        }),
      );
      await staleLoadPromise;

      assert.equal(useAppStore.getState().mapTodOverride, 'morning');
      assert.equal(useAppStore.getState().effectiveTod, 'morning');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
      );
    }

    // 5) Delayed loadBootstrap(true) carrying stale 'dusk' + in-flight setMapTodOverride('morning') -> stays 'morning'
    {
      useAppStore.getState().setMapTodOverride('dusk');
      const staleBootstrapWorlds = createDeferred<Response>();
      worldsFetchHandler = () => staleBootstrapWorlds.promise;

      const bootstrapPromise = useAppStore.getState().loadBootstrap(true);
      useAppStore.getState().setMapTodOverride('morning');

      staleBootstrapWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)],
        }),
      );
      await bootstrapPromise;

      assert.equal(useAppStore.getState().activeWorld?.id, 'w_dusk');
      assert.equal(useAppStore.getState().mapTodOverride, 'morning');
      assert.equal(useAppStore.getState().effectiveTod, 'morning');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
      assert.equal(
        useAppStore.getState().worlds.find((w) => w.id === 'w_dusk')?.map_config?.time_of_day_override,
        'morning',
      );
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'morning');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    }

    // 6) Cold-boot loadBootstrap(true) (activeWorld=null) + in-flight WS map.updated('morning') for w_dusk -> stays 'morning'
    {
      useAppStore.setState({
        authStatus: 'authenticated',
        bootstrapLoaded: false,
        bootstrapLoading: false,
        activeWorld: null,
        worlds: [],
        mapTodOverride: null,
        todChoice: 'auto',
      });
      const staleColdBootstrapWorlds = createDeferred<Response>();
      worldsFetchHandler = () => staleColdBootstrapWorlds.promise;

      const coldBootstrapPromise = useAppStore.getState().loadBootstrap(true);
      emitWs({
        type: 'map.updated',
        world_id: 'w_dusk',
        map_config: { time_of_day_override: 'morning' },
      });

      staleColdBootstrapWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)],
        }),
      );
      await coldBootstrapPromise;

      assert.equal(useAppStore.getState().activeWorld?.id, 'w_dusk');
      assert.equal(useAppStore.getState().mapTodOverride, 'morning');
      assert.equal(useAppStore.getState().effectiveTod, 'morning');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
      );
    }

    // 7) Control: without any in-flight mutation, loadWorlds() normally applies updated same-world override from server
    {
      worldsFetchHandler = async () =>
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', true)],
        });
      await useAppStore.getState().loadWorlds();
      assert.equal(useAppStore.getState().mapTodOverride, 'dusk');
      assert.equal(useAppStore.getState().effectiveTod, 'dusk');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'dusk');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'dusk' }),
      );
    }

    // 8) Cross-world switch discovered by loadWorlds() adopts the new world's override even if old world mutated in flight
    {
      const switchWorlds = createDeferred<Response>();
      worldsFetchHandler = () => switchWorlds.promise;

      const loadPromise = useAppStore.getState().loadWorlds();
      useAppStore.getState().setMapTodOverride('morning');
      assert.equal(useAppStore.getState().mapTodOverride, 'morning');

      switchWorlds.resolve(
        jsonResp({
          active_world_id: 'w_night',
          worlds: [
            makeWorld('w_dusk', '黄昏山谷', 'warm_paper', 'dusk', false),
            makeWorld('w_night', '永夜海岸', 'warm_paper', 'night', true),
          ],
        }),
      );
      await loadPromise;

      assert.equal(useAppStore.getState().activeWorld?.id, 'w_night');
      assert.equal(useAppStore.getState().mapTodOverride, 'night');
      assert.equal(useAppStore.getState().effectiveTod, 'night');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_night', tod: 'night' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    }

    await useAppStore.getState().logout();
  } finally {
    globalThis.fetch = prevFetch;
    if (prevDocument === undefined) {
      delete (globalThis as { document?: unknown }).document;
    } else {
      (globalThis as { document?: unknown }).document = prevDocument;
    }
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});

test('P2-R3-01 (A): TownMapPage / commitHttpMapTodOverride preserves newer WS map.updated override against delayed HTTP snapshot and rejects cross-world stale commits', async () => {
  // Static wiring contract: TownMapPage.tsx must never call setMapTodOverride directly on HTTP responses
  const townMapSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src', 'pages', 'TownMapPage.tsx'),
    'utf8',
  );
  assert.doesNotMatch(
    townMapSrc,
    /\bsetMapTodOverride\s*\(/,
    'TownMapPage.tsx must not bypass ordered HTTP commit via direct setMapTodOverride(...)',
  );
  assert.match(
    townMapSrc,
    /\bbeginTodOverrideRead\s*\(/,
    'TownMapPage.tsx must acquire an ordered read token via beginTodOverrideRead() before HTTP fetches',
  );
  assert.match(
    townMapSrc,
    /\bcommitHttpMapTodOverride\s*\(/,
    'TownMapPage.tsx must commit HTTP map_config.time_of_day_override via commitHttpMapTodOverride(...)',
  );

  const prevWindow = (globalThis as { window?: unknown }).window;
  const prevDocument = (globalThis as { document?: unknown }).document;
  const prevFetch = globalThis.fetch;

  const fakeDoc = createFakeMetaDocument({
    'color-scheme': 'light dark',
    'theme-color': '#faf7f2',
  });
  const { store, storage } = createFakeStorage({
    [TOD_STORAGE_KEY]: 'auto',
    [NIGHT_UI_FOLLOW_STORAGE_KEY]: '1',
    [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
  });

  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = {
    localStorage: storage,
    location: { origin: 'http://127.0.0.1:8410', protocol: 'http:', host: '127.0.0.1:8410' },
    addEventListener: () => {},
    removeEventListener: () => {},
  };

  const makeWorld = (
    id: string,
    name: string,
    todOverride: 'morning' | 'afternoon' | 'dusk' | 'night' | null,
    isActive = false,
  ) => ({
    id,
    name,
    badge_char: name[0],
    subtitle: '',
    genre_style: 'slice_of_life',
    theme_key: 'warm_paper' as const,
    visual_style_prompt: '',
    map_config: {
      bg_asset_id: null,
      bg_image_url: null,
      bg_night_asset_id: null,
      bg_night_image_url: null,
      time_of_day_override: todOverride,
      day_prompt: '',
      night_prompt: '',
    },
    default_spawn_room_id: 'living',
    user_bedroom_room_id: 'bed',
    home_place_id: 'home',
    is_builtin: false,
    is_active: isActive,
  });

  const jsonResp = (data: unknown) =>
    new Response(JSON.stringify(data), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });

  globalThis.fetch = (async () => jsonResp({ ok: true })) as typeof fetch;

  try {
    const { useAppStore } = await import('../../stores/appStore.ts');
    const { townWs } = await import('../ws.ts');
    const wsListeners = (
      townWs as unknown as { listeners: Set<(msg: Record<string, unknown>) => void> }
    ).listeners;
    const emitWs = (msg: Record<string, unknown>) => {
      for (const listener of wsListeners) {
        listener(msg);
      }
    };

    const duskWorld = makeWorld('w_dusk', '黄昏山谷', 'dusk', true);
    const nightWorld = makeWorld('w_night', '永夜海岸', 'night', false);

    useAppStore.setState({
      authStatus: 'authenticated',
      bootstrapLoaded: true,
      bootstrapLoading: false,
      activeWorld: duskWorld,
      worlds: [duskWorld, nightWorld],
      todChoice: 'auto',
      mapTodOverride: 'dusk',
      effectiveTod: 'dusk',
      nightUiFollowEnabled: true,
    });
    writeStoredWorldTodOverride('w_dusk', 'dusk');

    // 1) TownMapPage.fetchTownMap starts -> WS map.updated('morning') arrives -> stale HTTP 'dusk' arrives late
    const readToken = useAppStore.getState().beginTodOverrideRead();

    emitWs({
      type: 'map.updated',
      world_id: 'w_dusk',
      map_config: { time_of_day_override: 'morning' },
    });

    const revAfterWs = useAppStore.getState().todOverrideMutationRev;
    assert.equal(useAppStore.getState().mapTodOverride, 'morning');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
    );

    const adopted = useAppStore.getState().commitHttpMapTodOverride('dusk', {
      ...readToken,
      worldId: 'w_dusk',
    });

    assert.equal(adopted, 'morning');
    assert.equal(useAppStore.getState().mapTodOverride, 'morning');
    assert.equal(useAppStore.getState().effectiveTod, 'morning');
    assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
    assert.equal(
      useAppStore.getState().worlds.find((w) => w.id === 'w_dusk')?.map_config?.time_of_day_override,
      'morning',
    );
    assert.equal(
      useAppStore.getState().todOverrideMutationRev,
      revAfterWs,
      'Rejected stale HTTP response must NOT increment todOverrideMutationRev',
    );
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
    );
    assert.equal(fakeDoc.documentElement.dataset.tod, 'morning');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');

    // 2) Normal up-to-date commitHttpMapTodOverride adopts value without bumping todOverrideMutationRev
    const freshToken = useAppStore.getState().beginTodOverrideRead();
    const adoptedNight = useAppStore.getState().commitHttpMapTodOverride('night', {
      ...freshToken,
      worldId: 'w_dusk',
    });
    assert.equal(adoptedNight, 'night');
    assert.equal(useAppStore.getState().mapTodOverride, 'night');
    assert.equal(useAppStore.getState().effectiveTod, 'night');
    assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
    assert.equal(useAppStore.getState().todOverrideMutationRev, revAfterWs);
    assert.equal(useAppStore.getState().lastCommittedTodHttpSeq, freshToken.requestSeq);
    assert.equal(useAppStore.getState().lastCommittedTodHttpWorldId, 'w_dusk');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'night' }),
    );
    assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');

    // 3) Cross-world switch during in-flight HTTP read rejects stale previous-world response
    const preSwitchToken = useAppStore.getState().beginTodOverrideRead();
    useAppStore.getState().handleWorldSwitched({
      world: makeWorld('w_night', '永夜海岸', 'night', true),
      userRoomId: 'living',
    });
    const afterSwitchAdopted = useAppStore.getState().commitHttpMapTodOverride('morning', {
      ...preSwitchToken,
      worldId: 'w_dusk',
    });
    assert.equal(afterSwitchAdopted, 'night');
    assert.equal(useAppStore.getState().activeWorld?.id, 'w_night');
    assert.equal(useAppStore.getState().mapTodOverride, 'night');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_night', tod: 'night' }),
    );

    // 4) Cold-boot fetchTownMap (activeWorld=null) + in-flight WS map.updated('morning') hydrates world while keeping 'morning'
    useAppStore.setState({
      authStatus: 'authenticated',
      activeWorld: null,
      worlds: [],
      mapTodOverride: null,
      effectiveTod: 'afternoon',
    });
    const coldToken = useAppStore.getState().beginTodOverrideRead();
    emitWs({
      type: 'map.updated',
      world_id: 'w_dusk',
      map_config: { time_of_day_override: 'morning' },
    });
    const coldAdopted = useAppStore.getState().commitHttpMapTodOverride('dusk', {
      ...coldToken,
      worldId: 'w_dusk',
      hydrateWorldIfEmpty: makeWorld('w_dusk', '黄昏山谷', 'dusk', true),
    });
    assert.equal(coldAdopted, 'morning');
    assert.equal(useAppStore.getState().activeWorld?.id, 'w_dusk');
    assert.equal(useAppStore.getState().mapTodOverride, 'morning');
    assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
    assert.equal(
      store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
      JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
    );

    await useAppStore.getState().logout();
  } finally {
    globalThis.fetch = prevFetch;
    if (prevDocument === undefined) {
      delete (globalThis as { document?: unknown }).document;
    } else {
      (globalThis as { document?: unknown }).document = prevDocument;
    }
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});

test('P2-R3-01 (B): overlapping same-world HTTP reads (loadWorlds / loadBootstrap / commitHttpMapTodOverride) returning out of order keep the newer request override', async () => {
  const prevWindow = (globalThis as { window?: unknown }).window;
  const prevDocument = (globalThis as { document?: unknown }).document;
  const prevFetch = globalThis.fetch;

  const fakeDoc = createFakeMetaDocument({
    'color-scheme': 'light dark',
    'theme-color': '#faf7f2',
  });
  const { store, storage } = createFakeStorage({
    [TOD_STORAGE_KEY]: 'auto',
    [NIGHT_UI_FOLLOW_STORAGE_KEY]: '1',
    [LAST_TZ_STORAGE_KEY]: 'Asia/Shanghai',
  });

  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = {
    localStorage: storage,
    location: { origin: 'http://127.0.0.1:8410', protocol: 'http:', host: '127.0.0.1:8410' },
    addEventListener: () => {},
    removeEventListener: () => {},
  };

  const makeWorld = (
    id: string,
    name: string,
    todOverride: 'morning' | 'afternoon' | 'dusk' | 'night' | null,
    isActive = false,
  ) => ({
    id,
    name,
    badge_char: name[0],
    subtitle: '',
    genre_style: 'slice_of_life',
    theme_key: 'warm_paper' as const,
    visual_style_prompt: '',
    map_config: {
      bg_asset_id: null,
      bg_image_url: null,
      bg_night_asset_id: null,
      bg_night_image_url: null,
      time_of_day_override: todOverride,
      day_prompt: '',
      night_prompt: '',
    },
    default_spawn_room_id: 'living',
    user_bedroom_room_id: 'bed',
    home_place_id: 'home',
    is_builtin: false,
    is_active: isActive,
  });

  const jsonResp = (data: unknown) =>
    new Response(JSON.stringify(data), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });

  const createDeferred = <T,>() => {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((res) => {
      resolve = res;
    });
    return { promise, resolve };
  };

  const worldsQueue: Array<Promise<Response>> = [];

  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes('/api/worlds')) {
      const next = worldsQueue.shift();
      if (next) return next;
      return jsonResp({
        active_world_id: 'w_dusk',
        worlds: [makeWorld('w_dusk', '黄昏山谷', 'dusk', true)],
      });
    }
    if (url.includes('/api/system/config')) {
      return jsonResp({ system_timezone: 'Asia/Shanghai', user_room_id: 'living' });
    }
    if (url.includes('/api/places')) {
      return jsonResp({ places: [], user_room_id: 'living' });
    }
    if (url.includes('/api/characters')) {
      return jsonResp({ characters: [] });
    }
    if (url.includes('/api/phone/summaries')) {
      return jsonResp({ summaries: [], total_unread: 0 });
    }
    if (url.includes('/api/auth/logout')) {
      return jsonResp({ ok: true });
    }
    return jsonResp({});
  }) as typeof fetch;

  try {
    const { useAppStore } = await import('../../stores/appStore.ts');

    const initialWorld = makeWorld('w_dusk', '黄昏山谷', 'afternoon', true);
    useAppStore.setState({
      authStatus: 'authenticated',
      bootstrapLoaded: true,
      bootstrapLoading: false,
      activeWorld: initialWorld,
      worlds: [initialWorld],
      todChoice: 'auto',
      mapTodOverride: 'afternoon',
      effectiveTod: 'afternoon',
      nightUiFollowEnabled: true,
    });
    writeStoredWorldTodOverride('w_dusk', 'afternoon');

    // 1) Two overlapping same-world loadWorlds() requests at identical todOverrideMutationRev:
    //    Req1 starts first (carries stale 'dusk'), Req2 starts second (carries newer 'night').
    //    Req2 finishes first, Req1 finishes second -> state & localStorage must remain 'night'!
    {
      const req1 = createDeferred<Response>();
      const req2 = createDeferred<Response>();
      worldsQueue.push(req1.promise, req2.promise);

      const revBefore = useAppStore.getState().todOverrideMutationRev;
      const p1 = useAppStore.getState().loadWorlds();
      const p2 = useAppStore.getState().loadWorlds();

      // Req2 returns first with newer 'night'
      req2.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'night', true)],
        }),
      );
      await p2;

      assert.equal(useAppStore.getState().mapTodOverride, 'night');
      assert.equal(useAppStore.getState().effectiveTod, 'night');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
      assert.equal(useAppStore.getState().todOverrideMutationRev, revBefore);
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'night' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');

      // Req1 returns second with older 'dusk' -> MUST NOT overwrite 'night'
      req1.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'dusk', true)],
        }),
      );
      await p1;

      assert.equal(useAppStore.getState().mapTodOverride, 'night');
      assert.equal(useAppStore.getState().effectiveTod, 'night');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
      assert.equal(
        useAppStore.getState().worlds.find((w) => w.id === 'w_dusk')?.map_config?.time_of_day_override,
        'night',
      );
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'night' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    }

    // 2) Overlapping TownMapPage HTTP read (Req1, older 'dusk') vs loadWorlds() (Req2, newer 'morning'):
    //    Req2 finishes first, Req1 finishes second -> 'morning' is preserved!
    {
      const req2 = createDeferred<Response>();
      worldsQueue.push(req2.promise);

      const townMapToken = useAppStore.getState().beginTodOverrideRead();
      const loadWorldsPromise = useAppStore.getState().loadWorlds();

      req2.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'morning', true)],
        }),
      );
      await loadWorldsPromise;

      assert.equal(useAppStore.getState().mapTodOverride, 'morning');

      const adopted = useAppStore.getState().commitHttpMapTodOverride('dusk', {
        ...townMapToken,
        worldId: 'w_dusk',
      });
      assert.equal(adopted, 'morning');
      assert.equal(useAppStore.getState().mapTodOverride, 'morning');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'morning');
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'morning' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'morning');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    }

    // 3) Overlapping loadBootstrap(true) (Req1, older 'dusk') vs TownMapPage HTTP read (Req2, newer 'night'):
    //    Req2 finishes first, Req1 finishes second -> 'night' is preserved!
    {
      const bootstrapWorlds = createDeferred<Response>();
      worldsQueue.push(bootstrapWorlds.promise);

      const bootstrapPromise = useAppStore.getState().loadBootstrap(true);
      const newerTownMapToken = useAppStore.getState().beginTodOverrideRead();

      const adopted = useAppStore.getState().commitHttpMapTodOverride('night', {
        ...newerTownMapToken,
        worldId: 'w_dusk',
      });
      assert.equal(adopted, 'night');
      assert.equal(useAppStore.getState().mapTodOverride, 'night');

      bootstrapWorlds.resolve(
        jsonResp({
          active_world_id: 'w_dusk',
          worlds: [makeWorld('w_dusk', '黄昏山谷', 'dusk', true)],
        }),
      );
      await bootstrapPromise;

      assert.equal(useAppStore.getState().mapTodOverride, 'night');
      assert.equal(useAppStore.getState().effectiveTod, 'night');
      assert.equal(useAppStore.getState().activeWorld?.map_config?.time_of_day_override, 'night');
      assert.equal(
        useAppStore.getState().worlds.find((w) => w.id === 'w_dusk')?.map_config?.time_of_day_override,
        'night',
      );
      assert.equal(
        store.get(LAST_WORLD_TOD_OVERRIDE_STORAGE_KEY),
        JSON.stringify({ worldId: 'w_dusk', tod: 'night' }),
      );
      assert.equal(fakeDoc.documentElement.dataset.tod, 'night');
      assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    }

    await useAppStore.getState().logout();
  } finally {
    globalThis.fetch = prevFetch;
    if (prevDocument === undefined) {
      delete (globalThis as { document?: unknown }).document;
    } else {
      (globalThis as { document?: unknown }).document = prevDocument;
    }
    if (prevWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  }
});
