import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import {
  WORLD_THEMES,
  WORLD_THEME_STORAGE_KEY,
  applyWorldThemeToDocument,
  resolveThemeSurfaceMode,
} from '../worldThemes.ts';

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

function extractThemeBlockVars(css: string, themeKey: string): Record<string, string> {
  const escaped = themeKey.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`html\\[data-world-theme="${escaped}"\\]\\s*\\{([\\s\\S]*?)\\}`, 'm');
  const match = css.match(re);
  assert.ok(match, `Missing root variable block for html[data-world-theme="${themeKey}"]`);
  const vars: Record<string, string> = {};
  for (const line of match[1].split('\n')) {
    const m = line.match(/^\s*(--[a-z0-9-]+)\s*:\s*([^;]+);/i);
    if (m) vars[m[1]] = m[2].trim();
  }
  return vars;
}

test('resolveThemeSurfaceMode maps all 5 world themes and invalid values accurately', () => {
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

  for (const invalid of [null, undefined, '', 'unknown_theme', 42, {}, []]) {
    assert.equal(
      resolveThemeSurfaceMode(invalid),
      'light',
      `Invalid theme key ${String(invalid)} must safely fall back to light`,
    );
  }
});

test('applyWorldThemeToDocument synchronizes worldTheme, themeMode, colorScheme, document.title, and localStorage cache', () => {
  const prevDocument = (globalThis as { document?: unknown }).document;
  const prevWindow = (globalThis as { window?: unknown }).window;
  const fakeDoc = {
    documentElement: {
      dataset: {} as Record<string, string>,
      style: { colorScheme: '' },
    },
    title: '',
  };
  const store = new Map<string, string>();
  const fakeStorage = {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, String(value));
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
  };

  (globalThis as { document?: unknown }).document = fakeDoc;
  (globalThis as { window?: unknown }).window = { localStorage: fakeStorage };
  try {
    applyWorldThemeToDocument({ name: '霓虹雨城', theme_key: 'cyber_neon' });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'cyber_neon');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'dark');
    assert.equal(fakeDoc.title, '霓虹雨城 · Tide Town');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'cyber_neon');

    applyWorldThemeToDocument({ name: '星轨学院', theme_key: 'starry_academy' });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'starry_academy');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'dark');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'starry_academy');

    applyWorldThemeToDocument({ name: '绯红古堡', theme_key: 'gothic_crimson' });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'gothic_crimson');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'dark');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'dark');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'gothic_crimson');

    applyWorldThemeToDocument({ name: '水墨清溪', theme_key: 'ink_wash' });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'ink_wash');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'light');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'ink_wash');

    // Invalid theme_key on a live world sanitizes to warm_paper in cache
    applyWorldThemeToDocument({ name: '未知主题世界', theme_key: 'malicious<script>' as never });
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'warm_paper');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(store.get(WORLD_THEME_STORAGE_KEY), 'warm_paper');

    // Logout (null) clears persisted theme cache and restores default light warm_paper
    applyWorldThemeToDocument(null);
    assert.equal(fakeDoc.documentElement.dataset.worldTheme, 'warm_paper');
    assert.equal(fakeDoc.documentElement.dataset.themeMode, 'light');
    assert.equal(fakeDoc.documentElement.style.colorScheme, 'light');
    assert.equal(fakeDoc.title, '潮汐小镇 · Tide Town');
    assert.equal(store.has(WORLD_THEME_STORAGE_KEY), false);

    // Storage exceptions (e.g. private browsing quota/security errors) never break theme application
    (globalThis as { window?: unknown }).window = {
      localStorage: {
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

test('frontend/index.html declares color-scheme metadata and runs safe pre-hydration FOUC guard script', () => {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  assert.match(
    html,
    /<meta\s+name="color-scheme"\s+content="light dark"\s*\/?>/i,
    'index.html <head> must declare <meta name="color-scheme" content="light dark" />',
  );

  // Never embed inline <style> inside index.html (breaks Vite 6 html-inline-proxy on Windows)
  assert.doesNotMatch(html, /<style[\s>]/i);

  // Extract inline pre-hydration script (non-module <script> in <head>)
  const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, 'index.html <head> must include synchronous pre-hydration theme script');
  const scriptBody = scriptMatch[1];
  assert.ok(
    scriptBody.includes(WORLD_THEME_STORAGE_KEY),
    'Pre-hydration script must read WORLD_THEME_STORAGE_KEY',
  );
  assert.doesNotMatch(
    scriptBody,
    /\b(innerHTML|outerHTML|eval|Function|document\.write)\b/,
    'Pre-hydration script must stay purely static without dynamic HTML/code execution',
  );

  const runPreHydration = (cachedValue: string | null, throwOnRead = false) => {
    const fakeDocument = {
      documentElement: {
        dataset: {} as Record<string, string>,
        style: { colorScheme: '', backgroundColor: '', color: '' },
      },
    };
    const fakeWindow = {
      localStorage: {
        getItem: (key: string) => {
          if (throwOnRead) throw new Error('blocked');
          return key === WORLD_THEME_STORAGE_KEY ? cachedValue : null;
        },
      },
    };
    vm.runInNewContext(scriptBody, { window: fakeWindow, document: fakeDocument });
    return fakeDocument.documentElement;
  };

  // Dark themes hydrate synchronously with matching pre-paint canvas colors before first paint
  const expectedDarkBg: Record<string, string> = {
    cyber_neon: '#0b1120',
    starry_academy: '#12152b',
    gothic_crimson: '#151014',
  };
  for (const darkKey of ['cyber_neon', 'starry_academy', 'gothic_crimson'] as const) {
    const el = runPreHydration(darkKey);
    assert.equal(el.dataset.worldTheme, darkKey);
    assert.equal(el.dataset.themeMode, 'dark');
    assert.equal(el.style.colorScheme, 'dark');
    assert.equal(el.style.backgroundColor, expectedDarkBg[darkKey]);
  }

  // Light themes hydrate synchronously as light (warm_paper leaves inline canvas untouched)
  const inkEl = runPreHydration('ink_wash');
  assert.equal(inkEl.dataset.worldTheme, 'ink_wash');
  assert.equal(inkEl.dataset.themeMode, 'light');
  assert.equal(inkEl.style.colorScheme, 'light');
  assert.equal(inkEl.style.backgroundColor, '#f3f5f0');

  const warmEl = runPreHydration('warm_paper');
  assert.equal(warmEl.dataset.worldTheme, 'warm_paper');
  assert.equal(warmEl.dataset.themeMode, 'light');
  assert.equal(warmEl.style.colorScheme, 'light');
  assert.equal(warmEl.style.backgroundColor, '');

  // First visit (null), unknown/injected cache values, and storage errors leave DOM untouched (0 diff for warm_paper)
  for (const invalid of [null, '', 'evil" onclick="alert(1)', 'dark', 'CYBER_NEON']) {
    const el = runPreHydration(invalid);
    assert.equal(el.dataset.worldTheme, undefined);
    assert.equal(el.dataset.themeMode, undefined);
    assert.equal(el.style.colorScheme, '');
  }
  const blockedEl = runPreHydration('cyber_neon', true);
  assert.equal(blockedEl.dataset.worldTheme, undefined);
});

test('world-themes.css adheres to dark-mode Web Guidance, zero warm_paper pollution, and WCAG AA contrast', () => {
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

  // 4) No rule targets warm_paper, and old light-lock #fffdf9 on native dialogs is completely gone
  assert.doesNotMatch(css, /data-world-theme="warm_paper"/);
  assert.doesNotMatch(
    css,
    /\.tide-confirm-dialog[\s\S]{0,220}#fffdf9/i,
    'Native modal dialogs must no longer be locked to #fffdf9 light surface under dark themes',
  );
  assert.match(
    css,
    /:is\(\.tide-confirm-dialog,\s*\.tide-sheet-dialog\)\s*\{[\s\S]*?color-scheme:\s*dark;[\s\S]*?background-color:\s*var\(--w-surface\);[\s\S]*?color:\s*var\(--w-ink\);/,
  );

  // 5) Every [class~="..."] utility override block must be strictly scoped to dark themes (never warm_paper/ink_wash)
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

  // 6) Verify key high-frequency surfaces, forms, custom cards, and forced-colors are covered
  for (const requiredToken of [
    '[class~="bg-white"]',
    '[class~="bg-[#FAF7F2]"]',
    '[class~="bg-[#FFFDFA]"]',
    '[class~="bg-[#FCFBF8]"]',
    '[class~="bg-[#FCEEE8]"]',
    '[class~="bg-[#ECF4EE]"]',
    '[class~="bg-[#FDF0EF]"]',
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

  // 7) Verify all 3 dark themes declare full semantic tokens AND satisfy WCAG AA contrast ratios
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

  for (const darkTheme of ['cyber_neon', 'starry_academy', 'gothic_crimson'] as const) {
    const vars = extractThemeBlockVars(css, darkTheme);
    for (const token of requiredVars) {
      assert.ok(vars[token], `${darkTheme} must define ${token}`);
    }

    // Text contrast >= 4.5:1 (WCAG AA)
    const aaTextPairs: Array<[string, string, string]> = [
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
        `${darkTheme} ${label} (${fg} on ${bg}) contrast ${ratio.toFixed(2)}:1 < 4.5:1`,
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
        `${darkTheme} ${label} (${fg} on ${bg}) contrast ${ratio.toFixed(2)}:1 < 3.0:1`,
      );
    }
  }
});

test('ProviderModelList toolbar button group uses responsive sm:ml-auto alignment instead of bare ml-auto', () => {
  const source = fs.readFileSync(PROVIDER_MODEL_LIST_PATH, 'utf8');

  // Ensure no bare un-prefixed ml-auto class remains anywhere in ProviderModelList.tsx
  assert.doesNotMatch(
    source,
    /(?<![a-z0-9:-])ml-auto\b/,
    'ProviderModelList.tsx must not use un-prefixed ml-auto (causes right-floating misalignment on mobile wrap)',
  );

  // Confirm responsive mobile full-width flush-left + desktop sm:ml-auto alignment
  assert.match(
    source,
    /className="w-full sm:w-auto sm:ml-auto flex flex-wrap items-center gap-2"/,
    'Toolbar button group must wrap flush-left on mobile (w-full) and right-align on sm+ (sm:w-auto sm:ml-auto)',
  );
});
