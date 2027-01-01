import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

// Allow Node's native type-stripping loader to resolve bundler-style extensionless relative
// TypeScript imports inside app modules (mirrors the other lib UI tests).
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
        for (const ext of ['.ts', '.tsx']) {
          const candidate = `${base}${ext}`;
          try {
            return nextResolve(`${specifier}${ext}`, context);
          } catch {
            // try the next extension
          }
        }
      }
      throw err;
    }
  },
});

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const WORLD_SETTINGS_PANEL_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'components',
  'settings',
  'WorldSettingsPanel.tsx',
);
const LOCAL_WEATHER_CARD_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'components',
  'settings',
  'LocalWeatherCard.tsx',
);

type AmbientKindResolver = (
  tod: 'morning' | 'afternoon' | 'dusk' | 'night',
  weather?: string | null,
  season?: string | null,
  weatherCode?: number | null,
  weatherIsDay?: boolean | null,
) => string;

// TownMapSvg is a TSX module that owns CSS side-effect imports; load it through Vite's
// SSR pipeline so the pure resolver can be exercised without a browser.
async function loadAmbientResolver(): Promise<AmbientKindResolver> {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });
  try {
    const mod = (await server.ssrLoadModule('/src/components/TownMapSvg.tsx')) as {
      resolveMapAmbientKind: AmbientKindResolver;
    };
    return mod.resolveMapAmbientKind;
  } finally {
    await server.close();
  }
}

const resolveMapAmbientKind = await loadAmbientResolver();

test('resolveMapAmbientKind maps WMO rain / thunderstorm codes to rain', () => {
  for (const code of [51, 53, 55, 61, 63, 65, 80, 82, 95, 96, 99]) {
    assert.equal(
      resolveMapAmbientKind('afternoon', '晴', '春', code, true),
      'rain',
      `WMO code ${code} must resolve to rain`,
    );
  }
});

test('resolveMapAmbientKind never spawns fireflies during night rain', () => {
  assert.equal(resolveMapAmbientKind('night', '', '夏', 63, false), 'rain');
  assert.equal(resolveMapAmbientKind('night', '雷雨', '夏', 95, false), 'rain');
  assert.equal(resolveMapAmbientKind('night', '', '夏', 61, null), 'rain');
});

test('resolveMapAmbientKind maps WMO snow codes to snow', () => {
  for (const code of [71, 73, 75, 77, 85, 86]) {
    assert.equal(
      resolveMapAmbientKind('afternoon', '晴', '冬', code, true),
      'snow',
      `WMO code ${code} must resolve to snow`,
    );
  }
});

test('resolveMapAmbientKind spawns fireflies on a clear night', () => {
  assert.equal(resolveMapAmbientKind('night', '晴', '夏', 0, false), 'fireflies');
  assert.equal(resolveMapAmbientKind('afternoon', '晴', '夏', 0, false), 'fireflies');
  assert.equal(resolveMapAmbientKind('night', '', '冬', 1, true), 'fireflies');
});

test('resolveMapAmbientKind spawns spring petals on a clear spring day', () => {
  assert.equal(resolveMapAmbientKind('morning', '晴', '春', 0, true), 'petals');
  assert.equal(resolveMapAmbientKind('afternoon', '多云', '春季', 2, true), 'petals');
  assert.equal(resolveMapAmbientKind('afternoon', '晴', '秋', 0, true), 'none');
});

test('resolveMapAmbientKind falls back to the legacy Chinese weather regex when no WMO code is present', () => {
  assert.equal(resolveMapAmbientKind('afternoon', '大雪', '冬', null, null), 'snow');
  assert.equal(resolveMapAmbientKind('afternoon', '小雨', '春', undefined, undefined), 'rain');
  assert.equal(resolveMapAmbientKind('night', '晴', '夏', null, undefined), 'fireflies');
  assert.equal(resolveMapAmbientKind('morning', '晴', '春', undefined, null), 'petals');
  assert.equal(resolveMapAmbientKind('afternoon', '', '夏', null, null), 'none');
});

test('WorldSettingsPanel mounts the LocalWeatherCard as a sibling card', () => {
  const src = readFileSync(WORLD_SETTINGS_PANEL_PATH, 'utf8');

  assert.ok(
    src.includes("from './LocalWeatherCard'"),
    'WorldSettingsPanel.tsx must import LocalWeatherCard',
  );
  assert.ok(
    src.includes('<LocalWeatherCard />'),
    'WorldSettingsPanel.tsx must render <LocalWeatherCard />',
  );

  // The weather card must sit between the world/map workbench and the world list.
  const weatherIdx = src.indexOf('<LocalWeatherCard />');
  const worldsListIdx = src.indexOf('我的世界列表');
  assert.ok(weatherIdx > 0 && worldsListIdx > 0, 'anchor markers must exist');
  assert.ok(
    weatherIdx < worldsListIdx,
    'LocalWeatherCard must be rendered before the 我的世界列表 section',
  );
  const workbenchIdx = src.indexOf('世界与地图工作台');
  assert.ok(
    workbenchIdx > 0 && workbenchIdx < weatherIdx,
    'LocalWeatherCard must be rendered after the 世界与地图工作台 section',
  );
});

test('LocalWeatherCard keeps IME-safe search submit and a temporary override restore entry', () => {
  const src = readFileSync(LOCAL_WEATHER_CARD_PATH, 'utf8');

  assert.ok(
    src.includes('isComposing'),
    'LocalWeatherCard.tsx must guard Enter submit against IME composition (isComposing)',
  );
  assert.ok(
    src.includes('e.keyCode === 229'),
    'LocalWeatherCard.tsx must also guard the legacy 229 IME keyCode',
  );
  assert.ok(
    src.includes('role="switch"') && src.includes('aria-checked={enabled}'),
    'LocalWeatherCard.tsx must expose an accessible weather switch',
  );
  assert.ok(
    src.includes('setLocalWeatherOverride') && src.includes('clearLocalWeatherOverride'),
    'LocalWeatherCard.tsx must wire both override apply and restore endpoints',
  );
  assert.ok(
    src.includes('立即恢复真实天气') && src.includes('恢复真实天气'),
    'LocalWeatherCard.tsx must provide a restore-real-weather entry',
  );
  assert.ok(
    src.includes('临时覆盖天气'),
    'LocalWeatherCard.tsx must expose the collapsible 2A temporary override panel',
  );
  assert.ok(
    src.includes('searchWeatherCities') && src.includes('getLocalWeather'),
    'LocalWeatherCard.tsx must use the local weather API helpers',
  );
});

test('LocalWeatherCard only commits the latest weather request', () => {
  const src = readFileSync(LOCAL_WEATHER_CARD_PATH, 'utf8');
  assert.match(src, /const requestSeqRef = useRef\(0\)/);
  assert.match(src, /const seq = \+\+requestSeqRef\.current;[\s\S]*?await request\(\);\s*if \(seq !== requestSeqRef\.current\) return;\s*setData\(res\)/);
  for (const action of ['load', 'toggle', 'select', 'refresh', 'apply', 'clear']) {
    assert.ok(src.replace(/\s+/g, '').includes(`requestWeather('${action}',`), action);
  }
});

test('LocalWeatherCard schedules a cancellable reload only for effective overrides', () => {
  const src = readFileSync(LOCAL_WEATHER_CARD_PATH, 'utf8');
  assert.match(src, /const overrideActive = effective\?\.mode === 'override';/);
  assert.ok(src.includes('effective?.override?.expires_at'));
  assert.match(src, /if \(!overrideActive \|\| !expiresAt[\s\S]*?Date\.parse\(expiresAt\)[\s\S]*?setTimeout\([\s\S]*?loadWeather\(\)[\s\S]*?clearTimeout\(timer\)/);
});

test('LocalWeatherCard blocks implicit form submission during IME composition', () => {
  const src = readFileSync(LOCAL_WEATHER_CARD_PATH, 'utf8');
  assert.match(src, /onCompositionStart=.*composingRef\.current = true/);
  assert.match(src, /onCompositionEnd=.*composingRef\.current = false/);
  assert.match(src, /const handleSearchSubmit[^]*?e\.preventDefault\(\);\s*if \(composingRef\.current\) return;\s*void runCitySearch\(\)/);
  assert.ok(src.includes('onSubmit={handleSearchSubmit}'));
});

test('normalizeWeatherEffectiveView preserves unknown daylight as null', () => {
  const src = readFileSync(path.join(FRONTEND_ROOT, 'src/lib/api.ts'), 'utf8');
  const normalizer = src.slice(src.indexOf('function normalizeWeatherEffectiveView'), src.indexOf('function normalizeLocalWeatherResponse'));
  assert.ok(normalizer.includes("is_day: typeof obj.is_day === 'boolean' ? obj.is_day : null"));
});
