import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const LAYOUT_PATH = path.join(FRONTEND_ROOT, 'src', 'components', 'Layout.tsx');
const KEEPALIVE_PAGE_PATH = path.join(FRONTEND_ROOT, 'src', 'pages', 'KeepAliveHealthPage.tsx');
const WORLD_THEMES_CSS_PATH = path.join(FRONTEND_ROOT, 'src', 'styles', 'world-themes.css');

function extractConstArrayBlock(source: string, constName: string): string {
  const escaped = constName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const startMatch = source.match(new RegExp(`const\\s+${escaped}\\s*:\\s*[^=]+=\\s*\\[`));
  assert.ok(startMatch && startMatch.index !== undefined, `Could not locate ${constName}`);
  const openBracketIdx = startMatch.index + startMatch[0].length - 1;
  let depth = 0;
  for (let i = openBracketIdx; i < source.length; i += 1) {
    const ch = source[i];
    if (ch === '[') {
      depth += 1;
    } else if (ch === ']') {
      depth -= 1;
      if (depth === 0) {
        return source.slice(openBracketIdx, i + 1);
      }
    }
  }
  assert.fail(`Unterminated array block for ${constName}`);
}

function extractKeepAliveNavEntry(block: string): string {
  const match = block.match(/\{[^{}]*to:\s*'\/keepalive'[^{}]*\}/);
  assert.ok(match, 'Expected /keepalive nav item object inside nav group definition');
  return match[0];
}

test('Layout.tsx upgrades /keepalive nav entries to 保活与更新 while preserving testIds, badges, and #app-update banner navigation', () => {
  const layoutSrc = fs.readFileSync(LAYOUT_PATH, 'utf8');

  // 1) Desktop sidebar entry
  const desktopGroups = extractConstArrayBlock(layoutSrc, 'DESKTOP_NAV_GROUPS');
  const desktopKeepAlive = extractKeepAliveNavEntry(desktopGroups);
  assert.match(desktopKeepAlive, /label:\s*'保活与更新'/);
  assert.match(desktopKeepAlive, /testId:\s*'nav-keepalive'/);
  assert.match(desktopKeepAlive, /badgeKey:\s*'update'/);
  assert.match(desktopKeepAlive, /to:\s*'\/keepalive'/);

  // 2) Mobile "更多功能" drawer entry
  const mobileMoreGroups = extractConstArrayBlock(layoutSrc, 'MOBILE_MORE_GROUPS');
  const mobileKeepAlive = extractKeepAliveNavEntry(mobileMoreGroups);
  assert.match(mobileKeepAlive, /label:\s*'保活与更新'/);
  assert.match(mobileKeepAlive, /description:\s*'[^']*热更新[^']*'/);
  assert.match(mobileKeepAlive, /description:\s*'推送保活 · 版本与热更新'/);
  assert.match(mobileKeepAlive, /testId:\s*'nav-keepalive-mobile'/);
  assert.match(mobileKeepAlive, /badgeKey:\s*'update'/);
  assert.match(mobileKeepAlive, /to:\s*'\/keepalive'/);

  // 3) Global update banner links directly to /keepalive#app-update
  const bannerFnMatch = layoutSrc.match(
    /function\s+AppUpdateBanner\([\s\S]*?^\}$/m,
  );
  assert.ok(bannerFnMatch, 'Expected AppUpdateBanner component in Layout.tsx');
  const bannerSrc = bannerFnMatch[0];
  assert.match(bannerSrc, /data-testid="app-update-banner"/);
  assert.match(bannerSrc, /to="\/keepalive#app-update"/);
  assert.match(bannerSrc, /data-testid="app-update-banner-link"/);
  assert.match(bannerSrc, /data-testid="app-update-banner-dismiss"/);

  // 4) Key semantic chrome & ARIA landmarks for dark-mode compatibility stay intact
  for (const requiredToken of [
    'app-shell',
    'app-desktop-sidebar',
    'app-mobile-header',
    'app-mobile-bottom-nav',
    'tide-more-drawer',
    'data-testid="nav-more-drawer"',
    'data-testid="logout-btn-mobile"',
    'aria-label="主菜单"',
    'aria-label="底部菜单"',
    'aria-label="更多功能"',
  ]) {
    assert.ok(
      layoutSrc.includes(requiredToken),
      `Layout.tsx must retain semantic chrome / ARIA contract: ${requiredToken}`,
    );
  }
});

test('KeepAliveHealthPage.tsx renders AppUpdateCard with #app-update anchor, reduced-motion scroll focus, and prominent top placement', () => {
  const pageSrc = fs.readFileSync(KEEPALIVE_PAGE_PATH, 'utf8');

  // 1) Upgraded page heading and subtitle covering hot update, native APK, and keep-alive checks
  assert.match(pageSrc, /<h1[^>]*>\s*应用更新与保活诊断\s*<\/h1>/);
  assert.match(pageSrc, /热更新[\s\S]{0,60}原生安装包[\s\S]{0,60}Android 16/);

  // 2) <AppUpdateCard /> wrapped in id="app-update" with scroll-mt-20
  assert.match(
    pageSrc,
    /<div[\s\S]*?id="app-update"[\s\S]*?scroll-mt-20[\s\S]*?>\s*<AppUpdateCard\s*\/>\s*<\/div>/,
    'KeepAliveHealthPage.tsx must wrap <AppUpdateCard /> inside <div id="app-update" className="...scroll-mt-20...">',
  );

  // 3) Smooth scroll & focus on #app-update honoring prefers-reduced-motion
  assert.match(pageSrc, /location\.hash\s*!==\s*'#app-update'|location\.hash\s*===\s*'#app-update'/);
  assert.match(pageSrc, /prefers-reduced-motion:\s*reduce/);
  assert.match(pageSrc, /scrollIntoView\(/);

  // 4) Ordering: #app-update sits right after keepalive-env-banner and BEFORE Android diagnostic cards
  const bannerIdx = pageSrc.indexOf('data-testid="keepalive-env-banner"');
  const updateAnchorIdx = pageSrc.indexOf('id="app-update"');
  const firstDiagCardIdx = pageSrc.indexOf('data-testid="keepalive-status-notifications"');
  const serverConfigIdx = pageSrc.indexOf('data-testid="keepalive-server-config"');
  const brandGuideIdx = pageSrc.indexOf('data-testid="keepalive-brand-guide"');

  assert.ok(bannerIdx > 0, 'Missing keepalive-env-banner');
  assert.ok(updateAnchorIdx > bannerIdx, '#app-update must sit after keepalive-env-banner');
  assert.ok(
    firstDiagCardIdx > updateAnchorIdx,
    '#app-update must appear above Android diagnostic cards so Web visitors see it immediately',
  );
  assert.ok(serverConfigIdx > firstDiagCardIdx, 'keepalive-server-config must follow diagnostics');
  assert.ok(brandGuideIdx > serverConfigIdx, 'keepalive-brand-guide must follow server config');

  // 5) Preserve existing diagnostic data-testid contracts
  for (const testId of [
    'keep-alive-health-page',
    'keepalive-refresh-btn',
    'keepalive-env-banner',
    'keepalive-status-notifications',
    'keepalive-status-battery',
    'keepalive-status-service',
    'keepalive-status-ws',
    'keepalive-server-config',
    'keepalive-brand-guide',
  ]) {
    assert.ok(
      pageSrc.includes(`data-testid="${testId}"`),
      `KeepAliveHealthPage.tsx must preserve data-testid="${testId}"`,
    );
  }
});

test('Layout.tsx and KeepAliveHealthPage.tsx contain no hardcoded inline light backgrounds and map all light surfaces through world-themes.css', () => {
  const worldThemesCss = fs.readFileSync(WORLD_THEMES_CSS_PATH, 'utf8');

  // Pattern catching hardcoded inline light background/color styles that would break dark mode
  const inlineLightBgRe =
    /style\s*=\s*\{\{[\s\S]{0,240}?\bbackground(?:Color)?\s*:\s*['"`]\s*(?:#fff(?:fff|dfa|df9)?|#faf7f2|white|rgb\(\s*25[0-5])/i;

  // Color utilities that are intentionally dark-safe without needing a dark override
  const intentionalDarkSafeTokens = new Set([
    'hover:bg-[#294735]', // darker forest-green hover on solid success toast CTA (white text)
  ]);

  for (const [label, filePath] of [
    ['Layout.tsx', LAYOUT_PATH],
    ['KeepAliveHealthPage.tsx', KEEPALIVE_PAGE_PATH],
  ] as const) {
    const src = fs.readFileSync(filePath, 'utf8');

    assert.doesNotMatch(
      src,
      inlineLightBgRe,
      `${label} must not hardcode inline light background styles that override dark mode`,
    );

    // Also guard against raw style="background: #fff" strings
    assert.doesNotMatch(
      src,
      /background(?:-color)?\s*:\s*(?:#fff(?:fff)?|white)\b/i,
      `${label} must not contain hardcoded white CSS declarations`,
    );

    // Every arbitrary hex & white surface/ring Tailwind utility used in these two files must be handled by world-themes.css
    const tokenRe =
      /(?:[a-z0-9-]+:)*(?:(?:bg|text|border|ring|outline|divide|from|via|to)-\[#[0-9A-Fa-f]{3,8}\](?:\/\d+)?|(?:bg|ring)-white(?:\/\d+)?)/g;
    const usedTokens = new Set(Array.from(src.matchAll(tokenRe), (m) => m[0]));
    const unmapped: string[] = [];
    for (const token of usedTokens) {
      if (intentionalDarkSafeTokens.has(token)) continue;
      if (!worldThemesCss.includes(`[class~="${token}"]`)) {
        unmapped.push(token);
      }
    }
    assert.deepEqual(
      unmapped,
      [],
      `${label} uses color/white-surface tokens missing from world-themes.css dark mapping: ${unmapped.join(', ')}`,
    );
  }
});
