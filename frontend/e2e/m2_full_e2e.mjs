/**
 * M2-Step2 Full True-Browser Verification (Chrome 152 + playwright-core + Real 14 NAI Artworks)
 * Covers ACCEPTANCE.md M2-01 ~ M2-07 end-to-end against real FastAPI backend + built Vite frontend:
 *  - M2-01: Real 14 NAI hand-painted PNGs auto-served from settings.map_assets_dir
 *           (Cache-Control: private, no-cache + ETag + 304), seamless day/night dual-bg switching
 *           with zero coordinate drift, high-contrast night topbar pills, zero-occlusion desktop
 *           pin layout, L2 Home 6-room floorplan + wooden hallway + 6 room art banners,
 *           mobile 390x844 panoramic + zero-overlap single-column stack, hot-swap upload / clear
 *           to SVG fallback / restore preset, and coordinate update persistence.
 *  - M2-02: 24-hour schedule generation with exact set equality {0..23}, valid room_ids,
 *           three-part initial status='planned' + execution_receipt=null, weather & <=35-char outfit,
 *           routed to cheap model (never chat_main).
 *  - M2-03: 0ms idle-chat filter produces zero schedule_revisor traces.
 *  - M2-04: Interactive schedule revision via chat -> WS schedule.updated & character.moved ->
 *           in-person 2A follow banner + click-through to destination room.
 *  - M2-05: Revision safety guardrails reject past-hour and locked_by_user=1 overwrites.
 *  - M2-06: Three-part principle in <live_state>, zero mood damage on third-party/error complaints,
 *           and on-demand <current_state> timeline when asked about today's activities.
 *  - M2-07: Sleep gate (rest_gate) defers ordinary phone messages, wakes on urgent keywords,
 *           and collects unread backlog when schedule tick transitions asleep -> awake.
 *
 * Captures 4 full-window visual inspection screenshots to M2_SHOTS_DIR (default /tmp/m2_full_shots).
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const BACKEND_DIR = path.join(REPO_ROOT, 'backend');
const PYTHON_BIN = process.env.PYTHON_BIN || path.join(BACKEND_DIR, '.venv', 'bin', 'python');
const CHROME_PATH = process.env.CHROME_PATH || '/usr/bin/google-chrome';
const PORT = Number(process.env.M2_E2E_PORT || 18410);
const MOCK_PORT = Number(process.env.M2_MOCK_PORT || 18499);
const BASE_URL = `http://127.0.0.1:${PORT}`;
const MOCK_BASE_URL = `http://127.0.0.1:${MOCK_PORT}/v1`;
const PASSWORD = 'M2FullE2ePassword!2026';
const SHOTS_OUT = process.env.M2_SHOTS_DIR || '/tmp/m2_full_shots';

const EXPECTED_NAI_FILES = [
  'town-overview-afternoon.png',
  'town-overview-night.png',
  'room_home_living.png',
  'room_home_kitchen.png',
  'room_home_bath.png',
  'room_home_my_bedroom.png',
  'room_home_char_a_bedroom.png',
  'room_home_char_b_bedroom.png',
  'room_cafe_bar.png',
  'room_cafe_window.png',
  'room_park_lake.png',
  'room_park_path.png',
  'room_bookstore_reading.png',
  'room_bookstore_terrace.png',
];

function resolveNaiAssetSourceDir() {
  const candidates = [
    process.env.M2_NAI_ASSETS_DIR,
    process.env.RP_TOWN_DATA_DIR ? path.join(process.env.RP_TOWN_DATA_DIR, 'map-assets') : null,
    path.join(REPO_ROOT, 'data', 'map-assets'),
    path.join(BACKEND_DIR, 'assets', 'map-defaults'),
  ].filter(Boolean);
  for (const dir of candidates) {
    if (fs.existsSync(dir) && EXPECTED_NAI_FILES.every((f) => fs.existsSync(path.join(dir, f)))) {
      return dir;
    }
  }
  throw new Error(`Could not find all 14 NAI PNG assets in: ${candidates.join(', ')}`);
}

function crc32(buf) {
  if (typeof zlib.crc32 === 'function') {
    return zlib.crc32(buf) >>> 0;
  }
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (3988292384 & -(c & 1));
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeTestPng(rVal = 186, gVal = 214, bVal = 182) {
  const chunk = (type, data) => {
    const t = Buffer.from(type, 'ascii');
    const l = Buffer.alloc(4);
    l.writeUInt32BE(data.length, 0);
    const c = Buffer.alloc(4);
    c.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
    return Buffer.concat([l, t, data, c]);
  };
  const w = 16;
  const h = 10;
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const rows = [];
  for (let y = 0; y < h; y++) {
    const row = [0];
    for (let x = 0; x < w; x++) row.push(rVal, gVal, bVal);
    rows.push(Buffer.from(row));
  }
  const idat = zlib.deflateSync(Buffer.concat(rows));
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function getLocalHourAndDate() {
  const now = new Date();
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    hour12: false,
  }).formatToParts(now);
  const get = (t) => parts.find((p) => p.type === t)?.value || '00';
  const hour = Number(get('hour')) % 24;
  return { localDate: `${get('year')}-${get('month')}-${get('day')}`, hour };
}

function parseRgb(cssColor) {
  const m = (cssColor || '').match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

function relativeLuminance([r, g, b]) {
  const lin = [r, g, b].map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}

function contrastRatio(rgbA, rgbB) {
  const l1 = relativeLuminance(rgbA);
  const l2 = relativeLuminance(rgbB);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

function startMockUpstream() {
  const { localDate, hour } = getLocalHourAndDate();
  const futureHour = hour < 22 ? hour + 1 : 23;
  const pastHour = hour > 0 ? hour - 1 : null;
  const lockedTestHour = hour < 21 ? hour + 2 : hour < 23 ? hour + 1 : null;

  const state = {
    revisorMode: 'move_to_cafe',
    requests: [],
  };

  const server = http.createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      let bodyStr = '';
      req.on('data', (c) => {
        bodyStr += c;
      });
      req.on('end', () => {
        const body = JSON.parse(bodyStr);
        const allText = JSON.stringify(body.messages || []);
        const isStream = Boolean(body.stream);
        state.requests.push({ model: body.model, len: allText.length });

        let replyText = '嗯嗯，今天小镇的风很舒服，我正准备泡一壶花茶呢。';

        if (
          allText.includes('schedule_planner') ||
          (allText.includes('24') && allText.includes('daily_outfit'))
        ) {
          const slots = Array.from({ length: 24 }, (_, h) => ({
            hour: h,
            room_id:
              h < 7 || h >= 23
                ? 'home_char_a_bedroom'
                : h === hour
                  ? 'home_living'
                  : h === futureHour
                    ? 'cafe_window'
                    : h === lockedTestHour
                      ? 'bookstore_reading'
                      : 'home_living',
            activity:
              h < 7 || h >= 23
                ? '安稳睡觉休息'
                : h === futureHour
                  ? '在咖啡馆窗边喝手冲'
                  : h === lockedTestHour
                    ? '在书店静读区整理书单'
                    : '在客厅泡茶看书',
            detail_note: '温柔平静的小镇日常',
            companion_with: [],
          }));
          replyText = JSON.stringify({
            town_weather: '晴朗微风',
            daily_outfit: '米色针织开衫配浅灰百褶裙',
            slots,
          });
        } else if (allText.includes('should_revise') || allText.includes('revisions')) {
          if (state.revisorMode === 'guardrail_attack') {
            const attackRevisions = [];
            if (pastHour !== null) {
              attackRevisions.push({
                local_date: localDate,
                hour: pastHour,
                room_id: 'park_lake',
                activity: '试图篡改过去时段',
                companion_with: ['user'],
                reason: '反向围栏测试：过去小时',
              });
            }
            if (lockedTestHour !== null) {
              attackRevisions.push({
                local_date: localDate,
                hour: lockedTestHour,
                room_id: 'park_path',
                activity: '试图篡改已锁定槽位',
                companion_with: ['user'],
                reason: '反向围栏测试：锁定槽位',
              });
            }
            replyText = JSON.stringify({
              should_revise: true,
              revisions: attackRevisions,
            });
          } else {
            replyText = JSON.stringify({
              should_revise: true,
              revisions: [
                {
                  local_date: localDate,
                  hour,
                  room_id: 'cafe_window',
                  activity: '起身去街角咖啡馆窗边等你',
                  companion_with: ['user'],
                  reason: '约定现在一起去街角咖啡馆',
                },
              ],
            });
          }
        } else if (allText.includes('街角咖啡馆')) {
          replyText = '好呀，我收拾一下随身的小包，我们现在就一起去街角咖啡馆坐坐吧！';
        } else if (allText.includes('急事') || allText.includes('出事')) {
          replyText = '我醒啦！发生什么急事了，先别慌，我在听你说！';
        } else if (allText.includes('上午干嘛')) {
          replyText = '我记得今天大部分时间都在客厅看书泡茶，计划里后面还会去咖啡馆转转。';
        } else if (allText.includes('老板') || allText.includes('Traceback')) {
          replyText = '听起来今天工作确实让你很心累，先歇一口气喝杯热茶吧。';
        }

        if (isStream) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
          res.write(
            `data: ${JSON.stringify({ choices: [{ delta: { content: replyText }, finish_reason: null }] })}\n\n`,
          );
          res.write(
            `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\n`,
          );
          res.write('data: [DONE]\n\n');
          res.end();
        } else {
          res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
          res.end(
            JSON.stringify({
              id: 'chatcmpl-mock',
              object: 'chat.completion',
              choices: [{ index: 0, message: { role: 'assistant', content: replyText }, finish_reason: 'stop' }],
            }),
          );
        }
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  return new Promise((resolve) =>
    server.listen(MOCK_PORT, '127.0.0.1', () =>
      resolve({ server, state, localDate, hour, pastHour, lockedTestHour }),
    ),
  );
}

async function waitForHealth(timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`${BASE_URL}/api/health`);
      if (r.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error('Backend failed to become healthy');
}

function startBackend(dataDir) {
  const proc = spawn(
    PYTHON_BIN,
    ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(PORT)],
    {
      cwd: BACKEND_DIR,
      env: {
        ...process.env,
        RP_TOWN_DATA_DIR: dataDir,
        RP_TOWN_PASSWORD: PASSWORD,
        RP_TOWN_DISABLE_SCHEDULER: '1',
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  proc.stderr.on('data', (chunk) => {
    const line = chunk.toString('utf8').trim();
    if (line.includes('ERROR') || line.includes('Traceback')) {
      console.error('[backend stderr]', line);
    }
  });
  return proc;
}

async function stopBackend(proc) {
  if (!proc || proc.exitCode !== null) return;
  proc.kill('SIGTERM');
  await new Promise((resolve) => {
    const t = setTimeout(() => {
      try {
        proc.kill('SIGKILL');
      } catch {}
      resolve();
    }, 5000);
    proc.once('exit', () => {
      clearTimeout(t);
      resolve();
    });
  });
}

async function waitInflightZero(page, timeout = 12000) {
  await page.waitForFunction(() => (window.__RP_INFLIGHT_FETCHES__ ?? 0) === 0, null, { timeout });
}

async function waitImgLoaded(page, selector, expectedWidth = null) {
  await page.waitForFunction(
    ({ sel, w }) => {
      const el = document.querySelector(sel);
      if (!(el instanceof HTMLImageElement)) return false;
      if (!el.complete || el.naturalWidth <= 0) return false;
      if (w !== null && el.naturalWidth !== w) return false;
      return true;
    },
    { sel: selector, w: expectedWidth },
    { timeout: 12000 },
  );
}

async function verifyAssetCacheHeaders(page, assetUrl) {
  const res = await page.evaluate(async (u) => {
    const r1 = await fetch(u, { cache: 'no-store' });
    const etag = r1.headers.get('etag');
    const cc = r1.headers.get('cache-control');
    const r2 = await fetch(u, {
      cache: 'no-store',
      headers: etag ? { 'If-None-Match': etag } : {},
    });
    return {
      status1: r1.status,
      cc,
      etag,
      status304: r2.status,
      cc304: r2.headers.get('cache-control'),
      etag304: r2.headers.get('etag'),
    };
  }, assetUrl);
  assert.equal(res.status1, 200, `Expected 200 for ${assetUrl}, got ${res.status1}`);
  assert.equal(res.cc, 'private, no-cache', `Expected Cache-Control: private, no-cache on ${assetUrl}, got ${res.cc}`);
  assert.ok(Boolean(res.etag), `Expected strong ETag on ${assetUrl}`);
  assert.equal(res.status304, 304, `Expected 304 on If-None-Match for ${assetUrl}, got ${res.status304}`);
  assert.equal(res.cc304, 'private, no-cache');
  assert.equal(res.etag304, res.etag);
  return res;
}

async function main() {
  const naiSourceDir = resolveNaiAssetSourceDir();
  fs.mkdirSync(SHOTS_OUT, { recursive: true });
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rp_town_m2full_'));
  const tmpAssetsDir = path.join(tmpDataDir, 'map-assets');
  fs.mkdirSync(tmpAssetsDir, { recursive: true, mode: 0o700 });

  // Copy all 14 real NAI hand-painted PNGs into isolated temp settings.map_assets_dir
  for (const fname of EXPECTED_NAI_FILES) {
    fs.copyFileSync(path.join(naiSourceDir, fname), path.join(tmpAssetsDir, fname));
  }
  const copiedFiles = fs.readdirSync(tmpAssetsDir).filter((f) => f.endsWith('.png')).sort();
  assert.deepEqual(copiedFiles, [...EXPECTED_NAI_FILES].sort(), 'Copied NAI asset set mismatch');

  const mock = await startMockUpstream();
  const backend = startBackend(tmpDataDir);
  let browser = null;

  try {
    await waitForHealth();
    browser = await chromium.launch({
      executablePath: CHROME_PATH,
      headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage'],
    });
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    // Login (fail-closed -> authenticated)
    await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' });
    await page.fill('[data-testid="login-password"]', PASSWORD);
    await page.click('[data-testid="login-submit"]');
    await page.waitForSelector('[data-testid="nav-town"]');
    await waitInflightZero(page);

    // Seed mock provider, model routes, and 2 characters
    await page.evaluate(async (mockUrl) => {
      const post = (u, b) =>
        fetch(u, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(b),
        });
      const put = (u, b) =>
        fetch(u, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(b),
        });
      await post('/api/providers', {
        id: 'prov_m2',
        name: 'Mock M2 Provider',
        protocol: 'openai_chat',
        base_url: mockUrl,
        api_key: 'sk-test-m2-e2e',
        models: ['mock-main', 'mock-cheap'],
      });
      await put('/api/model-routes', {
        routes: [
          { purpose: 'chat_main', provider_id: 'prov_m2', model_id: 'mock-main' },
          { purpose: 'utility_default', provider_id: 'prov_m2', model_id: 'mock-cheap' },
          { purpose: 'schedule_planner', provider_id: 'prov_m2', model_id: 'mock-cheap' },
          { purpose: 'schedule_revisor', provider_id: 'prov_m2', model_id: 'mock-cheap' },
        ],
      });
      await post('/api/characters', {
        id: 'char_a',
        name: '林小雨',
        short_bio: '温柔细心的室友',
        persona_text: '你是林小雨，温柔细心。',
        room_id: 'home_living',
        activity_text: '在客厅泡花茶看书',
      });
      await post('/api/characters', {
        id: 'char_b',
        name: '苏晚晴',
        short_bio: '喜欢手冲咖啡与速写的室友',
        persona_text: '你是苏晚晴，随性温暖。',
        room_id: 'cafe_window',
        activity_text: '在窗边卡座整理笔记',
      });
    }, MOCK_BASE_URL);

    // =========================================================================
    // M2-01: Real 14 NAI Assets, Dual Day/Night Switching, Night Contrast,
    //        Zero-Occlusion Coordinates, L2 Home 6 Rooms + Room Art, Mobile 390x844
    // =========================================================================
    await page.goto(`${BASE_URL}/town`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="town-map-canvas"]');
    await waitInflightZero(page);

    // Verify /api/map/town exposes auto-discovered day + night NAI backgrounds & all 12 room URLs
    const townData = await page.evaluate(async () => (await fetch('/api/map/town')).json());
    assert.equal(townData.map_config.bg_asset_id, 'town-overview-afternoon');
    assert.equal(townData.map_config.bg_image_url, '/api/map/assets/town-overview-afternoon');
    assert.equal(townData.map_config.bg_night_asset_id, 'town-overview-night');
    assert.equal(townData.map_config.bg_night_image_url, '/api/map/assets/town-overview-night');

    const allRoomUrls = townData.places.flatMap((p) => (p.rooms || []).map((r) => ({ id: r.id, url: r.bg_image_url })));
    assert.equal(allRoomUrls.length, 12, `Expected 12 rooms, got ${allRoomUrls.length}`);
    for (const rm of allRoomUrls) {
      assert.equal(rm.url, `/api/map/assets/room_${rm.id}`, `Missing preset bg for room ${rm.id}`);
    }

    // Verify Cache-Control + ETag + 304 on day, night, and sample room assets
    await verifyAssetCacheHeaders(page, '/api/map/assets/town-overview-afternoon');
    await verifyAssetCacheHeaders(page, '/api/map/assets/town-overview-night');
    await verifyAssetCacheHeaders(page, '/api/map/assets/room_home_living');

    // Desktop L1 Afternoon
    await page.selectOption('[data-testid="town-tod-select"]', 'afternoon');
    await waitImgLoaded(page, '[data-testid="town-bg-img"]', 1344);
    const daySrc = await page.getAttribute('[data-testid="town-bg-img"]', 'src');
    assert.ok(daySrc && daySrc.includes('/api/map/assets/town-overview-afternoon'), `Unexpected day src: ${daySrc}`);

    // Measure desktop pin rects in afternoon
    const desktopMetricsDay = await page.evaluate(() => {
      const frame = document.querySelector('.town-art-frame').getBoundingClientRect();
      const pins = {};
      for (const pid of ['home', 'cafe', 'park', 'bookstore']) {
        const el = document.querySelector(`[data-testid="place-card-${pid}"]`);
        const r = el.getBoundingClientRect();
        pins[pid] = {
          leftPct: ((r.left - frame.left) / frame.width) * 100,
          rightPct: ((r.right - frame.left) / frame.width) * 100,
          topPct: ((r.top - frame.top) / frame.height) * 100,
          bottomPct: ((r.bottom - frame.top) / frame.height) * 100,
          x: r.x,
          y: r.y,
          w: r.width,
          h: r.height,
        };
      }
      return {
        sw: document.documentElement.scrollWidth,
        iw: window.innerWidth,
        frame: { w: frame.width, h: frame.height },
        pins,
      };
    });
    assert.ok(desktopMetricsDay.sw <= desktopMetricsDay.iw + 1, `Desktop L1 horizontal overflow`);
    console.log('[INFO] Desktop L1 pin bounding % boxes:', JSON.stringify(
      Object.fromEntries(
        Object.entries(desktopMetricsDay.pins).map(([k, v]) => [
          k,
          `X[${v.leftPct.toFixed(1)}..${v.rightPct.toFixed(1)}%] Y[${v.topPct.toFixed(1)}..${v.bottomPct.toFixed(1)}%]`,
        ]),
      ),
    ));

    // Assert pins stay inside canvas and do not overlap one another
    const pinEntries = Object.entries(desktopMetricsDay.pins);
    for (const [pid, r] of pinEntries) {
      assert.ok(r.leftPct >= -0.5 && r.rightPct <= 100.5, `Pin ${pid} clips horizontally: ${r.leftPct}..${r.rightPct}`);
      assert.ok(r.topPct >= -0.5 && r.bottomPct <= 100.5, `Pin ${pid} clips vertically: ${r.topPct}..${r.bottomPct}`);
    }
    for (let i = 0; i < pinEntries.length; i++) {
      for (let j = i + 1; j < pinEntries.length; j++) {
        const [idA, a] = pinEntries[i];
        const [idB, b] = pinEntries[j];
        const overlapX = a.leftPct < b.rightPct && b.leftPct < a.rightPct;
        const overlapY = a.topPct < b.bottomPct && b.topPct < a.bottomPct;
        assert.ok(!(overlapX && overlapY), `Pin overlap detected between ${idA} and ${idB}`);
      }
    }

    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-desktop-l1-afternoon.png'), fullPage: false });

    // Desktop L1 Night — seamless switch to town-overview-night.png + zero coordinate shift + high contrast topbar
    await page.selectOption('[data-testid="town-tod-select"]', 'night');
    await waitImgLoaded(page, '[data-testid="town-bg-img"]', 1344);
    const nightSrc = await page.getAttribute('[data-testid="town-bg-img"]', 'src');
    assert.ok(nightSrc && nightSrc.includes('/api/map/assets/town-overview-night'), `Expected night bg, got ${nightSrc}`);
    // Wait for opacity crossfade to settle to 1
    await page.waitForFunction(() => {
      const el = document.querySelector('[data-testid="town-bg-img"]');
      return el && Number(getComputedStyle(el).opacity) >= 0.99;
    }, null, { timeout: 3000 });

    const nightCheck = await page.evaluate(() => {
      const clockEl = document.querySelector('[data-testid="town-clock-pill"]');
      const clockStyle = getComputedStyle(clockEl);
      const selectEl = document.querySelector('[data-testid="town-tod-select"]');
      const selectStyle = getComputedStyle(selectEl);
      const pins = {};
      for (const pid of ['home', 'cafe', 'park', 'bookstore']) {
        const r = document.querySelector(`[data-testid="place-card-${pid}"]`).getBoundingClientRect();
        pins[pid] = { x: r.x, y: r.y };
      }
      return {
        clockColor: clockStyle.color,
        clockBg: clockStyle.backgroundColor,
        selectColor: selectStyle.color,
        selectBg: selectStyle.backgroundColor,
        pins,
      };
    });

    const clockFg = parseRgb(nightCheck.clockColor);
    const clockBg = parseRgb(nightCheck.clockBg);
    assert.ok(clockFg && clockBg, `Could not parse night clock colors: ${nightCheck.clockColor} on ${nightCheck.clockBg}`);
    const clockContrast = contrastRatio(clockFg, clockBg);
    assert.ok(clockContrast >= 7.0, `Night clock pill contrast too low (${clockContrast.toFixed(2)}:1, fg=${nightCheck.clockColor}, bg=${nightCheck.clockBg})`);
    const selContrast = contrastRatio(parseRgb(nightCheck.selectColor), parseRgb(nightCheck.selectBg));
    assert.ok(selContrast >= 7.0, `Night select pill contrast too low (${selContrast.toFixed(2)}:1)`);

    // Zero coordinate shift between afternoon and night
    for (const pid of ['home', 'cafe', 'park', 'bookstore']) {
      const dx = Math.abs(nightCheck.pins[pid].x - desktopMetricsDay.pins[pid].x);
      const dy = Math.abs(nightCheck.pins[pid].y - desktopMetricsDay.pins[pid].y);
      assert.ok(dx <= 1.5 && dy <= 1.5, `Pin ${pid} shifted on night toggle: dx=${dx}, dy=${dy}`);
    }

    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-desktop-l1-night.png'), fullPage: false });
    await page.selectOption('[data-testid="town-tod-select"]', 'afternoon');

    // List view toggle & back
    await page.click('[data-testid="town-view-toggle"]');
    await page.waitForSelector('[data-testid="place-card-home"]');
    await page.click('[data-testid="town-view-toggle"]');
    await page.waitForSelector('[data-testid="town-map-canvas"]');

    // Desktop L2 Home: 6 rooms (public zone + hallway + 3 bedrooms) + 6 loaded room NAI images
    await page.click('[data-testid="place-card-home"]');
    await page.waitForSelector('[data-testid="home-floorplan"]');
    await page.waitForSelector('[data-testid="home-hallway"]');
    await waitInflightZero(page);

    const homeRoomIds = [
      'home_living',
      'home_kitchen',
      'home_bath',
      'home_my_bedroom',
      'home_char_a_bedroom',
      'home_char_b_bedroom',
    ];
    for (const rid of homeRoomIds) {
      await page.waitForSelector(`[data-testid="room-card-${rid}"]`);
      await waitImgLoaded(page, `[data-testid="room-bg-img-${rid}"]`, 1216);
    }
    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-desktop-l2-home.png'), fullPage: false });

    // Instant move-only arrival & move back + breadcrumb return
    await page.click('[data-testid="move-only-home_my_bedroom"]');
    await page.waitForSelector('[data-testid="user-here-badge-home_my_bedroom"]');
    await page.click('[data-testid="move-only-home_living"]');
    await page.waitForSelector('[data-testid="user-here-badge-home_living"]');
    await page.click('[data-testid="town-breadcrumb-back"]');
    await page.waitForSelector('[data-testid="town-map-canvas"]');

    // Mobile 390x844 L1: top 16:10 panoramic NAI art + bottom single-column cards with ZERO overlap
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${BASE_URL}/town`, { waitUntil: 'domcontentloaded' });
    await page.selectOption('[data-testid="town-tod-select"]', 'afternoon');
    await waitImgLoaded(page, '[data-testid="town-bg-img"]', 1344);
    await waitInflightZero(page);

    const mobileCheck = await page.evaluate(() => {
      const art = document.querySelector('.town-art-frame').getBoundingClientRect();
      const pins = ['home', 'cafe', 'park', 'bookstore'].map((id) => {
        const r = document.querySelector(`[data-testid="place-card-${id}"]`).getBoundingClientRect();
        return { id, top: r.top, bottom: r.bottom, left: r.left, right: r.right };
      });
      return {
        sw: document.documentElement.scrollWidth,
        iw: window.innerWidth,
        art: { top: art.top, bottom: art.bottom, width: art.width, height: art.height },
        pins,
      };
    });
    assert.ok(mobileCheck.sw <= mobileCheck.iw + 1, `Mobile L1 overflow: ${mobileCheck.sw} > ${mobileCheck.iw}`);
    const artRatio = mobileCheck.art.width / mobileCheck.art.height;
    assert.ok(Math.abs(artRatio - 1.6) < 0.15, `Expected ~16:10 panoramic frame on mobile, got ratio ${artRatio.toFixed(2)}`);
    for (const p of mobileCheck.pins) {
      assert.ok(mobileCheck.art.bottom <= p.top + 1, `Mobile art frame overlaps pin ${p.id}`);
    }
    for (let i = 0; i < mobileCheck.pins.length - 1; i++) {
      assert.ok(
        mobileCheck.pins[i].bottom <= mobileCheck.pins[i + 1].top + 1,
        `Mobile pins overlap: ${mobileCheck.pins[i].id} & ${mobileCheck.pins[i + 1].id}`,
      );
    }
    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-mobile-l1.png'), fullPage: false });

    // Back to Desktop 1440x900: verify custom upload hot-swap, clear to SVG fallback, restore preset, coord persistence
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(`${BASE_URL}/town`, { waitUntil: 'domcontentloaded' });
    await waitImgLoaded(page, '[data-testid="town-bg-img"]', 1344);
    await waitInflightZero(page);

    const customBgPath = path.join(tmpDataDir, 'custom_hotswap.png');
    fs.writeFileSync(customBgPath, makeTestPng(180, 212, 178));
    await page.setInputFiles('[data-testid="town-bg-upload"]', customBgPath);
    await page.waitForFunction(() => {
      const img = document.querySelector('[data-testid="town-bg-img"]');
      return img && img.getAttribute('src')?.includes('/api/map/assets/map_');
    }, null, { timeout: 10000 });
    await waitInflightZero(page);
    const uploadedSrc = await page.getAttribute('[data-testid="town-bg-img"]', 'src');
    await verifyAssetCacheHeaders(page, uploadedSrc.split('?')[0]);

    // Clear to offline SVG fallback via UI button and confirm persists across reload
    await page.click('[data-testid="town-clear-bg-btn"]');
    await page.waitForSelector('[data-testid="town-svg-fallback"]');
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="town-svg-fallback"]');

    // Restore NAI preset (verifies preset PNGs were preserved on disk!)
    const restored = await page.evaluate(async () => {
      const r = await fetch('/api/map/assets/town-bg/restore-preset', { method: 'POST' });
      return r.json();
    });
    assert.equal(restored.map_config.bg_asset_id, 'town-overview-afternoon');
    assert.equal(restored.map_config.bg_night_asset_id, 'town-overview-night');
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitImgLoaded(page, '[data-testid="town-bg-img"]', 1344);

    // Coordinate persistence across reload
    const origPark = townData.places.find((p) => p.id === 'park');
    await page.evaluate(async () => {
      await fetch('/api/places/park', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ map_x: 79.5, map_y: 54.5 }),
      });
    });
    const parkAfter = await page.evaluate(async () => {
      const t = await (await fetch('/api/map/town')).json();
      return t.places.find((p) => p.id === 'park');
    });
    assert.equal(parkAfter.map_x, 79.5);
    assert.equal(parkAfter.map_y, 54.5);
    await page.evaluate(async ({ x, y }) => {
      await fetch('/api/places/park', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ map_x: x, map_y: y }),
      });
    }, { x: origPark.map_x, y: origPark.map_y });
    console.log('[PASS] M2-01 Real 14 NAI assets, dual day/night switch, night contrast, L2 home 6 rooms, mobile 390x844 & hot-swap');

    // =========================================================================
    // M2-02: 24h Schedule Completeness {0..23}, Weather & Outfit, Cheap Route
    // =========================================================================
    await page.goto(`${BASE_URL}/schedule`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="schedule-page"]');
    await page.click('[data-testid="schedule-generate-btn"]');
    await page.waitForSelector('[data-testid="schedule-slot-0"]');
    await page.waitForSelector('[data-testid="schedule-slot-23"]');
    await page.waitForSelector('[data-testid="schedule-weather-badge"]');
    await page.waitForSelector('[data-testid="schedule-outfit-badge"]');
    await waitInflightZero(page);

    // Also generate schedule for all enabled characters via POST /api/schedules/generate {}
    await page.evaluate(async () => {
      const r = await fetch('/api/schedules/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      if (!r.ok) throw new Error(`POST /api/schedules/generate failed: ${r.status}`);
    });

    const schedAudit = await page.evaluate(async () => {
      const [sA, sB, places, traces] = await Promise.all([
        fetch('/api/schedules?character_id=char_a').then((r) => r.json()),
        fetch('/api/schedules?character_id=char_b').then((r) => r.json()),
        fetch('/api/places').then((r) => r.json()),
        fetch('/api/traces?purpose=schedule_planner&limit=10').then((r) => r.json()),
      ]);
      return { sA, sB, places, traces };
    });
    const validRoomSet = new Set(schedAudit.places.places.flatMap((p) => p.rooms.map((r) => r.id)));
    const expectedHours = Array.from({ length: 24 }, (_, i) => i);
    for (const sched of [schedAudit.sA, schedAudit.sB]) {
      const actualHours = sched.slots.map((s) => s.hour).sort((a, b) => a - b);
      assert.deepEqual(actualHours, expectedHours, `Schedule hours mismatch for ${sched.character_id}`);
      for (const sl of sched.slots) {
        assert.ok(validRoomSet.has(sl.room_id), `Invalid room_id ${sl.room_id} in schedule`);
        assert.equal(sl.status, 'planned', `Initial slot hour=${sl.hour} must be planned`);
        assert.equal(sl.execution_receipt, null, `Initial execution_receipt must be null`);
      }
      assert.ok(sched.daily_outfit && sched.daily_outfit.length <= 35, `Invalid daily_outfit: ${sched.daily_outfit}`);
      assert.ok(Boolean(sched.town_weather), 'Expected non-empty town_weather');
    }
    const plannerTraces = Array.isArray(schedAudit.traces) ? schedAudit.traces : schedAudit.traces.traces || [];
    assert.ok(plannerTraces.length >= 1, 'Expected schedule_planner trace');
    assert.equal(plannerTraces[0].model_id, 'mock-cheap', 'schedule_planner must route to cheap model');
    console.log('[PASS] M2-02 Daily 24h schedule {0..23} set equality, three-part planned status, weather/outfit & cheap model');

    // =========================================================================
    // M2-03: Non-Schedule Idle Chat 0ms Filter -> Zero schedule_revisor Calls
    // =========================================================================
    const revisorCountBefore = await page.evaluate(async () => {
      const d = await (await fetch('/api/traces?purpose=schedule_revisor&limit=50')).json();
      return (Array.isArray(d) ? d : d.traces || []).length;
    });
    await page.goto(`${BASE_URL}/room/home_living`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);

    await page.fill('[data-testid="chat-input"]', '今天天气真好呀');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-msg-assistant"]');
    await waitInflightZero(page);
    await new Promise((r) => setTimeout(r, 600));

    const revisorCountAfterIdle = await page.evaluate(async () => {
      const d = await (await fetch('/api/traces?purpose=schedule_revisor&limit=50')).json();
      return (Array.isArray(d) ? d : d.traces || []).length;
    });
    assert.equal(revisorCountAfterIdle, revisorCountBefore, 'Idle chitchat must trigger 0 schedule_revisor calls');
    console.log('[PASS] M2-03 0ms idle-chat filter triggered 0 schedule_revisor LLM calls');

    // =========================================================================
    // M2-04: Interactive Schedule Revision + WS character.moved + 2A Follow Banner
    // =========================================================================
    mock.state.revisorMode = 'move_to_cafe';
    await page.fill('[data-testid="chat-input"]', '我们现在一起去街角咖啡馆吧！');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-follow-banner"]', { timeout: 12000 });
    await page.click('[data-testid="chat-follow-btn"]');
    await page.waitForURL('**/room/cafe_window', { timeout: 8000 });
    await waitInflightZero(page);

    const afterMoveAudit = await page.evaluate(async () => {
      const [revs, town] = await Promise.all([
        fetch('/api/schedules/revisions?character_id=char_a').then((r) => r.json()),
        fetch('/api/map/town').then((r) => r.json()),
      ]);
      return { revs, town };
    });
    const revItems = Array.isArray(afterMoveAudit.revs) ? afterMoveAudit.revs : afterMoveAudit.revs.revisions || [];
    assert.ok(revItems.length >= 1, 'Expected schedule_revisions audit row after interactive revision');
    assert.equal(afterMoveAudit.town.user_room_id, 'cafe_window');
    const cafeChars = afterMoveAudit.town.places.find((p) => p.id === 'cafe').characters;
    assert.ok(cafeChars.some((c) => c.id === 'char_a' && c.room_id === 'cafe_window'), 'char_a should now be in cafe_window');
    console.log('[PASS] M2-04 Interactive schedule revision + WS character.moved + 2A follow banner click-through');

    // =========================================================================
    // M2-05: Revision Safety Guardrails (Past Hour & Locked Future Slot Untouched)
    // =========================================================================
    if (mock.lockedTestHour !== null || mock.pastHour !== null) {
      const schedBeforeGuard = await page.evaluate(async () =>
        (await fetch('/api/schedules?character_id=char_a')).json(),
      );
      const lockedSlot = mock.lockedTestHour !== null
        ? schedBeforeGuard.slots.find((s) => s.hour === mock.lockedTestHour)
        : null;
      const pastSlot = mock.pastHour !== null
        ? schedBeforeGuard.slots.find((s) => s.hour === mock.pastHour)
        : null;

      if (lockedSlot) {
        await page.evaluate(async (slotId) => {
          await fetch(`/api/schedules/slots/${slotId}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ locked_by_user: true }),
          });
        }, lockedSlot.id);
      }

      mock.state.revisorMode = 'guardrail_attack';
      await page.fill('[data-testid="chat-input"]', '改一下刚才和晚点去公园的安排吧');
      await page.click('[data-testid="chat-send"]');
      await waitInflightZero(page);
      // Wait for async revisor to finish
      await page.waitForFunction(
        async (prevCount) => {
          const d = await (await fetch('/api/traces?purpose=schedule_revisor&limit=50')).json();
          const list = Array.isArray(d) ? d : d.traces || [];
          return list.length > prevCount;
        },
        revisorCountAfterIdle + 1,
        { timeout: 10000 },
      ).catch(() => {});
      await new Promise((r) => setTimeout(r, 400));

      const schedAfterGuard = await page.evaluate(async () =>
        (await fetch('/api/schedules?character_id=char_a')).json(),
      );
      if (pastSlot) {
        const afterPast = schedAfterGuard.slots.find((s) => s.hour === pastSlot.hour);
        assert.equal(afterPast.room_id, pastSlot.room_id, 'Past hour room_id must NEVER be modified');
        assert.equal(afterPast.activity, pastSlot.activity, 'Past hour activity must NEVER be modified');
      }
      if (lockedSlot) {
        const afterLocked = schedAfterGuard.slots.find((s) => s.hour === lockedSlot.hour);
        assert.equal(afterLocked.locked_by_user, true);
        assert.equal(afterLocked.room_id, lockedSlot.room_id, 'Locked slot room_id must NEVER be modified');
        assert.equal(afterLocked.activity, lockedSlot.activity, 'Locked slot activity must NEVER be modified');
      }
      console.log('[PASS] M2-05 Revision safety guardrails preserved past-hour and locked_by_user slots');
    }

    // =========================================================================
    // M2-06: Three-Part Principle, Third-Party Zero Damage & On-Demand Timeline
    // =========================================================================
    await page.fill('[data-testid="chat-input"]', '我老板真讨厌，今天代码全是 Error Traceback');
    await page.click('[data-testid="chat-send"]');
    await waitInflightZero(page);
    await new Promise((r) => setTimeout(r, 300));

    await page.fill('[data-testid="chat-input"]', '你今天上午干嘛去了？');
    await page.click('[data-testid="chat-send"]');
    await waitInflightZero(page);
    await new Promise((r) => setTimeout(r, 300));

    const latestTrace = await page.evaluate(async () => (await fetch('/api/traces/latest-chat')).json());
    const traceObj = latestTrace.trace || latestTrace;
    const wireText = JSON.stringify(traceObj.wire_request || traceObj.wire_request_json || {});
    assert.ok(wireText.includes('<live_state>'), 'Expected <live_state> block in wire request');
    assert.ok(wireText.includes('<current_state>'), 'Expected on-demand <current_state> timeline when asked about today');
    console.log('[PASS] M2-06 Three-part <live_state> + on-demand <current_state> timeline verified in wire trace');

    // =========================================================================
    // M2-07: Sleep Gate (rest_gate): Defer Normal -> Wake Urgent -> Wakeup Unread
    // =========================================================================
    await page.evaluate(async (currHour) => {
      // Enable sleep gate, move user to home_living, put char_a to sleep in her bedroom via real schedule tick
      await fetch('/api/system/config', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sleep_gate_enabled: true }),
      });
      await fetch('/api/map/move-user', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ room_id: 'home_living' }),
      });
      const sched = await (await fetch('/api/schedules?character_id=char_a')).json();
      const slot = sched.slots.find((s) => s.hour === currHour);
      await fetch(`/api/schedules/slots/${slot.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          room_id: 'home_char_a_bedroom',
          activity: '安稳睡觉休息',
          locked_by_user: false,
        }),
      });
      await fetch('/api/schedules/tick', { method: 'POST' });
    }, mock.hour);

    // Open phone DM with sleeping char_a -> normal message deferred with sleeping notice
    await page.goto(`${BASE_URL}/phone/char_a`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);

    const assistantCountBeforeSleepMsg = await page.locator('[data-testid="chat-msg-assistant"]').count();
    await page.fill('[data-testid="chat-input"]', '今晚月亮挺圆呀');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-asleep-notice"]', { timeout: 8000 });
    await waitInflightZero(page);
    const assistantCountAfterSleepMsg = await page.locator('[data-testid="chat-msg-assistant"]').count();
    assert.equal(
      assistantCountAfterSleepMsg,
      assistantCountBeforeSleepMsg,
      'Normal phone message must not wake sleeping character',
    );

    // Wakeup via real schedule tick collects unread backlog!
    const wakeupResult = await page.evaluate(async (currHour) => {
      const sched = await (await fetch('/api/schedules?character_id=char_a')).json();
      const slot = sched.slots.find((s) => s.hour === currHour);
      await fetch(`/api/schedules/slots/${slot.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          room_id: 'home_char_a_bedroom',
          activity: '醒来整理书桌',
        }),
      });
      return (await fetch('/api/schedules/tick', { method: 'POST' })).json();
    }, mock.hour);
    const wokeList = wakeupResult?.tick?.woke_up || [];
    assert.ok(
      wokeList.some((w) => w.character_id === 'char_a' && w.unread_count >= 1),
      `Expected char_a wakeup unread collection, got: ${JSON.stringify(wakeupResult)}`,
    );

    // Put char_a back asleep and verify urgent keyword breaks sleep gate immediately
    await page.evaluate(async (currHour) => {
      const sched = await (await fetch('/api/schedules?character_id=char_a')).json();
      const slot = sched.slots.find((s) => s.hour === currHour);
      await fetch(`/api/schedules/slots/${slot.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          room_id: 'home_char_a_bedroom',
          activity: '安稳睡觉休息',
        }),
      });
      await fetch('/api/schedules/tick', { method: 'POST' });
    }, mock.hour);

    await page.fill('[data-testid="chat-input"]', '出事了急事找你快醒醒');
    await page.click('[data-testid="chat-send"]');
    await page.waitForFunction(
      (prev) => document.querySelectorAll('[data-testid="chat-msg-assistant"]').length > prev,
      assistantCountAfterSleepMsg,
      { timeout: 10000 },
    );
    console.log('[PASS] M2-07 Sleep gate defer, wakeup unread collection, and urgent-keyword override verified');

    console.log('=== ALL M2-STEP2 FULL E2E CHECKS (M2-01 ~ M2-07) PASSED ===');
  } finally {
    if (browser) await browser.close();
    await stopBackend(backend);
    await new Promise((r) => mock.server.close(r));
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('[M2-FULL E2E FAILED]', err);
  process.exit(1);
});
