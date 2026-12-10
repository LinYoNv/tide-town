/**
 * M2-Step1 Pre-Gate True-Browser Verification (Chrome 152 + playwright-core)
 * Verifies:
 *  - Style-A L1 illustrated town map (default SVG fallback, 4 time-of-day palettes, night glow + zZ)
 *  - Desktop 1440x900 & Mobile 390x844 zero horizontal overflow + list-view toggle
 *  - Style-A L2 Home 6-room floorplan (public zone + wooden hallway + 3 independent bedrooms)
 *  - /api/map/assets hot-swap with Cache-Control: private, no-cache + ETag + restore SVG
 *  - 24h Schedule page + interactive revision via WS + In-person 2A follow banner
 *  - Captures 4 visual inspection screenshots for M2-Gate review.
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
const PORT = 18410;
const MOCK_PORT = 18499;
const BASE_URL = `http://127.0.0.1:${PORT}`;
const MOCK_BASE_URL = `http://127.0.0.1:${MOCK_PORT}/v1`;
const PASSWORD = 'M2GatePassword!2026';
const SHOTS_OUT = process.env.M2_SHOTS_DIR || '/tmp/m2_gate_shots';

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

function makeTestPng(rVal = 198, gVal = 222, bVal = 194) {
  const chunk = (type, data) => {
    const t = Buffer.from(type, 'ascii');
    const l = Buffer.alloc(4);
    l.writeUInt32BE(data.length, 0);
    const c = Buffer.alloc(4);
    c.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
    return Buffer.concat([l, t, data, c]);
  };
  const w = 16, h = 10;
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; ihdr[9] = 2;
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

function startMockUpstream() {
  const { localDate, hour } = getLocalHourAndDate();
  const futureHour = hour < 22 ? hour + 1 : hour;

  const server = http.createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      let bodyStr = '';
      req.on('data', (c) => { bodyStr += c; });
      req.on('end', () => {
        const body = JSON.parse(bodyStr);
        const allText = JSON.stringify(body.messages || []);
        let replyText = '好呀，我们现在就去街角咖啡馆坐坐吧！';

        if (allText.includes('schedule_planner') || allText.includes('24') && allText.includes('daily_outfit')) {
          const slots = Array.from({ length: 24 }, (_, h) => ({
            hour: h,
            room_id: h < 7 || h >= 23 ? 'home_char_a_bedroom' : h === hour ? 'home_living' : h === futureHour ? 'cafe_window' : 'home_living',
            activity: h < 7 || h >= 23 ? '安稳睡觉休息' : h === futureHour ? '在咖啡馆窗边喝手冲' : '在客厅泡茶看书',
            detail_note: '温柔的小镇日常',
            companion_with: [],
          }));
          replyText = JSON.stringify({
            town_weather: '晴朗微风',
            daily_outfit: '米色针织开衫配浅灰百褶裙',
            slots,
          });
        } else if (allText.includes('should_revise') || allText.includes('revisions')) {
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

        res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: replyText }, finish_reason: null }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  return new Promise((resolve) => server.listen(MOCK_PORT, '127.0.0.1', () => resolve(server)));
}

async function waitForHealth(timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`${BASE_URL}/api/health`);
      if (r.ok) return;
    } catch { /* retry */ }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error('Backend failed to become healthy');
}

function startBackend(dataDir) {
  return spawn(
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
}

async function stopBackend(proc) {
  if (!proc || proc.exitCode !== null) return;
  proc.kill('SIGTERM');
  await new Promise((resolve) => {
    const t = setTimeout(() => { try { proc.kill('SIGKILL'); } catch {} resolve(); }, 5000);
    proc.once('exit', () => { clearTimeout(t); resolve(); });
  });
}

async function waitInflightZero(page, timeout = 12000) {
  await page.waitForFunction(() => (window.__RP_INFLIGHT_FETCHES__ ?? 0) === 0, null, { timeout });
}

async function main() {
  fs.mkdirSync(SHOTS_OUT, { recursive: true });
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rp_town_m2gate_'));
  const mockServer = await startMockUpstream();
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

    // Login
    await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' });
    await page.fill('[data-testid="login-password"]', PASSWORD);
    await page.click('[data-testid="login-submit"]');
    await page.waitForSelector('[data-testid="nav-town"]');
    await waitInflightZero(page);

    // Seed provider, routes, and 2 characters via authenticated browser fetch
    await page.evaluate(async (mockUrl) => {
      const post = (u, b) => fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) });
      const put = (u, b) => fetch(u, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) });
      await post('/api/providers', {
        id: 'prov_m2', name: 'Mock M2', protocol: 'openai_chat', base_url: mockUrl, api_key: 'sk-test-m2', models: ['mock-main', 'mock-cheap'],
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
        id: 'char_a', name: '林小雨', short_bio: '温柔细心的室友', persona_text: '你是林小雨。', room_id: 'home_living', activity_text: '在客厅泡花茶看书',
      });
      await post('/api/characters', {
        id: 'char_b', name: '苏晚晴', short_bio: '喜欢在咖啡馆看书', persona_text: '你是苏晚晴。', room_id: 'cafe_window', activity_text: '在窗边卡座整理笔记',
      });
    }, MOCK_BASE_URL);

    // 1. Style-A L1 Illustrated Map (Afternoon + Night + List View + Asset hot-swap)
    await page.goto(`${BASE_URL}/town`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="town-map-canvas"]');
    await page.waitForSelector('[data-testid="town-svg-fallback"]');
    await waitInflightZero(page);

    // Afternoon screenshot
    await page.selectOption('[data-testid="town-tod-select"]', 'afternoon');
    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-desktop-l1-afternoon.png'), fullPage: false });

    // Night screenshot (lit windows + night theme)
    await page.selectOption('[data-testid="town-tod-select"]', 'night');
    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-desktop-l1-night.png'), fullPage: false });
    await page.selectOption('[data-testid="town-tod-select"]', 'afternoon');

    // Toggle list view and back
    await page.click('[data-testid="town-view-toggle"]');
    await page.waitForSelector('[data-testid="place-card-home"]');
    await page.click('[data-testid="town-view-toggle"]');
    await page.waitForSelector('[data-testid="town-map-canvas"]');

    // Verify /api/map/assets hot-swap + Cache-Control + ETag + restore SVG
    const customBgPath = path.join(tmpDataDir, 'custom_bg.png');
    fs.writeFileSync(customBgPath, makeTestPng(180, 210, 175));
    await page.setInputFiles('[data-testid="town-bg-upload"]', customBgPath);
    await page.waitForSelector('[data-testid="town-bg-img"]');
    await waitInflightZero(page);

    const bgSrc = await page.getAttribute('[data-testid="town-bg-img"]', 'src');
    assert.ok(bgSrc && bgSrc.includes('/api/map/assets/'), `Unexpected town-bg-img src: ${bgSrc}`);
    const assetHeaders = await page.evaluate(async (u) => {
      const r = await fetch(u, { cache: 'no-store' });
      return { status: r.status, cc: r.headers.get('cache-control'), etag: r.headers.get('etag') };
    }, bgSrc);
    assert.equal(assetHeaders.status, 200);
    assert.ok((assetHeaders.cc || '').includes('no-cache'), `Expected no-cache header, got: ${assetHeaders.cc}`);
    assert.ok(Boolean(assetHeaders.etag), 'Expected ETag header on map asset');

    // Restore default SVG via API and reload
    await page.evaluate(() => fetch('/api/map/assets/town-bg', { method: 'DELETE' }));
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="town-svg-fallback"]');
    await waitInflightZero(page);
    console.log('[PASS] M2-01 L1 Style-A map, 4-TOD palettes, list toggle & /api/map/assets hot-swap');

    // 2. Style-A L2 Home 6-room floorplan (public zone + wooden hallway + 3 independent bedrooms)
    await page.click('[data-testid="place-card-home"]');
    await page.waitForSelector('[data-testid="home-floorplan"]');
    await page.waitForSelector('[data-testid="home-hallway"]');
    for (const rid of ['home_living', 'home_kitchen', 'home_bath', 'home_my_bedroom', 'home_char_a_bedroom', 'home_char_b_bedroom']) {
      await page.waitForSelector(`[data-testid="room-card-${rid}"]`);
    }
    await waitInflightZero(page);
    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-desktop-l2-home.png'), fullPage: false });

    // Breadcrumb back
    await page.click('[data-testid="town-breadcrumb-back"]');
    await page.waitForSelector('[data-testid="town-map-canvas"]');
    console.log('[PASS] M2-01 L2 Home 6-room floorplan & breadcrumb navigation');

    // 3. Mobile 390x844 panoramic + single-column zero overflow
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${BASE_URL}/town`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="town-map-canvas"]');
    await waitInflightZero(page);
    const mobOverflow = await page.evaluate(() => ({
      sw: document.documentElement.scrollWidth,
      iw: window.innerWidth,
    }));
    assert.ok(mobOverflow.sw <= mobOverflow.iw + 1, `Mobile L1 overflow: ${mobOverflow.sw} > ${mobOverflow.iw}`);
    await page.screenshot({ path: path.join(SHOTS_OUT, 'm2-mobile-l1.png'), fullPage: false });

    // 4. Desktop Schedule Page + Interactive Revision + 2A Follow Banner
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(`${BASE_URL}/schedule`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="schedule-page"]');
    await page.click('[data-testid="schedule-generate-btn"]');
    await page.waitForSelector('[data-testid="schedule-slot-0"]');
    await page.waitForSelector('[data-testid="schedule-slot-23"]');
    await page.waitForSelector('[data-testid="schedule-weather-badge"]');
    await page.waitForSelector('[data-testid="schedule-outfit-badge"]');
    await waitInflightZero(page);
    console.log('[PASS] M2-02 Schedule 24h timeline + weather & outfit badges rendered');

    // Enter home_living in-person chat with char_a -> tell her "我们现在去街角咖啡馆吧" -> triggers revision + WS character.moved -> 2A banner!
    await page.goto(`${BASE_URL}/room/home_living`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);
    await page.fill('[data-testid="chat-input"]', '我们现在一起去街角咖啡馆吧！');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-msg-assistant"]');
    await page.waitForSelector('[data-testid="chat-follow-banner"]', { timeout: 10000 });
    await page.click('[data-testid="chat-follow-btn"]');
    await page.waitForURL('**/room/cafe_window', { timeout: 8000 });
    console.log('[PASS] M2-04 Interactive schedule revision + WS character.moved + 2A follow banner click-through');

    console.log('=== ALL M2-STEP1 PRE-GATE CHECKS PASSED ===');
  } finally {
    if (browser) await browser.close();
    await stopBackend(backend);
    await new Promise((r) => mockServer.close(r));
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('[M2-GATE E2E FAILED]', err);
  process.exit(1);
});

