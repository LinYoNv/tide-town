/**
 * M1 True-Browser E2E Acceptance Suite (Chrome 152 + playwright-core)
 * Covers ACCEPTANCE.md M1-01 ~ M1-12 (including cross-restart recall, dual viewports,
 * honest error UI, same-room phone guard, character isolation, prompt inspector & slots).
 *
 * Uses local mock OpenAI SSE server (127.0.0.1:18499) for deterministic UI scenarios;
 * real upstream streaming & vision is separately verified live.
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
const PASSWORD = 'E2eStrongPassword!2026';

function crc32(buf) {
  if (typeof zlib.crc32 === 'function') {
    return zlib.crc32(buf) >>> 0;
  }
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (3988292384 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeRealPngBuffer() {
  const chunk = (type, data) => {
    const typeBuf = Buffer.from(type, 'ascii');
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
    return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(8, 0);
  ihdr.writeUInt32BE(8, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const rows = [];
  for (let y = 0; y < 8; y++) {
    rows.push(Buffer.from([0, ...Array(8 * 3).fill(0).map((_, i) => (i % 3 === 0 ? 220 : 40))]));
  }
  const idat = zlib.deflateSync(Buffer.concat(rows));
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function startMockUpstream() {
  const capturedRequests = [];
  let regenCount = 0;
  let nextMode = 'normal';

  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok', upstream_base_url: 'http://127.0.0.1:2048/v1' }));
      return;
    }
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        object: 'list',
        data: [
          { id: 'mock-rp-main' },
          { id: 'mock-cheap-flash' },
        ],
      }));
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      let bodyStr = '';
      req.on('data', (c) => { bodyStr += c; });
      req.on('end', () => {
        const body = JSON.parse(bodyStr);
        capturedRequests.push(body);
        const allText = JSON.stringify(body.messages || []);
        const lastMsg = (body.messages || []).slice().reverse().find((m) => m.role === 'user');
        const lastUserText = JSON.stringify(lastMsg ? lastMsg.content : '');

        if (nextMode === 'pseudo_error') {
          nextMode = 'normal';
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'ProviderAPIError: simulated upstream fault' } }] })}\n\n`);
          res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\n`);
          res.write('data: [DONE]\n\n');
          res.end();
          return;
        }

        let reply = '嗯，我听见啦。';
        const thought = '心里轻轻记下刚才聊的事。';
        if (lastUserText.includes('什么糖')) {
          if (allText.includes('蓝草莓糖')) {
            reply = '你刚才在客厅告诉我，你藏了一颗蓝草莓糖呀！';
          } else {
            reply = '什么糖呀？我完全没听你提起过呢。';
          }
        } else if (lastUserText.includes('蓝草莓糖')) {
          reply = '好呀，我牢牢记住你藏了一颗蓝草莓糖。';
        } else if (lastUserText.includes('暗号木星')) {
          reply = '收到暗号木星！';
        } else if (lastUserText.includes('重说测试')) {
          regenCount += 1;
          reply = `这是重说版本第${regenCount}版回复。`;
        } else if (lastUserText.includes('image_url')) {
          reply = '我看到你发的这张红色小图啦！';
        }

        res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: thought }, finish_reason: null }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: reply }, finish_reason: null }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 90, completion_tokens: 20, total_tokens: 110 } })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      });
      return;
    }
    res.writeHead(404);
    res.end('not found');
  });

  return new Promise((resolve) => {
    server.listen(MOCK_PORT, '127.0.0.1', () => {
      resolve({
        server,
        capturedRequests,
        setNextMode: (m) => { nextMode = m; },
      });
    });
  });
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
  throw new Error('Backend failed to start within timeout');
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
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  let logs = '';
  proc.stdout.on('data', (d) => { logs += d.toString(); });
  proc.stderr.on('data', (d) => { logs += d.toString(); });
  return { proc, getLogs: () => logs };
}

async function stopBackend(proc) {
  if (!proc || proc.exitCode !== null) return;
  proc.kill('SIGTERM');
  await new Promise((resolve) => {
    const t = setTimeout(() => {
      try { proc.kill('SIGKILL'); } catch { /* ignore */ }
      resolve();
    }, 5000);
    proc.once('exit', () => { clearTimeout(t); resolve(); });
  });
}

async function waitInflightZero(page, timeout = 12000) {
  await page.waitForFunction(
    () => (window.__RP_INFLIGHT_FETCHES__ ?? 0) === 0,
    null,
    { timeout },
  );
}

async function main() {
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rp_town_e2e_'));
  const shotsDir = path.join(tmpDataDir, 'shots');
  fs.mkdirSync(shotsDir, { recursive: true });
  const mock = await startMockUpstream();
  let backend = startBackend(tmpDataDir);
  let browser = null;

  try {
    await waitForHealth();
    console.log('[E2E] Backend started on', BASE_URL);

    browser = await chromium.launch({
      executablePath: CHROME_PATH,
      headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage'],
    });

    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    // --- M1-01: Fail-Closed Login Gate + Login + Refresh closes overlay ---
    await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="login-gate"]');
    await page.waitForSelector('[data-testid="login-password"]');

    // Wrong password rejected
    await page.fill('[data-testid="login-password"]', 'wrong-pass');
    await page.click('[data-testid="login-submit"]');
    await page.waitForSelector('[data-testid="login-error"]');

    // Correct password enters app
    await page.fill('[data-testid="login-password"]', PASSWORD);
    await page.click('[data-testid="login-submit"]');
    await page.waitForSelector('[data-testid="nav-town"]');
    await waitInflightZero(page);

    // Refresh must explicitly close login gate (not lock out authenticated user)
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="nav-town"]');
    await waitInflightZero(page);
    assert.equal(await page.locator('[data-testid="login-gate"]').count(), 0, 'Login gate stayed open after refresh!');
    console.log('[PASS] M1-01 Fail-Closed login + refresh cookie session');

    // --- M1-03 & M1-04: Providers (custom tunnel mode, encrypted key, probe no-write, chat_main + utility_default) ---
    await page.click('[data-testid="nav-settings"]');
    await page.waitForSelector('[data-testid="provider-add-btn"]');
    await waitInflightZero(page);

    // Open provider form, fill local mock upstream URL, enable tunnel-compat mode, save with fictional key sk-test-secret-9988
    await page.click('[data-testid="provider-add-btn"]');
    await page.waitForSelector('[data-testid="provider-form"]');
    await page.fill('[data-testid="provider-input-name"]', '主对话模拟中转');
    await page.fill('[data-testid="provider-input-baseurl"]', MOCK_BASE_URL);
    await page.fill('[data-testid="provider-input-apikey"]', 'sk-test-secret-9988');
    await page.check('[data-testid="provider-input-aether"]');
    assert.equal(await page.isChecked('[data-testid="provider-input-aether"]'), true);
    await page.click('[data-testid="provider-submit-btn"]');
    await page.waitForSelector('[data-testid="toast-success"]');
    await waitInflightZero(page);

    // Verify zero plaintext key in page HTML & DB binary file
    const pageHtml = await page.content();
    assert.equal(pageHtml.includes('sk-test-secret-9988'), false, 'Plaintext API key visible in DOM!');
    const dbBytes = fs.readFileSync(path.join(tmpDataDir, 'rp_town.db'));
    assert.equal(dbBytes.includes(Buffer.from('sk-test-secret-9988')), false, 'Plaintext API key found in SQLite binary!');

    // Add second cheap utility provider
    await page.click('[data-testid="provider-add-btn"]');
    await page.fill('[data-testid="provider-input-name"]', '便宜小模型供应商');
    await page.fill('[data-testid="provider-input-baseurl"]', MOCK_BASE_URL);
    await page.fill('[data-testid="provider-input-apikey"]', 'sk-cheap-key-1122');
    await page.fill('[data-testid="provider-input-models"]', 'mock-cheap-flash');
    await page.click('[data-testid="provider-submit-btn"]');
    await waitInflightZero(page);

    // Find first provider id via API and click Probe WITHOUT saving -> reload -> verify models_json still empty
    const providersList = await page.evaluate(async () => (await fetch('/api/providers')).json());
    const mainProv = (providersList.providers || providersList).find((p) => p.name === '主对话模拟中转');
    const cheapProv = (providersList.providers || providersList).find((p) => p.name === '便宜小模型供应商');
    assert.ok(mainProv && cheapProv, 'Both providers should exist');
    assert.equal(mainProv.models.length, 0);

    await page.click(`[data-testid="provider-probe-${mainProv.id}"]`);
    await page.waitForSelector(`[data-testid="provider-probe-panel-${mainProv.id}"]`);
    await waitInflightZero(page);

    // Reload without clicking save models -> DB models must remain empty!
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector(`[data-testid="provider-card-${mainProv.id}"]`);
    await waitInflightZero(page);
    const providersAfterReload = await page.evaluate(async () => (await fetch('/api/providers')).json());
    const mainProvAfter = (providersAfterReload.providers || providersAfterReload).find((p) => p.id === mainProv.id);
    assert.equal(mainProvAfter.models.length, 0, 'M1-04 FAILED: probe mutated DB without save!');

    // Now probe again, check mock-rp-main, and explicitly save
    await page.click(`[data-testid="provider-probe-${mainProv.id}"]`);
    await page.waitForSelector(`[data-testid="provider-probe-panel-${mainProv.id}"]`);
    await page.locator(`[data-testid="provider-probe-panel-${mainProv.id}"] label`, { hasText: 'mock-rp-main' }).click();
    await page.click(`[data-testid="provider-save-models-${mainProv.id}"]`);
    await waitInflightZero(page);

    // Configure unique chat_main & utility_default + apply-utility-default
    await page.selectOption('[data-testid="route-provider-chat_main"]', mainProv.id);
    await page.fill('[data-testid="route-model-chat_main"]', 'mock-rp-main');
    await page.selectOption('[data-testid="route-provider-utility_default"]', cheapProv.id);
    await page.fill('[data-testid="route-model-utility_default"]', 'mock-cheap-flash');
    await page.click('[data-testid="apply-utility-default"]');
    await waitInflightZero(page);

    const routesCheck = await page.evaluate(async () => (await fetch('/api/model-routes')).json());
    const routesArr = routesCheck.routes || routesCheck;
    const chatMainRoute = routesArr.find((r) => r.purpose === 'chat_main');
    const schedRoute = routesArr.find((r) => r.purpose === 'schedule_revisor');
    assert.equal(chatMainRoute.provider_id, mainProv.id);
    assert.equal(chatMainRoute.model_id, 'mock-rp-main');
    assert.equal(schedRoute.provider_id, cheapProv.id);
    assert.equal(schedRoute.model_id, 'mock-cheap-flash');
    console.log('[PASS] M1-03 & M1-04 encrypted keys, probe read-only, chat_main + utility_default split');

    // --- M1-07: Honest UI on 500 error (NEVER show toast-success!) ---
    await page.click('[data-testid="settings-tab-profile"]');
    await page.waitForSelector('[data-testid="user-persona-name"]');
    await waitInflightZero(page);

    // Dismiss existing toasts first
    await page.evaluate(() => {
      document.querySelectorAll('[data-testid="toast-success"] button').forEach((b) => b.click());
    });

    await page.route('**/api/system/config', (route) => {
      if (route.request().method() === 'PUT') {
        return route.fulfill({
          status: 500,
          contentType: 'application/json',
          body: JSON.stringify({ error: { code: 'ERR_SIMULATED_500', message: '模拟服务端故障' } }),
        });
      }
      return route.continue();
    });
    await page.fill('[data-testid="user-persona-name"]', '阿辰');
    await page.click('[data-testid="save-profile-prefs"]');
    await page.waitForSelector('[data-testid="toast-error"]');
    assert.equal(await page.locator('[data-testid="toast-success"]').count(), 0, 'M1-07 FAILED: showed success toast on 500!');
    const errToastTxt = await page.locator('[data-testid="toast-error"]').first().innerText();
    assert.ok(errToastTxt.includes('ERR_SIMULATED_500'), `Expected error code in toast, got: ${errToastTxt}`);
    await page.unroute('**/api/system/config');
    console.log('[PASS] M1-07 honest error UI (500 never shows fake success)');

    // --- M1-08 & M1-09 setup: save User Persona, Town World, Room Desc, Characters A & B ---
    await page.fill('[data-testid="user-persona-name"]', '阿辰');
    await page.fill('[data-testid="user-persona-desc"]', '住在小镇里的温和程序员，喜欢喝热拿铁。');
    await page.fill('[data-testid="settings-town-world-prompt"]', '这是一个四季分明、步调缓慢的温暖海边小镇。');
    await page.click('[data-testid="save-profile-prefs"]');
    await page.waitForSelector('[data-testid="toast-success"]');
    await waitInflightZero(page);

    await page.fill('[data-testid="room-desc-input-home_living"]', '午后阳光洒满原木茶几的暖色客厅。');
    await page.click('[data-testid="room-save-home_living"]');
    await waitInflightZero(page);

    // Create Characters A (home_living) & B (cafe_window); assert NO per-character model override field
    await page.click('[data-testid="nav-characters"]');
    await page.waitForSelector('[data-testid="character-add-btn"]');
    await waitInflightZero(page);
    await page.click('[data-testid="character-add-btn"]');
    await page.waitForSelector('[data-testid="character-form"]');
    const charFormText = await page.locator('[data-testid="character-form"]').innerText();
    assert.equal(charFormText.includes('模型覆盖'), false, 'Character form must not have per-character model override');

    const verbatimPersona = '\n  你是林小雨，温柔细心。称呼用户为{{user}}。  ';
    await page.fill('[data-testid="char-input-name"]', '林小雨');
    await page.fill('[data-testid="char-input-shortbio"]', '温柔细心的室友');
    await page.selectOption('[data-testid="char-input-room"]', 'home_living');
    await page.fill('[data-testid="char-input-persona"]', verbatimPersona);
    await page.click('[data-testid="char-submit-btn"]');
    await waitInflightZero(page);

    await page.click('[data-testid="character-add-btn"]');
    await page.waitForSelector('[data-testid="character-form"]');
    await page.fill('[data-testid="char-input-name"]', '苏晚晴');
    await page.fill('[data-testid="char-input-shortbio"]', '喜欢在咖啡馆看书的朋友');
    await page.selectOption('[data-testid="char-input-room"]', 'cafe_window');
    await page.fill('[data-testid="char-input-persona"]', '你是苏晚晴，安静理性的朋友。');
    await page.click('[data-testid="char-submit-btn"]');
    await waitInflightZero(page);

    const charsRes = await page.evaluate(async () => (await fetch('/api/characters')).json());
    const charsArr = charsRes.characters || charsRes;
    const charA = charsArr.find((c) => c.name === '林小雨');
    const charB = charsArr.find((c) => c.name === '苏晚晴');
    assert.equal(charA.persona_text, verbatimPersona, 'M1-08 FAILED: persona_text trimmed or altered!');

    // --- M1-10 + M1-09: In-person chat with char A in home_living, then inspect Prompt top-level tab ---
    await page.click('[data-testid="nav-town"]');
    await page.waitForSelector('[data-testid="place-card-home"]');
    await page.click('[data-testid="place-card-home"]');
    await page.waitForSelector('[data-testid="enter-room-home_living"]');
    await page.click('[data-testid="enter-room-home_living"]');
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);
    // Confirm empty state (no opening monologue)
    await page.waitForSelector('[data-testid="chat-empty-state"]');

    await page.fill('[data-testid="chat-input"]', '我藏了一颗蓝草莓糖');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-msg-assistant"]');
    await waitInflightZero(page);

    // Toggle thought bubble
    await page.click('[data-testid="msg-thought-toggle"]');
    await page.waitForSelector('[data-testid="msg-thought-content"]');
    const thoughtTxt = await page.locator('[data-testid="msg-thought-content"]').first().innerText();
    assert.ok(thoughtTxt.includes('蓝草莓糖') || thoughtTxt.includes('记下'));

    // Click primary top-level "提示词" tab -> default first screen shows latest chat full block breakdown
    await page.click('[data-testid="nav-prompt"]');
    await page.waitForSelector('[data-testid="prompt-blocks-view"]');
    await waitInflightZero(page);
    const blocksText = await page.locator('[data-testid="prompt-blocks-view"]').innerText();
    assert.ok(blocksText.includes('林小雨'), 'Persona block missing in Prompt Inspector');
    assert.ok(blocksText.includes('温和程序员'), 'User persona missing in Prompt Inspector');
    assert.ok(blocksText.includes('温暖海边小镇'), 'Town world missing in Prompt Inspector');
    assert.ok(blocksText.includes('午后阳光洒满原木茶几'), 'Room description missing in Prompt Inspector');
    assert.ok(blocksText.includes('<live_state>'), '<live_state> tag missing in Prompt Inspector');

    // Toggle to Raw WireSnapshot JSON
    await page.click('[data-testid="prompt-raw-toggle"]');
    await page.waitForSelector('[data-testid="prompt-wire-request-json"]');
    const rawWireJson = await page.locator('[data-testid="prompt-wire-request-json"]').innerText();
    assert.ok(rawWireJson.includes('[REDACTED]'), 'Auth header not redacted in WireSnapshot');
    assert.equal(rawWireJson.includes('sk-test-secret-9988'), false, 'API key leaked in WireSnapshot!');

    // Toggle slots tab: fill custom_text, toggle off town_world, reorder -> verify next chat reflects change
    await page.click('[data-testid="prompt-tab-slots"]');
    await page.waitForSelector('[data-testid="prompt-slots-editor"]');
    await page.fill('[data-testid="slot-template-custom_text"]', '自定义写作偏好标记XYZ');
    await page.click('[data-testid="slot-toggle-town_world"]'); // disable town_world
    await page.click('[data-testid="save-prompt-slots"]');
    await waitInflightZero(page);
    console.log('[PASS] M1-08 & M1-09 Prompt Inspector first screen + Raw WireSnapshot + Slot editing');

    // --- M1-10c: Same-room phone guard UI ---
    await page.click('[data-testid="nav-phone"]');
    await page.waitForSelector(`[data-testid="phone-same-room-badge-${charA.id}"]`);
    await page.click(`[data-testid="phone-item-${charA.id}"]`);
    await page.waitForSelector('[data-testid="phone-same-room-guard"]');
    assert.equal(await page.locator('[data-testid="chat-input"]').count(), 0, 'Phone input must be hidden/disabled in same room!');

    // Move user to home_my_bedroom via Town Map -> now phone DM to char A unlocks & remembers 蓝草莓糖!
    await page.click('[data-testid="nav-town"]');
    await page.waitForSelector('[data-testid="place-card-home"]');
    await page.click('[data-testid="place-card-home"]');
    await page.waitForSelector('[data-testid="move-only-home_my_bedroom"]');
    await page.click('[data-testid="move-only-home_my_bedroom"]');
    await waitInflightZero(page);

    await page.click('[data-testid="nav-phone"]');
    await page.waitForSelector(`[data-testid="phone-item-${charA.id}"]`);
    assert.equal(await page.locator(`[data-testid="phone-same-room-badge-${charA.id}"]`).count(), 0);
    await page.click(`[data-testid="phone-item-${charA.id}"]`);
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);

    await page.fill('[data-testid="chat-input"]', '我刚才藏了什么糖？');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-msg-assistant"]');
    await waitInflightZero(page);
    const phoneAReply = await page.locator('[data-testid="chat-msg-assistant"]').last().innerText();
    assert.ok(phoneAReply.includes('蓝草莓糖'), `M1-10 FAILED: char A did not remember across in_person->phone: ${phoneAReply}`);

    // Verify slot edit took effect on latest request (town_world disabled, custom_text present)
    const lastReqA = JSON.stringify(mock.capturedRequests[mock.capturedRequests.length - 1]);
    assert.equal(lastReqA.includes('温暖海边小镇'), false, 'Disabled town_world still appeared in outbound request!');
    assert.ok(lastReqA.includes('自定义写作偏好标记XYZ'), 'Enabled custom_text missing in outbound request!');

    // --- M1-10b: Character B strict isolation ---
    await page.click('[data-testid="chat-back"]');
    await page.waitForSelector(`[data-testid="phone-item-${charB.id}"]`);
    await page.click(`[data-testid="phone-item-${charB.id}"]`);
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);

    await page.fill('[data-testid="chat-input"]', '我藏了什么糖？');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-msg-assistant"]');
    await waitInflightZero(page);
    const lastReqB = JSON.stringify(mock.capturedRequests[mock.capturedRequests.length - 1]);
    assert.equal(lastReqB.includes('蓝草莓糖'), false, 'M1-10b FAILED: secret leaked into char B outbound request!');
    console.log('[PASS] M1-10, M1-10b, M1-10c cross-entry continuity + strict char B isolation + same-room phone guard');

    // --- M1-10d: Real PNG upload + lightbox + fake PNG magic rejection ---
    const realPngPath = path.join(tmpDataDir, 'real_red.png');
    const fakePngPath = path.join(tmpDataDir, 'fake.png');
    fs.writeFileSync(realPngPath, makeRealPngBuffer());
    fs.writeFileSync(fakePngPath, 'not a real png binary');

    await page.setInputFiles('[data-testid="chat-upload"]', fakePngPath);
    await page.waitForSelector('[data-testid="chat-upload-error"]');
    assert.equal(await page.locator('[data-testid="pending-attachment-chip"]').count(), 0);

    await page.setInputFiles('[data-testid="chat-upload"]', realPngPath);
    await page.waitForSelector('[data-testid="pending-attachment-chip"]');
    await page.fill('[data-testid="chat-input"]', '看这张图');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="msg-attachment-thumb"]');
    await waitInflightZero(page);
    await page.click('[data-testid="msg-attachment-thumb"]');
    await page.waitForSelector('[data-testid="image-lightbox"]');
    await page.keyboard.press('Escape');
    console.log('[PASS] M1-10d real PNG upload + lightbox + fake PNG rejection');

    // --- M1-06 UI: HTTP 200 pseudo-success error intercepted & NOT persisted to timeline ---
    mock.setNextMode('pseudo_error');
    const beforeCount = await page.locator('[data-testid="chat-msg-assistant"]').count();
    await page.fill('[data-testid="chat-input"]', '触发伪成功测试');
    await page.click('[data-testid="chat-send"]');
    await page.waitForSelector('[data-testid="chat-stream-error"]');
    await waitInflightZero(page);
    assert.equal(await page.locator('[data-testid="chat-msg-assistant"]').count(), beforeCount, 'Pseudo-success polluted assistant messages!');
    console.log('[PASS] M1-06 UI pseudo-success error surfaced cleanly without polluting timeline');

    // --- M1-11: Recall persists across REAL backend restart + Regenerate ---
    await page.fill('[data-testid="chat-input"]', '记住暗号木星');
    await page.click('[data-testid="chat-send"]');
    await page.waitForFunction(
      () => document.body.innerText.includes('收到暗号木星'),
      null,
      { timeout: 10000 },
    );
    await waitInflightZero(page);

    // Click recall on the "暗号木星" user message (last user msg)
    await page.locator('[data-testid="chat-msg-user"]').last().locator('[data-testid="msg-recall"]').click();
    await waitInflightZero(page);
    await page.waitForFunction(
      () => !document.body.innerText.includes('暗号木星'),
      null,
      { timeout: 8000 },
    );

    // Real backend restart!
    await stopBackend(backend.proc);
    backend = startBackend(tmpDataDir);
    await waitForHealth();

    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]');
    await waitInflightZero(page);
    assert.equal((await page.locator('body').innerText()).includes('暗号木星'), false, 'M1-11 FAILED: recalled message resurrected after restart!');

    // Send new message & verify regenerated version works + recalled word absent from outbound request
    await page.fill('[data-testid="chat-input"]', '重说测试消息');
    await page.click('[data-testid="chat-send"]');
    await page.waitForFunction(
      () => document.body.innerText.includes('这是重说版本第1版回复'),
      null,
      { timeout: 10000 },
    );
    await waitInflightZero(page);
    const afterRecallReq = JSON.stringify(mock.capturedRequests[mock.capturedRequests.length - 1]);
    assert.equal(afterRecallReq.includes('暗号木星'), false, 'Recalled word leaked into post-restart request!');

    await page.locator('[data-testid="chat-msg-assistant"]').last().locator('[data-testid="msg-regenerate"]').click();
    await page.waitForFunction(
      () => document.body.innerText.includes('这是重说版本第2版回复'),
      null,
      { timeout: 10000 },
    );
    await waitInflightZero(page);
    console.log('[PASS] M1-11 recall across real backend restart + regenerate');

    // --- M1-12: SPA deep-link F5 refresh, zero route loop, dual viewport (1440x900 & 390x844) ---
    for (const deepPath of ['/prompt', '/town/home', `/phone/${charA.id}`, '/characters', '/settings']) {
      const resp = await page.goto(`${BASE_URL}${deepPath}`, { waitUntil: 'domcontentloaded' });
      assert.equal(resp.status(), 200, `Deep path ${deepPath} did not return 200`);
      await waitInflightZero(page);
      const reloadResp = await page.reload({ waitUntil: 'domcontentloaded' });
      assert.equal(reloadResp.status(), 200, `Reload ${deepPath} did not return 200`);
      await waitInflightZero(page);
    }

    // Check 3s fetch stability (no self-loop)
    await page.goto(`${BASE_URL}/prompt`, { waitUntil: 'domcontentloaded' });
    await waitInflightZero(page);
    const fetchesBefore = await page.evaluate(() => window.__RP_TOTAL_FETCHES__ ?? 0);
    await new Promise((r) => setTimeout(r, 3100));
    const fetchesAfter = await page.evaluate(() => window.__RP_TOTAL_FETCHES__ ?? 0);
    const deltaFetches = fetchesAfter - fetchesBefore;
    assert.ok(deltaFetches <= 2, `M1-12 FAILED: possible route loop, ${deltaFetches} fetches in 3s!`);
    console.log(`[PASS] M1-12 route stability (3s delta fetches = ${deltaFetches})`);

    // Dual viewport overflow checks + visual screenshots
    const viewports = [
      { name: 'desktop', width: 1440, height: 900 },
      { name: 'mobile', width: 390, height: 844 },
    ];
    for (const vp of viewports) {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      for (const routePath of ['/town', '/phone', '/characters', '/prompt', '/settings', `/phone/${charA.id}`]) {
        await page.goto(`${BASE_URL}${routePath}`, { waitUntil: 'domcontentloaded' });
        await waitInflightZero(page);
        const overflow = await page.evaluate(() => ({
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
        }));
        assert.ok(
          overflow.scrollWidth <= overflow.innerWidth + 1,
          `M1-12 FAILED: horizontal overflow on ${vp.name} ${routePath}: scrollWidth=${overflow.scrollWidth} > innerWidth=${overflow.innerWidth}`,
        );
      }
      await page.goto(`${BASE_URL}/prompt`, { waitUntil: 'domcontentloaded' });
      await waitInflightZero(page);
      await page.screenshot({ path: path.join(shotsDir, `${vp.name}-prompt.png`), fullPage: false });
      await page.goto(`${BASE_URL}/settings`, { waitUntil: 'domcontentloaded' });
      await waitInflightZero(page);
      await page.screenshot({ path: path.join(shotsDir, `${vp.name}-settings.png`), fullPage: false });
    }
    console.log('[PASS] M1-12 dual viewport (1440x900 & 390x844) zero horizontal overflow across all pages');
    console.log('=== ALL M1 TRUE-BROWSER E2E CHECKS PASSED ===');
  } finally {
    if (browser) await browser.close();
    await stopBackend(backend.proc);
    await new Promise((resolve) => mock.server.close(resolve));
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('[E2E FAILED]', err);
  process.exit(1);
});

