/**
 * M4 Full True-Browser E2E Acceptance Suite (Chrome 152 + playwright-core)
 *
 * Covers ACCEPTANCE.md M4-01 ~ M4-05 end-to-end against the real FastAPI/Uvicorn backend
 * (127.0.0.1:18414) + built Vite frontend + real Chrome 152:
 *  - [STUB] Local deterministic HTTP server (127.0.0.1:18495) stands in ONLY for external
 *    paid/remote APIs (Fish Audio TTS, OpenAI-compatible LLM, and ntfy webhook server).
 *    All SQLite WAL/FKs, AES-256-GCM SecretManager, FastAPI auth, TTSCacheService,
 *    ProactiveEngine, PersonaJudge, PushDispatcher, TurnOrchestrator, WireInspector,
 *    React UI, real <audio> decoding/playback, and Uvicorn lifecycle run 100% for real.
 *
 * Scenarios verified:
 *  1. M4-01 & M4-03 (TTS Supply/Policy Decoupling + Per-Character Voices + S2 Tag Adapt +
 *     SHA-256 Cache 0 External Calls + Cache-Control/ETag + Cache Clear vs cache:"no-store"):
 *     - Login -> `/settings` -> Tab 4 (`settings-tab-voice-proactive`), configure [STUB] Fish Audio
 *       URL & fake API key (assert 0 plaintext echo in DOM, API, and SQLite DB file), keep supply
 *       enabled while disabling BOTH auto-voice switches (`auto_voice_in_phone`,
 *       `auto_voice_autonomous`), bind distinct `tts_voice_id` for Char A & Char B, and run
 *       one-click auditions (verifying distinct `reference_id`, S2 `(whispering)` -> `[whispering]`
 *       while preserving `` `(keep)` ``, real Chrome `<audio>` playback with 0 errors, and 2nd
 *       audition hitting `cached: true` with 0 new external calls).
 *     - Enter `/phone/char_a`, send a message, assert 0 automatic TTS calls; click `audio-play-btn`
 *       -> verify Fish Audio hits Char A `voice_id`, `GET /api/audio/{id}` returns 200 with
 *       `Cache-Control: private, no-cache` + `ETag` (+ `If-None-Match` -> 304), real Chrome
 *       `<audio>` plays with `duration > 0` & 0 `audio-error`; click the SAME `audio-play-btn` a
 *       second time (and verify backend `POST /api/tts/synthesize` for same `message_id`) -> assert
 *       Mock Fish Audio external request increase strictly === 0.
 *     - Enter `/phone/char_b`, send a message, verify 0 auto-TTS, click `audio-play-btn` -> verify
 *       distinct Char B `voice_id` and distinct ETag.
 *     - Return to `/settings` Tab 4, click `tts-clear-cache-btn` -> verify cache stats drop to 0,
 *       FK sets `timeline_messages.audio_asset_id` to `null`, and fetching the cleared audio URL
 *       in Chrome returns 404 (matching `fetch(url, { cache: "no-store" })`, never stale 200).
 *  2. M4-04 & M4-05 (Proactive Settings, Test Push, Anti-Harassment Gates, Records Audit Table,
 *     Reinjection & Main-Timeline Continuity):
 *     - Configure cross-midnight quiet hours (`23:30` - `08:00`), thresholds, and [STUB] ntfy
 *       URL/topic/token (assert 0 plaintext echo in DOM, API, and SQLite DB file).
 *     - Click `proactive-test-push-btn` -> verify [STUB] ntfy receives `Title` (decoded RFC 2047
 *       UTF-8 === char name), `Click` (`/phone/char_a`), and `Authorization: Bearer <token>`,
 *       and UI `proactive-test-push-result` honestly displays success.
 *     - Execute real backend `ProactiveEngine.evaluate_opportunity()` against the live SQLite WAL
 *       DB & [STUB] upstreams for: (a) cross-midnight `01:30` quiet-hours block, (b) unverified
 *       self-claim ("我刚买了奶茶...") block, (c) fail-closed malformed PersonaJudge JSON block,
 *       and (d) approved night-snack proactive message ("你忙完啦？要不要一起吃夜宵").
 *     - Refresh `proactive-records-table` in `/settings` Tab 4 -> verify blocked reasons and
 *       dispatched delivery rows are visible (counting `tbody tr:not(.empty-row)`).
 *     - Open `/phone/char_a` -> verify the approved night-snack message is rendered with
 *       `msg-proactive-badge`, reply "好呀", and assert BOTH `GET /api/traces/latest-chat`
 *       `wire_request` AND [STUB] LLM outbound capture contain "你忙完啦？要不要一起吃夜宵".
 *  3. Dual-viewport (`1440x900` & `390x844`) zero horizontal overflow on `/settings` (Tab 4) and
 *     `/phone/char_a` (with active AudioBubble voice bar & proactive badge), saving crisp
 *     full-window screenshots to `M4_SHOTS_DIR`.
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { execFile, spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const BACKEND_DIR = path.join(REPO_ROOT, 'backend');
const PYTHON_BIN = process.env.PYTHON_BIN || path.join(BACKEND_DIR, '.venv', 'bin', 'python');
const CHROME_PATH = process.env.CHROME_PATH || '/usr/bin/google-chrome';

const PORT = Number(process.env.M4_E2E_PORT || 18414);
const MOCK_PORT = Number(process.env.M4_MOCK_PORT || 18495);
const BASE_URL = `http://127.0.0.1:${PORT}`;
const MOCK_ORIGIN = `http://127.0.0.1:${MOCK_PORT}`;
const MOCK_LLM_BASE_URL = `${MOCK_ORIGIN}/v1`;
const MOCK_NTFY_BASE_URL = `${MOCK_ORIGIN}/ntfy`;
const PASSWORD = 'M4FullE2ePassword!2026';
const SHOTS_OUT = process.env.M4_SHOTS_DIR || '/tmp/m4_full_shots';

const TTS_API_KEY = 'fa-m4-stub-secret-8842';
const NTFY_TOKEN = 'tk_m4_ntfy_secret_7731';
const NTFY_TOPIC = 'rp-town-m4-topic';
const VOICE_CHAR_A = 'voice_char_a_linxiaoyu_01';
const VOICE_CHAR_B = 'voice_char_b_suwanqing_02';
const PROACTIVE_NIGHT_SNACK = '你忙完啦？要不要一起吃夜宵';

// ---------------------------------------------------------------------------
// Real Playable PCM WAV Generator (valid 16-bit mono WAV for real Chrome <audio>)
// ---------------------------------------------------------------------------

function buildValidWavBuffer(frequencyHz = 440, durationSeconds = 0.35, sampleRate = 16000) {
  const numChannels = 1;
  const bitsPerSample = 16;
  const numSamples = Math.max(1, Math.floor(sampleRate * durationSeconds));
  const dataSize = numSamples * numChannels * (bitsPerSample / 8);
  const buffer = Buffer.alloc(44 + dataSize);

  buffer.write('RIFF', 0, 'ascii');
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write('WAVE', 8, 'ascii');
  buffer.write('fmt ', 12, 'ascii');
  buffer.writeUInt32LE(16, 16); // PCM chunk size
  buffer.writeUInt16LE(1, 20); // PCM audio format
  buffer.writeUInt16LE(numChannels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * numChannels * (bitsPerSample / 8), 28);
  buffer.writeUInt16LE(numChannels * (bitsPerSample / 8), 32);
  buffer.writeUInt16LE(bitsPerSample, 34);
  buffer.write('data', 36, 'ascii');
  buffer.writeUInt32LE(dataSize, 40);

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    // Gentle fade-in / fade-out sine chime
    const env = Math.min(1, i / 400, (numSamples - i) / 400);
    const sample = Math.round(Math.sin(2 * Math.PI * frequencyHz * t) * 8000 * env);
    buffer.writeInt16LE(sample, 44 + i * 2);
  }
  return buffer;
}

function decodeRfc2047Header(raw) {
  const val = String(raw || '').trim();
  const m = val.match(/^=\?UTF-8\?B\?([A-Za-z0-9+/=]+)\?=$/i);
  if (m) {
    return Buffer.from(m[1], 'base64').toString('utf8');
  }
  return val;
}

// ---------------------------------------------------------------------------
// [STUB] Multi-Protocol Mock Upstream (LLM + Fish Audio TTS + ntfy) on 127.0.0.1:18495
// ---------------------------------------------------------------------------

function startMockUpstream() {
  const state = {
    fishCalls: [],
    ntfyCalls: [],
    chatMainCalls: [],
    judgeCalls: [],
    utilityCalls: [],
  };

  function writeSseReply(res, content, thought = '') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
    if (thought) {
      res.write(
        `data: ${JSON.stringify({
          choices: [{ delta: { reasoning_content: thought }, finish_reason: null }],
        })}\n\n`,
      );
    }
    res.write(
      `data: ${JSON.stringify({
        choices: [{ delta: { content }, finish_reason: null }],
      })}\n\n`,
    );
    res.write(
      `data: ${JSON.stringify({
        choices: [{ delta: {}, finish_reason: 'stop' }],
        usage: { prompt_tokens: 110, completion_tokens: 26, total_tokens: 136 },
      })}\n\n`,
    );
    res.write('data: [DONE]\n\n');
    res.end();
  }

  function writeJsonReply(res, content) {
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(
      JSON.stringify({
        id: 'chatcmpl-m4-stub',
        object: 'chat.completion',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content },
            finish_reason: 'stop',
          },
        ],
        usage: { prompt_tokens: 80, completion_tokens: 30, total_tokens: 110 },
      }),
    );
  }

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '').split('?')[0];

    if (req.method === 'GET' && urlPath === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok', stub: true }));
      return;
    }

    // ---- [STUB] OpenAI-compatible models list ----
    if (req.method === 'GET' && urlPath === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          object: 'list',
          data: [{ id: 'mock-rp-main' }, { id: 'mock-cheap-mini' }],
        }),
      );
      return;
    }

    // ---- [STUB] Fish Audio TTS endpoint (`POST /v1/tts`) ----
    if (req.method === 'POST' && urlPath === '/v1/tts') {
      let bodyStr = '';
      req.on('data', (c) => {
        bodyStr += c;
      });
      req.on('end', () => {
        const body = JSON.parse(bodyStr || '{}');
        const callRecord = {
          authorization: String(req.headers.authorization || ''),
          model: String(req.headers.model || ''),
          reference_id: body.reference_id ?? null,
          text: String(body.text || ''),
          format: String(body.format || ''),
          prosody: body.prosody || null,
        };
        state.fishCalls.push(callRecord);

        // Produce distinct valid 1.1s PCM WAV audio per voice_id so ETag/content differ cleanly
        // and Chrome <audio> renders non-zero duration (0:01) with zero codec errors.
        const freq =
          callRecord.reference_id === VOICE_CHAR_B
            ? 587
            : callRecord.reference_id === VOICE_CHAR_A
              ? 440
              : 523;
        const wav = buildValidWavBuffer(freq, 1.1, 16000);
        res.writeHead(200, {
          'Content-Type': 'audio/wav',
          'Content-Length': String(wav.length),
        });
        res.end(wav);
      });
      return;
    }

    // ---- [STUB] ntfy Webhook endpoint (`POST /ntfy/<topic>`) ----
    if (req.method === 'POST' && urlPath.startsWith('/ntfy/')) {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const bodyText = Buffer.concat(chunks).toString('utf8');
        const topic = urlPath.slice('/ntfy/'.length);
        const callRecord = {
          topic,
          url: urlPath,
          authorization: String(req.headers.authorization || ''),
          titleRaw: String(req.headers.title || ''),
          titleDecoded: decodeRfc2047Header(req.headers.title || ''),
          click: String(req.headers.click || ''),
          icon: String(req.headers.icon || ''),
          body: bodyText,
        };
        state.ntfyCalls.push(callRecord);
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ id: `ntfy-stub-${state.ntfyCalls.length}`, ok: true }));
      });
      return;
    }

    // ---- [STUB] OpenAI-compatible Chat Completions (chat_main + persona_judge + utilities) ----
    if (req.method === 'POST' && urlPath === '/v1/chat/completions') {
      let bodyStr = '';
      req.on('data', (c) => {
        bodyStr += c;
      });
      req.on('end', () => {
        const body = JSON.parse(bodyStr || '{}');
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const sysPrompt = String(messages[0]?.content || '');
        const userPrompts = messages
          .filter((m) => m.role === 'user')
          .map((m) => String(m.content || ''));
        const lastUserText = userPrompts[userPrompts.length - 1] || '';
        const allText = JSON.stringify(messages);
        const isStream = Boolean(body.stream);

        const sendReply = (content, thought = '') => {
          if (isStream) {
            writeSseReply(res, content, thought);
          } else {
            writeJsonReply(res, content);
          }
        };

        // Cheap utility routes (`mock-cheap-mini`) -> PersonaJudge & background helpers
        if (body.model !== 'mock-rp-main') {
          state.utilityCalls.push({ model: body.model, sysHead: sysPrompt.slice(0, 80) });
          if (sysPrompt.includes('主动消息质检裁判') || sysPrompt.includes('decision')) {
            state.judgeCalls.push({ model: body.model, prompt: lastUserText });
            // Deliberately return malformed non-JSON to verify fail-closed behavior when tagged
            if (lastUserText.includes('测试故障闭合')) {
              sendReply('NOT_VALID_JSON_FAIL_CLOSED_TEST');
              return;
            }
            sendReply(
              JSON.stringify(
                {
                  decision: 'send',
                  score: 92,
                  reason: '自然温暖，高度契合林小雨人设',
                },
                null,
                0,
              ),
            );
            return;
          }
          sendReply(JSON.stringify({ ok: true }));
          return;
        }

        // Main RP chat route (`mock-rp-main`)
        const isCharB = sysPrompt.includes('苏晚晴') && !sysPrompt.includes('你是林小雨');
        state.chatMainCalls.push({
          model: body.model,
          char: isCharB ? 'char_b' : 'char_a',
          messages,
          allText,
          lastUserText,
        });

        let thought = '心里暖暖的，想认真陪着阿辰聊天。';
        let reply = '咖啡馆下午很安静，窗边还飘着桂花香，等你忙完随时过来坐坐呀。';

        if (isCharB) {
          thought = '湖边微风正好，回复阿辰一声。';
          reply = '湖边风不大，凉爽得很，我刚把手冲壶收进包里，待会儿也能一起散步。';
        } else if (lastUserText.includes('好呀')) {
          thought = '太好了，阿辰答应一起吃夜宵啦！';
          reply = allText.includes(PROACTIVE_NIGHT_SNACK)
            ? '太好啦！那我们一起去镇口新开的拉面铺吃夜宵，我记得点两碗热腾腾的豚骨拉面。'
            : '好呀，你想做什么都可以。';
        } else if (lastUserText.includes('咖啡馆安静吗')) {
          thought = '想用轻声温柔的语气告诉阿辰咖啡馆的气氛。';
          reply = '(whispering) 今天咖啡馆特别安静，点单暗号是 `(keep)`，我帮你留了靠窗的位子哦。';
        }

        sendReply(reply, thought);
      });
      return;
    }

    res.writeHead(404);
    res.end();
  });

  return new Promise((resolve) =>
    server.listen(MOCK_PORT, '127.0.0.1', () => resolve({ server, state })),
  );
}

// ---------------------------------------------------------------------------
// Backend Process Lifecycle & Wait Helpers
// ---------------------------------------------------------------------------

async function waitForHealth(timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`${BASE_URL}/api/health`);
      if (r.ok) return;
    } catch {
      // backend still booting
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Backend at ${BASE_URL} failed to become healthy within ${timeoutMs}ms`);
}

function isPortListening(port, host = '127.0.0.1') {
  return new Promise((resolve) => {
    const socket = net.createConnection({ port, host });
    const done = (listening) => {
      socket.removeAllListeners();
      socket.destroy();
      resolve(listening);
    };
    socket.once('connect', () => done(true));
    socket.once('error', () => done(false));
    socket.setTimeout(500, () => done(false));
  });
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
    }, 6000);
    proc.once('exit', () => {
      clearTimeout(t);
      resolve();
    });
  });
  const deadline = Date.now() + 5000;
  while (Date.now() < deadline) {
    if (!(await isPortListening(PORT))) break;
    await new Promise((r) => setTimeout(r, 100));
  }
}

async function waitInflightZero(page, timeout = 15000) {
  await page.waitForFunction(() => (window.__RP_INFLIGHT_FETCHES__ ?? 0) === 0, null, { timeout });
}

async function waitChatIdle(page, timeout = 20000) {
  await page.waitForSelector('[data-testid="chat-send"]', { state: 'visible', timeout });
  await waitInflightZero(page, timeout);
}

async function assertZeroHorizontalOverflow(page, label) {
  const metrics = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
    bodyScrollWidth: document.body.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  assert.ok(
    metrics.scrollWidth <= metrics.clientWidth,
    `Horizontal overflow detected on ${label}: scrollWidth=${metrics.scrollWidth} > clientWidth=${metrics.clientWidth} (body=${metrics.bodyScrollWidth})`,
  );
  return metrics;
}

async function sendChatAndWait(page, text) {
  const beforeCount = await page.locator('[data-testid="chat-msg-assistant"]:not(.empty-row)').count();
  await page.fill('[data-testid="chat-input"]', text);
  await page.click('[data-testid="chat-send"]');
  await waitChatIdle(page);
  await page.waitForFunction(
    (prev) => document.querySelectorAll('[data-testid="chat-msg-assistant"]:not(.empty-row)').length > prev,
    beforeCount,
    { timeout: 15000 },
  );
  await waitInflightZero(page);
  const afterCount = await page.locator('[data-testid="chat-msg-assistant"]:not(.empty-row)').count();
  return { beforeCount, afterCount };
}

/**
 * Invoke the REAL backend `ProactiveEngine.evaluate_opportunity()` directly against the
 * live SQLite WAL database (`dataDir`) and live [STUB] Mock HTTP server (127.0.0.1:18495).
 * Zero rewritten logic: imports actual `app.proactive.*` + `app.llm.*` + `app.chat.*` modules.
 */
async function runRealProactiveEngineBatch(dataDir) {
  const pyCode = `
import asyncio, json, os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from app.chat.timeline_service import TimelineService
from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database
from app.llm.client import LLMClient
from app.llm.wire_inspector import WireInspector
from app.proactive.dispatcher import PushDispatcher
from app.proactive.engine import ProactiveEngine, ProactiveOpportunity
from app.proactive.persona_judge import PersonaJudge

TZ = ZoneInfo("Asia/Shanghai")

async def run():
    settings = Settings(data_dir=Path(os.environ["RP_TOWN_DATA_DIR"]), admin_password=os.environ["RP_TOWN_PASSWORD"])
    db = Database(settings.db_path)
    await db.connect()
    llm_client = None
    try:
        secrets = SecretManager(settings.secret_path)
        wire_inspector = WireInspector(db=db, settings=settings)
        llm_client = LLMClient(db=db, secrets=secrets, wire_inspector=wire_inspector, settings=settings)
        timeline = TimelineService(db=db, settings=settings)
        judge = PersonaJudge(llm_client=llm_client, settings=settings)
        dispatcher = PushDispatcher(db=db, settings=settings, secrets=secrets, ws_hub=None)
        engine = ProactiveEngine(
            db=db,
            settings=settings,
            secrets=secrets,
            timeline_service=timeline,
            persona_judge=judge,
            dispatcher=dispatcher,
            llm_client=llm_client,
            ws_hub=None,
        )

        tomorrow = datetime.now(TZ) + timedelta(days=1)
        t_quiet = tomorrow.replace(hour=1, minute=30, second=0, microsecond=0)
        t_day_1 = tomorrow.replace(hour=15, minute=30, second=0, microsecond=0)
        t_day_2 = tomorrow.replace(hour=15, minute=32, second=0, microsecond=0)
        t_day_3 = tomorrow.replace(hour=15, minute=35, second=0, microsecond=0)

        # 1) Cross-midnight quiet hours (01:30 inside 23:30-08:00) -> blocked at Gate 1
        r_quiet = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="care",
                draft="夜深了，你睡着了吗？",
                dedupe_key="e2e_m4_quiet_0130",
                event_source="idle_care",
                has_execution_receipt=False,
            ),
            now=t_quiet,
        )

        # 2) Unverified physical self-claim without receipt -> blocked at Gate 8a (0ms, 0 LLM calls)
        r_claim = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="life",
                draft="我刚买了奶茶回来，顺路想问你要不要一起喝？",
                dedupe_key="e2e_m4_unverified_claim",
                event_source="schedule",
                has_execution_receipt=False,
            ),
            now=t_day_1,
        )

        # 3) PersonaJudge malformed non-JSON -> strictly fail-closed drop
        r_fail_closed = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="life",
                draft="窗外光线很好，测试故障闭合提醒一下。",
                dedupe_key="e2e_m4_judge_fail_closed",
                event_source="schedule",
                has_execution_receipt=False,
            ),
            now=t_day_2,
        )

        # 4) Approved night-snack proactive message -> PersonaJudge send -> timeline_messages(is_proactive=1) -> ntfy
        r_approved = await engine.evaluate_opportunity(
            ProactiveOpportunity(
                character_id="char_a",
                intent="care",
                draft=${JSON.stringify(PROACTIVE_NIGHT_SNACK)},
                dedupe_key="e2e_m4_approved_night_snack",
                event_source="idle_care",
                has_execution_receipt=False,
                context_summary="傍晚轻松关心用户是否忙完，邀请一起吃夜宵",
            ),
            now=t_day_3,
        )

        print(json.dumps({
            "quiet": r_quiet.to_dict(),
            "claim": r_claim.to_dict(),
            "fail_closed": r_fail_closed.to_dict(),
            "approved": r_approved.to_dict(),
        }, ensure_ascii=False))
    finally:
        close_fn = getattr(llm_client, "aclose", None) if llm_client is not None else None
        if callable(close_fn):
            await close_fn()
        await db.close()

asyncio.run(run())
`;
  const stdout = await new Promise((resolve, reject) => {
    execFile(
      PYTHON_BIN,
      ['-c', pyCode],
      {
        cwd: BACKEND_DIR,
        env: {
          ...process.env,
          RP_TOWN_DATA_DIR: dataDir,
          RP_TOWN_PASSWORD: PASSWORD,
        },
        encoding: 'utf8',
        timeout: 30000,
      },
      (err, out, errOut) => {
        if (err) {
          reject(new Error(`ProactiveEngine batch runner failed: ${err.message}\n${errOut || ''}`));
          return;
        }
        resolve(out);
      },
    );
  });
  return JSON.parse(stdout.trim());
}

// ---------------------------------------------------------------------------
// Main M4 E2E Suite
// ---------------------------------------------------------------------------

async function main() {
  fs.mkdirSync(SHOTS_OUT, { recursive: true });
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rp_town_m4_e2e_'));
  console.log(`[M4 E2E] Starting real Uvicorn (${BASE_URL}) + [STUB] mock upstream (${MOCK_ORIGIN})`);
  console.log(`[M4 E2E] Temp data dir: ${tmpDataDir}`);

  const mock = await startMockUpstream();
  const backend = startBackend(tmpDataDir);
  let browser = null;
  const pageErrors = [];
  const consoleErrors = [];
  let loggedIn = false;
  let expectingAudio404 = false;

  try {
    await waitForHealth();
    assert.ok(backend.pid > 0, 'Backend PID should be positive');

    browser = await chromium.launch({
      executablePath: CHROME_PATH,
      headless: true,
      args: [
        '--no-sandbox',
        '--disable-dev-shm-usage',
        '--autoplay-policy=no-user-gesture-required',
      ],
    });
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
    });
    const page = await context.newPage();
    page.on('pageerror', (err) => {
      pageErrors.push(String(err));
      console.error('[browser pageerror]', err);
    });
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        // Pre-login fail-closed /api/auth/me check intentionally returns 401
        if (!loggedIn && txt.includes('401')) {
          return;
        }
        // Intentional post-cache-clear 404 verification on cleared /api/audio/{id}
        if (expectingAudio404 && txt.includes('404')) {
          return;
        }
        consoleErrors.push(txt);
      }
    });

    // =========================================================================
    // 0. Login + Seed [STUB] LLM Providers, Routes, and Characters A & B
    // =========================================================================
    await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' });
    await page.fill('[data-testid="login-password"]', PASSWORD);
    await page.click('[data-testid="login-submit"]');
    await page.waitForSelector('[data-testid="nav-town"]', { timeout: 15000 });
    await waitInflightZero(page);
    loggedIn = true;

    const seedRes = await page.evaluate(
      async ({ llmBaseUrl }) => {
        const req = async (url, method, body) => {
          const r = await fetch(url, {
            method,
            headers: { 'Content-Type': 'application/json' },
            body: body !== undefined ? JSON.stringify(body) : undefined,
          });
          const txt = await r.text();
          if (!r.ok) {
            throw new Error(`${method} ${url} failed (${r.status}): ${txt}`);
          }
          return txt ? JSON.parse(txt) : null;
        };

        await req('/api/providers', 'POST', {
          id: 'prov_m4_main',
          name: '[STUB] M4 Main RP',
          protocol: 'openai_chat',
          base_url: llmBaseUrl,
          api_key: 'sk-stub-m4-main-1111',
          is_aether_tunnel: true,
          models: ['mock-rp-main'],
        });
        await req('/api/providers', 'POST', {
          id: 'prov_m4_util',
          name: '[STUB] M4 Cheap Utility',
          protocol: 'openai_chat',
          base_url: llmBaseUrl,
          api_key: 'sk-stub-m4-util-2222',
          is_aether_tunnel: false,
          models: ['mock-cheap-mini'],
        });
        await req('/api/model-routes', 'PUT', {
          routes: [
            { purpose: 'chat_main', provider_id: 'prov_m4_main', model_id: 'mock-rp-main' },
            { purpose: 'utility_default', provider_id: 'prov_m4_util', model_id: 'mock-cheap-mini' },
            { purpose: 'persona_judge', provider_id: 'prov_m4_util', model_id: 'mock-cheap-mini' },
            { purpose: 'schedule_planner', provider_id: 'prov_m4_util', model_id: 'mock-cheap-mini' },
          ],
        });

        await req('/api/system/config', 'PUT', {
          user_persona: { name: '阿辰', description: '住在温馨小镇的主角。' },
          user_room_id: 'home_my_bedroom',
          phone_debounce_enabled: false,
        });

        await req('/api/characters', 'POST', {
          id: 'char_a',
          name: '林小雨',
          aliases: ['小雨'],
          short_bio: '温柔细心，喜欢泡热可可与画水彩',
          persona_text: '你是林小雨，温柔细心，和{{user}}住在温馨的小镇里。',
          room_id: 'cafe_bar',
          sort_order: 1,
        });
        await req('/api/characters', 'POST', {
          id: 'char_b',
          name: '苏晚晴',
          aliases: ['晚晴'],
          short_bio: '冷静幽默，擅长手冲咖啡与阅读',
          persona_text: '你是苏晚晴，冷静幽默，喜欢手冲咖啡与阅读。',
          room_id: 'park_lake',
          sort_order: 2,
        });
        return { ok: true };
      },
      { llmBaseUrl: MOCK_LLM_BASE_URL },
    );
    assert.ok(seedRes.ok);
    console.log('[PASS] Phase 0: Authenticated login & seeded [STUB] LLM providers + Char A/B');

    // =========================================================================
    // 1. M4-01 & M4-03: Settings Tab 4 — Fish Audio Config, Redaction, Supply/Policy
    //    Decoupling, Per-Character Voice Binding, & One-Click Audition
    // =========================================================================
    await page.goto(`${BASE_URL}/settings`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="settings-tab-voice-proactive"]', { timeout: 12000 });
    await page.click('[data-testid="settings-tab-voice-proactive"]');
    await page.waitForSelector('[data-testid="voice-proactive-panel"]', { timeout: 12000 });
    await page.waitForSelector('[data-testid="tts-input-base-url"]', { timeout: 12000 });
    await waitInflightZero(page);

    // Configure [STUB] Fish Audio: supply ENABLED, BOTH auto-voice switches OFF
    await page.setChecked('[data-testid="tts-input-enabled"]', true);
    await page.selectOption('[data-testid="tts-input-provider"]', 'fish_audio');
    await page.fill('[data-testid="tts-input-base-url"]', MOCK_ORIGIN);
    await page.fill('[data-testid="tts-input-api-key"]', TTS_API_KEY);
    await page.fill('[data-testid="tts-input-model"]', 's2.1-pro');
    await page.selectOption('[data-testid="tts-input-format"]', 'wav');
    await page.setChecked('[data-testid="tts-input-auto-phone"]', false);
    await page.setChecked('[data-testid="tts-input-auto-autonomous"]', false);

    const [ttsSaveResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/config') && r.request().method() === 'PUT', {
        timeout: 12000,
      }),
      page.click('[data-testid="tts-save-btn"]'),
    ]);
    assert.equal(ttsSaveResp.status(), 200, `Expected 200 saving TTS config, got ${ttsSaveResp.status()}`);
    const savedTtsCfg = await ttsSaveResp.json();
    await waitInflightZero(page);

    // Zero plaintext API key leakage assertions (UI input, DOM, GET API, SQLite DB file on disk)
    const ttsKeyInputAfterSave = await page.inputValue('[data-testid="tts-input-api-key"]');
    assert.equal(ttsKeyInputAfterSave, '', 'TTS API key input must clear after save (never echo plaintext)');
    const settingsDomText = await page.evaluate(() => document.body.innerText);
    assert.ok(!settingsDomText.includes(TTS_API_KEY), 'Plaintext Fish Audio API key MUST NOT appear in DOM');

    const ttsGetCfg = await page.evaluate(async () => (await fetch('/api/tts/config')).json());
    assert.equal(ttsGetCfg.enabled, true);
    assert.equal(ttsGetCfg.auto_voice_in_phone, false);
    assert.equal(ttsGetCfg.auto_voice_autonomous, false);
    assert.equal(ttsGetCfg.has_api_key, true);
    assert.equal(ttsGetCfg.key_hint, '****8842');
    assert.ok(!JSON.stringify(ttsGetCfg).includes(TTS_API_KEY), 'Plaintext Fish Audio API key MUST NOT appear in GET /api/tts/config');
    assert.ok(!JSON.stringify(savedTtsCfg).includes(TTS_API_KEY), 'Plaintext Fish Audio API key MUST NOT appear in PUT /api/tts/config');

    const dbBytesAfterTts = fs.readFileSync(path.join(tmpDataDir, 'rp_town.db'));
    assert.ok(
      !dbBytesAfterTts.includes(Buffer.from(TTS_API_KEY, 'utf8')),
      'Plaintext Fish Audio API key MUST NOT exist in SQLite DB file on disk',
    );

    // Bind distinct tts_voice_id for Char A & Char B via UI
    await page.waitForSelector('[data-testid="tts-char-voice-input-char_a"]', { timeout: 10000 });
    await page.fill('[data-testid="tts-char-voice-input-char_a"]', VOICE_CHAR_A);
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/characters/char_a') && r.request().method() === 'PUT'),
      page.click('[data-testid="tts-char-voice-save-char_a"]'),
    ]);
    await waitInflightZero(page);

    await page.fill('[data-testid="tts-char-voice-input-char_b"]', VOICE_CHAR_B);
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/characters/char_b') && r.request().method() === 'PUT'),
      page.click('[data-testid="tts-char-voice-save-char_b"]'),
    ]);
    await waitInflightZero(page);

    // One-click audition for Char A (verifying S2 tag adapt + code block preservation + distinct voice_id + playable audio)
    const auditionSample = '你好呀，(whispering) 来听听小镇的风声，保留 `(keep)` 原文。';
    await page.fill('[data-testid="tts-audition-text"]', auditionSample);

    const [audAResp, audAAudioResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/synthesize') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.waitForResponse((r) => r.url().includes('/api/audio/') && r.request().method() === 'GET', {
        timeout: 12000,
      }),
      page.click('[data-testid="tts-char-audition-btn-char_a"]'),
    ]);
    assert.equal(audAResp.status(), 200);
    assert.equal(audAAudioResp.status(), 200);
    const audAJson = await audAResp.json();
    assert.equal(audAJson.cached, false);
    await waitInflightZero(page);

    assert.equal(mock.state.fishCalls.length, 1, 'Expected 1 [STUB] Fish Audio call for Char A audition');
    assert.equal(mock.state.fishCalls[0].reference_id, VOICE_CHAR_A);
    assert.equal(mock.state.fishCalls[0].authorization, `Bearer ${TTS_API_KEY}`);
    assert.ok(
      mock.state.fishCalls[0].text.includes('[whispering]'),
      `S2 model must convert (whispering) to [whispering], got: ${mock.state.fishCalls[0].text}`,
    );
    assert.ok(
      mock.state.fishCalls[0].text.includes('`(keep)`'),
      `S2 adapt_tags must preserve inline code \`(keep)\`, got: ${mock.state.fishCalls[0].text}`,
    );

    // Wait for real Chrome <audio> metadata on Char A audition player & assert 0 audio-error
    const audARow = page.locator('[data-testid="tts-char-voice-row-char_a"]');
    await page.waitForFunction(
      () => {
        const el = document.querySelector('[data-testid="tts-char-voice-row-char_a"] [data-testid="audio-player"]');
        return el && Number.isFinite(el.duration) && el.duration > 0 && el.error === null;
      },
      null,
      { timeout: 10000 },
    );
    assert.equal(await audARow.locator('[data-testid="audio-error"]').count(), 0, 'Char A audition audio must have 0 errors');

    // One-click audition for Char B -> distinct voice_id
    const [audBResp, audBAudioResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/synthesize') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.waitForResponse((r) => r.url().includes('/api/audio/') && r.request().method() === 'GET', {
        timeout: 12000,
      }),
      page.click('[data-testid="tts-char-audition-btn-char_b"]'),
    ]);
    assert.equal(audBResp.status(), 200);
    assert.equal(audBAudioResp.status(), 200);
    await waitInflightZero(page);

    assert.equal(mock.state.fishCalls.length, 2, 'Expected 2nd [STUB] Fish Audio call for Char B audition');
    assert.equal(mock.state.fishCalls[1].reference_id, VOICE_CHAR_B);
    assert.notEqual(mock.state.fishCalls[0].reference_id, mock.state.fishCalls[1].reference_id);

    await page.waitForFunction(
      () => {
        const el = document.querySelector('[data-testid="tts-char-voice-row-char_b"] [data-testid="audio-player"]');
        return el && Number.isFinite(el.duration) && el.duration > 0 && el.error === null;
      },
      null,
      { timeout: 10000 },
    );
    assert.equal(
      await page.locator('[data-testid="tts-char-voice-row-char_b"] [data-testid="audio-error"]').count(),
      0,
      'Char B audition audio must have 0 errors',
    );

    // Repeat Char A audition with identical text -> sha256 cache hit with 0 external calls
    const [audARepeatResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/synthesize') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.click('[data-testid="tts-char-audition-btn-char_a"]'),
    ]);
    assert.equal(audARepeatResp.status(), 200);
    const audARepeatJson = await audARepeatResp.json();
    assert.equal(audARepeatJson.cached, true, '2nd identical Char A audition must hit sha256 cache');
    assert.equal(mock.state.fishCalls.length, 2, 'Cached audition MUST produce strictly 0 external Fish Audio calls');
    await waitInflightZero(page);
    console.log('[PASS] Phase 1: TTS config saved (0 key echo), supply/policy decoupled, Char A & B distinct voices + audition + S2 tags verified');

    // =========================================================================
    // 2. M4-01 & M4-03: Chat Decoupling (0 Auto-TTS), Manual Play (`audio-play-btn`),
    //    Headers (`Cache-Control: private, no-cache` + `ETag`), 2nd Click 0 External Calls,
    //    Char B Distinct Voice in Chat, & Clear Cache -> 404 vs `cache: "no-store"`
    // =========================================================================
    const fishCallsBeforeChat = mock.state.fishCalls.length; // 2

    await page.goto(`${BASE_URL}/phone/char_a`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 12000 });
    await waitInflightZero(page);

    await sendChatAndWait(page, '小雨，今天咖啡馆安静吗？');

    // Auto-voice policy is OFF -> sending chat MUST trigger strictly 0 automatic TTS calls
    assert.equal(
      mock.state.fishCalls.length,
      fishCallsBeforeChat,
      `Auto-voice OFF must NOT call TTS automatically (before=${fishCallsBeforeChat}, after=${mock.state.fishCalls.length})`,
    );

    // Manual on-demand click on Char A's `audio-play-btn` -> hits Char A voice_id, 200 + private, no-cache + ETag
    const charAMsgBubble = page.locator('[data-testid="chat-msg-assistant"]').last();
    const charAPlayBtn = charAMsgBubble.locator('[data-testid="audio-play-btn"]');
    await charAPlayBtn.waitFor({ state: 'visible', timeout: 10000 });

    const [synthChatAResp, audioChatAResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/synthesize') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.waitForResponse((r) => r.url().includes('/api/audio/') && r.request().method() === 'GET', {
        timeout: 12000,
      }),
      charAPlayBtn.click(),
    ]);

    assert.equal(synthChatAResp.status(), 200);
    const synthChatAJson = await synthChatAResp.json();
    assert.equal(synthChatAJson.cached, false);
    assert.ok(synthChatAJson.asset_id, 'Synthesize response must include asset_id');

    assert.equal(audioChatAResp.status(), 200, `Expected 200 for GET ${synthChatAJson.audio_url}`);
    const audioHeadersA = await audioChatAResp.allHeaders();
    assert.equal(
      (audioHeadersA['cache-control'] || '').toLowerCase(),
      'private, no-cache',
      `Expected Cache-Control: private, no-cache, got ${audioHeadersA['cache-control']}`,
    );
    const etagA = audioHeadersA.etag || '';
    assert.ok(etagA.length >= 10, `Expected strong ETag header on audio response, got ${etagA}`);

    assert.equal(mock.state.fishCalls.length, fishCallsBeforeChat + 1);
    const chatAFishCall = mock.state.fishCalls[mock.state.fishCalls.length - 1];
    assert.equal(chatAFishCall.reference_id, VOICE_CHAR_A, 'Char A message audio must use Char A voice_id');
    assert.ok(chatAFishCall.text.includes('[whispering]'), 'Char A chat reply must adapt (whispering) -> [whispering]');
    assert.ok(chatAFishCall.text.includes('`(keep)`'), 'Char A chat reply must preserve `(keep)` code span');

    // Verify real Chrome <audio> loaded & played cleanly with zero audio-error
    await page.waitForFunction(
      () => {
        const players = document.querySelectorAll('[data-testid="chat-msg-assistant"] [data-testid="audio-player"]');
        const el = players[players.length - 1];
        return el && Number.isFinite(el.duration) && el.duration > 0 && el.error === null;
      },
      null,
      { timeout: 10000 },
    );
    assert.equal(await charAMsgBubble.locator('[data-testid="audio-error"]').count(), 0);

    // Verify conditional ETag 304
    const etag304Status = await page.evaluate(
      async ({ url, etag }) => {
        const r = await fetch(url, { headers: { 'If-None-Match': etag } });
        return r.status;
      },
      { url: synthChatAJson.audio_url, etag: etagA },
    );
    assert.equal(etag304Status, 304, `Expected 304 Not Modified for matching If-None-Match, got ${etag304Status}`);

    // Wait for short 0.35s WAV playback to finish naturally (event/state wait, no fixed sleep!)
    await page.waitForFunction(
      () => {
        const players = document.querySelectorAll('[data-testid="chat-msg-assistant"] [data-testid="audio-player"]');
        const el = players[players.length - 1];
        return el && (el.paused || el.ended);
      },
      null,
      { timeout: 10000 },
    );

    // 2nd click on the SAME Char A `audio-play-btn` -> assert 0 new external Fish Audio calls
    const fishCallsBeforeSecondPlay = mock.state.fishCalls.length;
    await charAPlayBtn.click();
    await waitInflightZero(page);
    await page.waitForFunction(
      () => {
        const players = document.querySelectorAll('[data-testid="chat-msg-assistant"] [data-testid="audio-player"]');
        const el = players[players.length - 1];
        return el && el.error === null && Number.isFinite(el.duration) && el.duration > 0;
      },
      null,
      { timeout: 10000 },
    );
    assert.equal(
      mock.state.fishCalls.length - fishCallsBeforeSecondPlay,
      0,
      '2nd click on same audio-play-btn MUST trigger strictly 0 new Fish Audio external requests',
    );
    assert.equal(await charAMsgBubble.locator('[data-testid="audio-error"]').count(), 0);

    // Also verify fresh backend POST /api/tts/synthesize on the SAME message_id hits sha256 cache (0 external calls)
    const charAMsgs = await page.evaluate(async () => {
      const r = await fetch('/api/chat/timeline?channel=phone&room_key=phone:dm:char_a');
      return r.json();
    });
    const charALastAssistantMsg = [...(charAMsgs.messages || [])]
      .reverse()
      .find((m) => m.sender_type === 'character');
    assert.ok(charALastAssistantMsg?.id, 'Expected persisted Char A assistant message');
    assert.equal(charALastAssistantMsg.audio_asset_id, synthChatAJson.asset_id);

    const repeatSynthBackend = await page.evaluate(
      async ({ messageId }) => {
        const r = await fetch('/api/tts/synthesize', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message_id: messageId, character_id: 'char_a' }),
        });
        return { status: r.status, body: await r.json() };
      },
      { messageId: charALastAssistantMsg.id },
    );
    assert.equal(repeatSynthBackend.status, 200);
    assert.equal(repeatSynthBackend.body.cached, true, 'Repeat synthesize for same message MUST return cached:true');
    assert.equal(repeatSynthBackend.body.asset_id, synthChatAJson.asset_id);
    assert.equal(
      mock.state.fishCalls.length - fishCallsBeforeSecondPlay,
      0,
      'Backend sha256 cache hit MUST trigger strictly 0 external Fish Audio calls',
    );

    // Also verify Char B chat uses Char B's distinct voice_id & distinct ETag (and 0 auto-TTS)
    const fishCallsBeforeCharB = mock.state.fishCalls.length;
    await page.goto(`${BASE_URL}/phone/char_b`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 12000 });
    await waitInflightZero(page);
    await sendChatAndWait(page, '晚晴，湖边风大吗？');
    assert.equal(mock.state.fishCalls.length, fishCallsBeforeCharB, 'Char B chat with auto-voice OFF must do 0 auto TTS');

    const charBMsgBubble = page.locator('[data-testid="chat-msg-assistant"]').last();
    const [synthChatBResp, audioChatBResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/synthesize') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.waitForResponse((r) => r.url().includes('/api/audio/') && r.request().method() === 'GET', {
        timeout: 12000,
      }),
      charBMsgBubble.locator('[data-testid="audio-play-btn"]').click(),
    ]);
    assert.equal(synthChatBResp.status(), 200);
    assert.equal(audioChatBResp.status(), 200);
    const audioHeadersB = await audioChatBResp.allHeaders();
    assert.equal((audioHeadersB['cache-control'] || '').toLowerCase(), 'private, no-cache');
    assert.ok((audioHeadersB.etag || '').length >= 10);
    assert.notEqual(audioHeadersB.etag, etagA, 'Char A & Char B distinct audio assets must have distinct ETags');
    assert.equal(mock.state.fishCalls[mock.state.fishCalls.length - 1].reference_id, VOICE_CHAR_B);
    await waitInflightZero(page);

    // Return to /settings Tab 4 -> click `tts-clear-cache-btn` -> verify 404 (default fetch == cache:"no-store")
    await page.goto(`${BASE_URL}/settings`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="settings-tab-voice-proactive"]', { timeout: 12000 });
    await page.click('[data-testid="settings-tab-voice-proactive"]');
    await page.waitForSelector('[data-testid="tts-cache-stats"]', { timeout: 12000 });
    await waitInflightZero(page);

    const cacheStatsBefore = await page.locator('[data-testid="tts-cache-stats"]').innerText();
    assert.ok(cacheStatsBefore.includes('4 条音频'), `Expected 4 cached assets before clear, got: ${cacheStatsBefore}`);

    const [clearResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/audio/cache') && r.request().method() === 'DELETE', {
        timeout: 12000,
      }),
      page.click('[data-testid="tts-clear-cache-btn"]'),
    ]);
    assert.equal(clearResp.status(), 200);
    await waitInflightZero(page);

    await page.waitForFunction(
      () => (document.querySelector('[data-testid="tts-cache-stats"]')?.textContent || '').includes('0 条音频'),
      null,
      { timeout: 10000 },
    );

    // Verify cleared audio URL returns 404 both on default browser fetch AND explicit cache:"no-store"
    expectingAudio404 = true;
    const cacheCheckAfterClear = await page.evaluate(
      async ({ url }) => {
        const defaultRes = await fetch(url);
        const noStoreRes = await fetch(url, { cache: 'no-store' });
        const msgRes = await fetch('/api/chat/timeline?channel=phone&room_key=phone:dm:char_a');
        const msgJson = await msgRes.json();
        return {
          defaultStatus: defaultRes.status,
          noStoreStatus: noStoreRes.status,
          messages: msgJson.messages || [],
        };
      },
      { url: synthChatAJson.audio_url },
    );
    expectingAudio404 = false;
    assert.equal(
      cacheCheckAfterClear.defaultStatus,
      404,
      `Default browser fetch after cache clear MUST return 404 (no stale 200), got ${cacheCheckAfterClear.defaultStatus}`,
    );
    assert.equal(
      cacheCheckAfterClear.noStoreStatus,
      404,
      `cache:"no-store" fetch after cache clear MUST return 404, got ${cacheCheckAfterClear.noStoreStatus}`,
    );
    const clearedMsgA = cacheCheckAfterClear.messages.find((m) => m.id === charALastAssistantMsg.id);
    assert.equal(
      clearedMsgA?.audio_asset_id ?? null,
      null,
      'Clearing audio cache must trigger FK ON DELETE SET NULL on timeline_messages.audio_asset_id',
    );
    console.log('[PASS] Phase 2: 0 auto-TTS, Char A/B manual play + headers + ETag/304, 2nd click 0 external calls, & cache clear 404 vs no-store verified');

    // =========================================================================
    // 3. M4-04 & M4-05: Proactive Settings, Test Push (`proactive-test-push-btn`),
    //    Blocked & Approved Opportunities, Audit Table (`proactive-records-table`),
    //    Phone DM `msg-proactive-badge`, & Reply "好呀" WireSnapshot Continuity
    // =========================================================================
    await page.setChecked('[data-testid="proactive-input-enabled"]', true);
    await page.fill('[data-testid="proactive-input-quiet-start"]', '23:30');
    await page.fill('[data-testid="proactive-input-quiet-end"]', '08:00');
    await page.click('[data-testid="proactive-intensity-balanced"]');
    await page.fill('[data-testid="proactive-input-daily-limit"]', '4');
    await page.fill('[data-testid="proactive-input-unanswered-pause"]', '2');
    await page.fill('[data-testid="proactive-input-cooldown"]', '10');
    await page.fill('[data-testid="proactive-input-judge-score"]', '70');
    await page.setChecked('[data-testid="proactive-input-ntfy-enabled"]', true);
    await page.fill('[data-testid="proactive-input-ntfy-url"]', MOCK_NTFY_BASE_URL);
    await page.fill('[data-testid="proactive-input-ntfy-topic"]', NTFY_TOPIC);
    await page.fill('[data-testid="proactive-input-public-base-url"]', BASE_URL);
    await page.fill('[data-testid="proactive-input-ntfy-token"]', NTFY_TOKEN);

    const [proSaveResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/proactive/config') && r.request().method() === 'PUT', {
        timeout: 12000,
      }),
      page.click('[data-testid="proactive-save-btn"]'),
    ]);
    assert.equal(proSaveResp.status(), 200);
    const savedProCfg = await proSaveResp.json();
    await waitInflightZero(page);

    // Zero plaintext ntfy token leakage assertions (UI input, DOM, API, SQLite DB file)
    assert.equal(await page.inputValue('[data-testid="proactive-input-ntfy-token"]'), '');
    assert.ok(!JSON.stringify(savedProCfg).includes(NTFY_TOKEN), 'Plaintext ntfy token MUST NOT appear in PUT response');
    assert.equal(savedProCfg.has_ntfy_token, true);
    assert.equal(savedProCfg.ntfy_token_hint, '****7731');

    const proDomText = await page.evaluate(() => document.body.innerText);
    assert.ok(!proDomText.includes(NTFY_TOKEN), 'Plaintext ntfy token MUST NOT appear in DOM');

    const dbBytesAfterPro = fs.readFileSync(path.join(tmpDataDir, 'rp_town.db'));
    assert.ok(
      !dbBytesAfterPro.includes(Buffer.from(NTFY_TOKEN, 'utf8')),
      'Plaintext ntfy token MUST NOT exist in SQLite DB file on disk',
    );

    // Click "一键测试手机推送" (`proactive-test-push-btn`)
    await page.selectOption('[data-testid="proactive-test-char"]', 'char_a');
    const testPushText = '来自林小雨的 M4 测试推送通知';
    await page.fill('[data-testid="proactive-test-text"]', testPushText);

    const [testPushResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/proactive/test-push') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.click('[data-testid="proactive-test-push-btn"]'),
    ]);
    assert.equal(testPushResp.status(), 200);
    const testPushJson = await testPushResp.json();
    assert.equal(testPushJson.ok, true);
    assert.equal(testPushJson.delivery_channel, 'ntfy');
    await waitInflightZero(page);

    // Verify [STUB] ntfy received Title / Click / Authorization headers & body
    assert.equal(mock.state.ntfyCalls.length, 1, 'Expected 1 [STUB] ntfy push for test-push');
    const ntfyTestCall = mock.state.ntfyCalls[0];
    assert.equal(ntfyTestCall.topic, NTFY_TOPIC);
    assert.equal(ntfyTestCall.titleDecoded, '林小雨', `Expected decoded Title "林小雨", got "${ntfyTestCall.titleDecoded}"`);
    assert.equal(ntfyTestCall.click, `${BASE_URL}/phone/char_a`);
    assert.equal(ntfyTestCall.authorization, `Bearer ${NTFY_TOKEN}`);
    assert.ok(ntfyTestCall.body.includes(testPushText));

    // Verify UI honest test-push result banner
    await page.waitForSelector('[data-testid="proactive-test-push-result"]', { timeout: 10000 });
    const testPushUiText = await page.locator('[data-testid="proactive-test-push-result"]').innerText();
    assert.ok(testPushUiText.includes('测试推送已成功投递'), `Unexpected test-push banner: ${testPushUiText}`);
    assert.ok(testPushUiText.includes('ntfy'), `Expected delivery channel ntfy in banner: ${testPushUiText}`);

    // Trigger real backend ProactiveEngine evaluations (quiet_hours, unverified_self_claim, fail_closed, & approved night-snack)
    const judgeCallsBeforeBatch = mock.state.judgeCalls.length;
    const ntfyCallsBeforeBatch = mock.state.ntfyCalls.length;
    const engineBatch = await runRealProactiveEngineBatch(tmpDataDir);

    assert.equal(engineBatch.quiet.allowed, false);
    assert.equal(engineBatch.quiet.gate, 'quiet_hours');
    assert.equal(engineBatch.claim.allowed, false);
    assert.equal(engineBatch.claim.gate, 'unverified_self_claim');
    assert.equal(engineBatch.fail_closed.allowed, false);
    assert.equal(engineBatch.fail_closed.gate, 'persona_judge');
    assert.equal(engineBatch.approved.allowed, true);
    assert.equal(engineBatch.approved.action, 'sent');
    assert.ok(engineBatch.approved.message_id > 0, 'Approved proactive message must persist timeline_messages.id');

    // Only fail_closed + approved called PersonaJudge (quiet_hours & unverified_self_claim stopped at 0ms!)
    assert.equal(
      mock.state.judgeCalls.length - judgeCallsBeforeBatch,
      2,
      'Expected exactly 2 PersonaJudge LLM calls (quiet_hours & unverified_self_claim must block at 0ms)',
    );
    // Only approved opportunity dispatched to ntfy!
    assert.equal(
      mock.state.ntfyCalls.length - ntfyCallsBeforeBatch,
      1,
      'Only approved proactive message may trigger ntfy push',
    );
    const ntfyProactiveCall = mock.state.ntfyCalls[mock.state.ntfyCalls.length - 1];
    assert.equal(ntfyProactiveCall.titleDecoded, '林小雨');
    assert.equal(ntfyProactiveCall.click, `${BASE_URL}/phone/char_a`);
    assert.equal(ntfyProactiveCall.authorization, `Bearer ${NTFY_TOKEN}`);
    assert.ok(ntfyProactiveCall.body.includes(PROACTIVE_NIGHT_SNACK));

    // Refresh `proactive-records-table` via UI button & inspect all rows (excluding .empty-row)
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/proactive/records') && r.request().method() === 'GET', {
        timeout: 12000,
      }),
      page.click('[data-testid="proactive-records-refresh-btn"]'),
    ]);
    await waitInflightZero(page);

    const recordRowCount = await page
      .locator('[data-testid="proactive-records-table"] tbody tr:not(.empty-row)')
      .count();
    assert.equal(
      recordRowCount,
      5,
      `Expected 5 proactive records (test_push + quiet + claim + fail_closed + approved), got ${recordRowCount}`,
    );

    const recordsTableText = await page.locator('[data-testid="proactive-records-table"]').innerText();
    assert.ok(recordsTableText.includes('quiet_hours'), 'proactive-records-table must display quiet_hours block reason');
    assert.ok(
      recordsTableText.includes('unverified_self_claim'),
      'proactive-records-table must display unverified_self_claim block reason',
    );
    assert.ok(
      recordsTableText.includes('fail_closed'),
      'proactive-records-table must display PersonaJudge fail_closed block reason',
    );
    assert.ok(
      recordsTableText.includes('已投递') && recordsTableText.includes('ntfy') && recordsTableText.includes('得分 92'),
      `proactive-records-table must display dispatched ntfy & judge score 92; got:\n${recordsTableText}`,
    );
    assert.ok(
      recordsTableText.includes(`msg#${engineBatch.approved.message_id}`),
      `proactive-records-table must link approved record to msg#${engineBatch.approved.message_id}`,
    );

    // ---- Dual-viewport check & screenshots for `/settings` (Tab 4 voice-proactive) ----
    // Dismiss transient toast stack so full page header & controls are unobstructed in screenshots
    const toastCloseBtns = page.locator('button[aria-label="关闭提示"]');
    const toastBtnCount = await toastCloseBtns.count();
    for (let i = toastBtnCount - 1; i >= 0; i--) {
      try {
        await toastCloseBtns.nth(i).click({ timeout: 500 });
      } catch {
        // toast already auto-dismissed
      }
    }

    await assertZeroHorizontalOverflow(page, '/settings (voice-proactive) desktop (1440x900)');
    await page.evaluate(() => window.scrollTo(0, 0));
    const shotSettingsTopDesktop = path.join(SHOTS_OUT, 'm4_settings_tts_desktop_1440x900.png');
    await page.screenshot({ path: shotSettingsTopDesktop, fullPage: false });

    await page.locator('[data-testid="proactive-test-push-btn"]').scrollIntoViewIfNeeded();
    const shotSettingsProactiveDesktop = path.join(SHOTS_OUT, 'm4_settings_proactive_records_desktop_1440x900.png');
    await page.screenshot({ path: shotSettingsProactiveDesktop, fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await assertZeroHorizontalOverflow(page, '/settings (voice-proactive) mobile (390x844)');
    await page.evaluate(() => window.scrollTo(0, 0));
    const shotSettingsMobile = path.join(SHOTS_OUT, 'm4_settings_voice_proactive_mobile_390x844.png');
    await page.screenshot({ path: shotSettingsMobile, fullPage: false });
    await page.setViewportSize({ width: 1440, height: 900 });

    console.log('[PASS] Phase 3A: Proactive config (0 token echo), test-push headers, 3 blocked gates + 1 approved push, records table, & /settings dual-viewport verified');

    // =========================================================================
    // 4. M4-05: Open Char A Phone DM -> Verify Proactive Message + `msg-proactive-badge`
    //    -> Reply "好呀" -> Verify Outbound WireSnapshot Contains Night-Snack Message
    //    -> Re-synthesize Voice Bar + Dual-Viewport Chat Screenshots
    // =========================================================================
    await page.goto(`${BASE_URL}/phone/char_a`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="msg-proactive-badge"]', { timeout: 12000 });
    await waitInflightZero(page);

    const chatBodyBeforeReply = await page.evaluate(() => document.body.innerText);
    assert.ok(
      chatBodyBeforeReply.includes(PROACTIVE_NIGHT_SNACK),
      `Char A phone DM must display persisted proactive message "${PROACTIVE_NIGHT_SNACK}"`,
    );
    const badgeCount = await page.locator('[data-testid="msg-proactive-badge"]').count();
    assert.ok(badgeCount >= 1, 'Expected at least 1 msg-proactive-badge on Char A phone DM');

    // Reply "好呀" -> verify outbound LLM WireSnapshot & captured [STUB] request contain the night-snack proactive message!
    const mainCallsBeforeReply = mock.state.chatMainCalls.length;
    await sendChatAndWait(page, '好呀');

    assert.equal(mock.state.chatMainCalls.length, mainCallsBeforeReply + 1);
    const replyMainCall = mock.state.chatMainCalls[mock.state.chatMainCalls.length - 1];
    assert.equal(replyMainCall.char, 'char_a');
    assert.ok(
      replyMainCall.allText.includes(PROACTIVE_NIGHT_SNACK),
      `[STUB] outbound LLM request for "好呀" MUST include proactive message "${PROACTIVE_NIGHT_SNACK}"`,
    );
    assert.ok(
      replyMainCall.allText.includes('好呀'),
      '[STUB] outbound LLM request MUST include user reply "好呀"',
    );

    const latestTrace = await page.evaluate(async () => (await fetch('/api/traces/latest-chat')).json());
    const wireRequestStr = JSON.stringify(latestTrace?.trace?.wire_request || {});
    assert.ok(
      wireRequestStr.includes(PROACTIVE_NIGHT_SNACK),
      `GET /api/traces/latest-chat wire_request MUST contain "${PROACTIVE_NIGHT_SNACK}"`,
    );
    assert.ok(
      wireRequestStr.includes('好呀'),
      'GET /api/traces/latest-chat wire_request MUST contain user reply "好呀"',
    );

    const latestAssistantText = await page.locator('[data-testid="chat-msg-assistant"]').last().innerText();
    assert.ok(
      latestAssistantText.includes('拉面铺'),
      `Expected Char A reply to continue night-snack topic seamlessly, got: ${latestAssistantText}`,
    );

    // Click `audio-play-btn` on the latest Char A reply so our chat screenshots display BOTH active voice bar & proactive badge!
    const lastBubble = page.locator('[data-testid="chat-msg-assistant"]').last();
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/tts/synthesize') && r.request().method() === 'POST', {
        timeout: 12000,
      }),
      page.waitForResponse((r) => r.url().includes('/api/audio/') && r.request().method() === 'GET', {
        timeout: 12000,
      }),
      lastBubble.locator('[data-testid="audio-play-btn"]').click(),
    ]);
    await waitInflightZero(page);
    await page.waitForFunction(
      () => {
        const players = document.querySelectorAll('[data-testid="chat-msg-assistant"] [data-testid="audio-player"]');
        const el = players[players.length - 1];
        return el && Number.isFinite(el.duration) && el.duration > 0 && el.error === null;
      },
      null,
      { timeout: 10000 },
    );
    assert.equal(await lastBubble.locator('[data-testid="audio-error"]').count(), 0);

    // ---- Dual-viewport check & screenshots for `/phone/char_a` (with active voice bar + proactive badge) ----
    await assertZeroHorizontalOverflow(page, '/phone/char_a (audio + proactive) desktop (1440x900)');
    const shotChatDesktop = path.join(SHOTS_OUT, 'm4_chat_audio_proactive_desktop_1440x900.png');
    await page.screenshot({ path: shotChatDesktop, fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await assertZeroHorizontalOverflow(page, '/phone/char_a (audio + proactive) mobile (390x844)');
    const shotChatMobile = path.join(SHOTS_OUT, 'm4_chat_audio_proactive_mobile_390x844.png');
    await page.screenshot({ path: shotChatMobile, fullPage: false });
    await page.setViewportSize({ width: 1440, height: 900 });

    console.log('[PASS] Phase 4: Proactive message badge in /phone/char_a, reply "好呀" WireSnapshot continuity, active voice bar, & dual-viewport chat verified');
    console.log(
      `[SHOT] Saved screenshots:\n  - ${shotSettingsTopDesktop}\n  - ${shotSettingsProactiveDesktop}\n  - ${shotSettingsMobile}\n  - ${shotChatDesktop}\n  - ${shotChatMobile}`,
    );

    // Final error guard
    assert.equal(pageErrors.length, 0, `Unexpected browser pageerrors: ${pageErrors.join(' | ')}`);
    assert.equal(consoleErrors.length, 0, `Unexpected browser console errors: ${consoleErrors.join(' | ')}`);

    console.log(
      '=== ALL M4 FULL TRUE-BROWSER E2E CHECKS (M4-01 ~ M4-05) PASSED [External Fish Audio / LLM / ntfy = STUB] ===',
    );
  } finally {
    if (browser) {
      try {
        await browser.close();
      } catch {}
    }
    await stopBackend(backend);
    await new Promise((r) => mock.server.close(r));
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
    const portBackendStillUp = await isPortListening(PORT);
    const portMockStillUp = await isPortListening(MOCK_PORT);
    console.log(
      `[M4 E2E Cleanup] tmpDataDir removed=${!fs.existsSync(tmpDataDir)}, port ${PORT} listening=${portBackendStillUp}, port ${MOCK_PORT} listening=${portMockStillUp}`,
    );
    if (portBackendStillUp || portMockStillUp) {
      process.exitCode = 1;
    }
  }
}

main().catch((err) => {
  console.error('[M4-FULL E2E FAILED]', err);
  process.exit(1);
});
