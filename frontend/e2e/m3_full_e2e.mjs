/**
 * M3 Full True-Browser E2E Acceptance Suite (Chrome 152 + playwright-core)
 *
 * Covers ACCEPTANCE.md M3-01 ~ M3-08 (including M3-07b, M3-07c) end-to-end against
 * the real FastAPI/Uvicorn backend (127.0.0.1:18412) + built Vite frontend + real Chrome 152:
 *  - [STUB] Local deterministic OpenAI-compatible HTTP server (127.0.0.1:18497) stands in ONLY
 *    for external paid LLM & Embedding APIs; all DB/SQLite WAL/FTS5/NumPy vectors/FastAPI auth/
 *    WebSockets/SSE/React UI/Uvicorn process lifecycle are 100% real.
 *
 * Scenarios verified:
 *  1. M3-08: Offline dual-character backstage theater & per-character independent daily diary UI
 *     on `/schedule` ("幕后小剧场 & 角色日记" tab) via real `POST /api/schedules/tick` button click,
 *     verifying `backstage-list` & `diary-list` character isolation and dual-viewport zero overflow.
 *  2. M3-01 & M3-03: Dual-character co-room "air reading" (读空气) in `/room/home_living`:
 *     (a) `@苏晚晴` -> only char_b replies (air_judge calls === 0);
 *     (b) `你们俩都在干嘛` -> both reply (air_judge calls === 0);
 *     (c) `苏晚晴 和 林小雨 过来一下` -> strict serial char_b first, char_a second, and char_a's
 *         outbound request verbatim contains char_b's full reply (air_judge calls === 0);
 *     (d) M3-03 bot-to-bot chain capped at `max_bot_chain=1` AND `[SILENT]` swallows bubble cleanly
 *         with 0 blank bubbles and 0 `[SILENT]` rows persisted.
 *  3. M3-04 & M3-05: Worldbook UI on `/knowledge` ("世界书" tab):
 *     Create constant / keyword (with `not_any`) / place-scoped / mutual recursion loop R1<->R2 /
 *     low-priority filler entries -> verify Hit Tester (`wb-tester`) matched & `dropped_items`
 *     budget trim -> real JSON download Export -> delete all -> Import replace -> assert exact
 *     element-by-element set equality with empty diff.
 *  4. M3-07, M3-07b, M3-07c: Character-isolated Long-Term Memory + Core Cards + Recall Debugger +
 *     One-Sentence Curation/Undo + Cross-Restart Hard Delete:
 *     - Char A Core Card ("芒果过敏") & normal / imprint / tone_only / avoid_unless_asked /
 *       yesterday episodic / delete-target memories created via `/knowledge` UI;
 *     - Switch to Char B tab: assert Char A's core cards, memory list items, and Recall Tester
 *       hits appear strictly 0 times;
 *     - Switch back to Char A Recall Tester: verify `摸摸头` (`skip_low_info`),
 *       `吃晚饭了吗` (`current_state_guard`), `昨天聊了啥` (`time_window`), and standard recall
 *       3 consecutive times (`blocked_candidates` contains `avoid_unless_asked`, `tone_only`
 *       never leaks verbatim into `<relevant_memories>`, 0 machine score fields in prompt blocks,
 *       and 3x `recall-test` leaves `reinforcement_count` increment strictly === 0), plus 503
 *       embedding graceful degradation (`degraded_to_fts` badge);
 *     - Real chat turn triggers one-sentence curation (`memory-curated-badge` + `[撤销]` button)
 *       and verifies clicking `[撤销]` cleanly restores old memory status from `superseded` -> `active`;
 *     - Physical hard delete of target memory -> ACTUALLY STOP & RESTART Uvicorn process (new PID)
 *       -> reload page & re-run recall test verifying 0 residue across restart!
 *  5. Dual-viewport (`1440x900` & `390x844`) zero horizontal overflow on `/knowledge` and `/schedule`,
 *     capturing crisp full-window desktop & mobile screenshots of `/knowledge` to `M3_SHOTS_DIR`.
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const BACKEND_DIR = path.join(REPO_ROOT, 'backend');
const PYTHON_BIN = process.env.PYTHON_BIN || path.join(BACKEND_DIR, '.venv', 'bin', 'python');
const CHROME_PATH = process.env.CHROME_PATH || '/usr/bin/google-chrome';

const PORT = Number(process.env.M3_E2E_PORT || 18412);
const MOCK_PORT = Number(process.env.M3_MOCK_PORT || 18497);
const BASE_URL = `http://127.0.0.1:${PORT}`;
const MOCK_BASE_URL = `http://127.0.0.1:${MOCK_PORT}/v1`;
const PASSWORD = 'M3FullE2ePassword!2026';
const SHOTS_OUT = process.env.M3_SHOTS_DIR || '/tmp/m3_full_shots';

// ---------------------------------------------------------------------------
// Date / Timezone Helpers (Asia/Shanghai)
// ---------------------------------------------------------------------------

function getShanghaiDateParts(offsetDays = 0) {
  const dt = new Date(Date.now() + offsetDays * 86400 * 1000);
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    hour12: false,
  }).formatToParts(dt);
  const get = (t) => parts.find((p) => p.type === t)?.value || '';
  const localDate = `${get('year')}-${get('month')}-${get('day')}`;
  const rawHour = Number.parseInt(get('hour'), 10);
  const hour = Number.isFinite(rawHour) ? rawHour % 24 : 12;
  return { localDate, hour };
}

function getYesterdayNoonUtcIso() {
  const { localDate } = getShanghaiDateParts(-1);
  // 12:00 Asia/Shanghai === 04:00:00Z UTC
  return `${localDate}T04:00:00Z`;
}

// ---------------------------------------------------------------------------
// [STUB] Deterministic Embedding Vector Helper (8-dim normalized)
// ---------------------------------------------------------------------------

function stubEmbedVector(text) {
  const dims = 8;
  const vec = new Array(dims).fill(0.05);
  const s = String(text || '');
  const buckets = [
    ['橘子汽水', '秘境星辰钥匙', '天台', '水果茶'],
    ['猫', '橘猫', '讨厌猫', '宠物'],
    ['雨夜', '考试', '宿舍', '委屈'],
    ['银手链', '奶奶', '难过', '礼物'],
    ['蓝盒子', 'DEL9981', '阁楼', '待删'],
    ['樱花', '拿铁', '昨天', '配方'],
    ['芒果', '过敏', '甜点', '饮品'],
    ['客厅', '书签', '咖啡', '手冲'],
  ];
  for (let i = 0; i < dims; i++) {
    for (const kw of buckets[i]) {
      if (s.includes(kw)) {
        vec[i] += 1.5;
      }
    }
  }
  const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0)) || 1;
  return vec.map((v) => Number((v / norm).toFixed(6)));
}

// ---------------------------------------------------------------------------
// [STUB] Local OpenAI-Compatible Mock Upstream (127.0.0.1:18497)
// ---------------------------------------------------------------------------

function startMockUpstream() {
  const { localDate: todayDate, hour: currentHour } = getShanghaiDateParts(0);
  const state = {
    embedFail503: false,
    chatMainCalls: [],
    airJudgeCalls: [],
    utilityCalls: [],
    embeddingCalls: [],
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
        usage: { prompt_tokens: 120, completion_tokens: 28, total_tokens: 148 },
      })}\n\n`,
    );
    res.write('data: [DONE]\n\n');
    res.end();
  }

  function writeJsonReply(res, content) {
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(
      JSON.stringify({
        id: 'chatcmpl-m3-stub',
        object: 'chat.completion',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content },
            finish_reason: 'stop',
          },
        ],
        usage: { prompt_tokens: 90, completion_tokens: 45, total_tokens: 135 },
      }),
    );
  }

  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok', stub: true }));
      return;
    }
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          object: 'list',
          data: [
            { id: 'mock-rp-main' },
            { id: 'mock-cheap-mini' },
            { id: 'mock-embed-8d' },
          ],
        }),
      );
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/embeddings') {
      let bodyStr = '';
      req.on('data', (c) => {
        bodyStr += c;
      });
      req.on('end', () => {
        const body = JSON.parse(bodyStr || '{}');
        state.embeddingCalls.push({ model: body.model, count: Array.isArray(body.input) ? body.input.length : 1 });
        if (state.embedFail503) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'Simulated 503 embedding outage [STUB]' } }));
          return;
        }
        const inputs = Array.isArray(body.input) ? body.input : [String(body.input || '')];
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(
          JSON.stringify({
            object: 'list',
            model: body.model || 'mock-embed-8d',
            data: inputs.map((txt, index) => ({
              object: 'embedding',
              index,
              embedding: stubEmbedVector(txt),
            })),
          }),
        );
      });
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/systemone') {
      let bodyStr = '';
      req.on('data', (c) => {
        bodyStr += c;
      });
      req.on('end', () => {
        const body = JSON.parse(bodyStr || '{}');
        state.airJudgeCalls.push({
          model: body.model,
          protocol: 'decision_systemone',
          questionKeys: Object.keys(body.questions || {}),
        });
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(
          JSON.stringify({
            answers: {
              primary_speaker: {
                type: 'choice',
                choice: 'c1',
                probabilities: { c0: 0.15, c1: 0.85 },
                confidence: 0.85,
              },
              speak_0: { type: 'noul', noul: 0.2, confidence: 0.8 },
              speak_1: { type: 'noul', noul: 0.9, confidence: 0.9 },
              allow_followup: { type: 'noul', noul: 0.2, confidence: 0.8 },
            },
            usage: { input_tokens: 64, output_tokens: 0 },
          }),
        );
      });
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      let bodyStr = '';
      req.on('data', (c) => {
        bodyStr += c;
      });
      req.on('end', () => {
        const body = JSON.parse(bodyStr || '{}');
        const messages = Array.isArray(body.messages) ? body.messages : [];
        const sysPrompt = String(messages[0]?.content || '');
        const userPrompts = messages.filter((m) => m.role === 'user').map((m) => String(m.content || ''));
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

        // ---- Cheap utility model routes (`mock-cheap-mini`) ----
        // Note: backend `LLMClient.complete()` streams internally (`stream: true`), so dispatch by model/purpose!
        if (body.model !== 'mock-rp-main') {
          state.utilityCalls.push({ model: body.model, sysHead: sysPrompt.slice(0, 80) });

          // 1. Air judge (should NEVER be called for M3-01 0ms funnel!)
          if (sysPrompt.includes('读空气') || (sysPrompt.includes('targets') && sysPrompt.includes('followup'))) {
            state.airJudgeCalls.push({ model: body.model, lastUserText });
            sendReply(JSON.stringify({ targets: ['char_b'], followup: false, reason: 'stub_judge' }));
            return;
          }

          // 2. Schedule planner (24 hours; keep current hour awake in home_living)
          if (allText.includes('daily_outfit') && allText.includes('24')) {
            const isCharB = allText.includes('苏晚晴') || allText.includes('char_b');
            const bedroom = isCharB ? 'home_char_b_bedroom' : 'home_char_a_bedroom';
            const slots = Array.from({ length: 24 }, (_, h) => {
              const isSleep = h !== currentHour && (h < 7 || h >= 23);
              return {
                hour: h,
                room_id: isSleep ? bedroom : 'home_living',
                activity: isSleep
                  ? '安稳睡觉休息'
                  : isCharB
                    ? '在客厅整理手冲豆与书签'
                    : '在客厅翻看画册泡热可可',
                detail_note: '安静温馨的小镇日常',
                companion_with: [],
              };
            });
            sendReply(
              JSON.stringify({
                town_weather: '晴朗微风',
                daily_outfit: isCharB ? '浅杏针织开衫配深棕长裙' : '奶白卫衣配浅蓝牛仔裤',
                slots,
              }),
            );
            return;
          }

          // 3. Schedule revisor (no revision needed during M3 E2E)
          if (sysPrompt.includes('should_revise') || allText.includes('"should_revise"')) {
            sendReply(JSON.stringify({ should_revise: false, revisions: [] }));
            return;
          }

          // 4. Offline dual-character backstage theater
          if (sysPrompt.includes('幕后日常推演助手')) {
            sendReply(
              JSON.stringify({
                turns: [
                  {
                    speaker_id: 'char_a',
                    content: '晚晴，刚煮好的桂花乌龙茶香气飘满整个客厅啦，你要不要先尝一口？',
                  },
                  {
                    speaker_id: 'char_b',
                    content: '好呀小雨，我刚好把茶几上的书签理齐了，趁热喝一杯正合适。',
                  },
                  {
                    speaker_id: 'char_a',
                    content: '那我多留半壶温着，等会儿阿辰回来也能喝到热乎的。',
                  },
                ],
              }),
            );
            return;
          }

          // 5. Daily diary (strictly QA-compliant, character-isolated, zero numeric state leaks)
          if (sysPrompt.includes('睡前日记') || sysPrompt.includes('4 级证据边界')) {
            if (sysPrompt.includes('苏晚晴')) {
              sendReply(
                '今晚夜风很轻，静下来记几笔。白天的安排大多还停留在原本的打算里，没敢轻易算作完成，只在灯下慢悠悠听着窗外蝉鸣与翻页声。心里很安稳，晚晴专属日记印记_CHARB_DIARY。',
              );
            } else {
              sendReply(
                '夜深了，坐在窗边把今天的思绪收拢进笔记本。日程里那些原本想做的事暂时没有确切落定，倒是在安静发呆的片刻觉得整个人松弛下来。小雨专属日记印记_CHARA_DIARY。',
              );
            }
            return;
          }

          // 6. One-sentence memory curation ("不对，我最近领养了橘猫超喜欢猫...")
          if (sysPrompt.includes('一句话纠偏器')) {
            let targetId = null;
            const arrStart = lastUserText.indexOf('[');
            const arrEnd = lastUserText.lastIndexOf(']');
            if (arrStart !== -1 && arrEnd > arrStart) {
              try {
                const candidates = JSON.parse(lastUserText.slice(arrStart, arrEnd + 1));
                if (Array.isArray(candidates)) {
                  const found = candidates.find((c) => String(c?.content || '').includes('讨厌猫'));
                  if (found && Number.isInteger(Number(found.id))) {
                    targetId = Number(found.id);
                  }
                }
              } catch {
                // fallback handled below
              }
            }
            if (targetId !== null) {
              sendReply(
                JSON.stringify({
                  should_mutate: true,
                  summary: '改口：不再讨厌猫，领养了橘猫且超喜欢猫',
                  operations: [
                    {
                      action: 'supersede',
                      target_memory_id: targetId,
                      new_content: '阿辰最近领养了一只橘猫，现在超级喜欢猫。',
                      polarity: 'affirm',
                      atom_type: 'preference',
                      importance: 0.88,
                      mention_policy: 'direct',
                      feedback_tag: 'corrected',
                    },
                  ],
                }),
              );
            } else {
              sendReply(
                JSON.stringify({ should_mutate: false, summary: '无匹配候选', operations: [] }),
              );
            }
            return;
          }

          // 7. Batch memory summarizer fallback
          if (sysPrompt.includes('长期记忆沉淀器')) {
            sendReply(
              JSON.stringify({
                summary: '和阿辰在客厅轻松闲聊。',
                self_experience: '今天和大家聊天感觉很安心。',
                importance: 0.45,
                topics: ['客厅'],
                key_facts: [],
                entities_relations: [],
              }),
            );
            return;
          }

          sendReply(JSON.stringify({ ok: true }));
          return;
        }

        // ---- Streaming main character dialogue (`chat_main`) ----
        const isCharB = sysPrompt.startsWith('你是苏晚晴');
        const isCharA = sysPrompt.startsWith('你是林小雨');
        const speakerId = isCharB ? 'char_b' : isCharA ? 'char_a' : 'unknown';

        state.chatMainCalls.push({
          speakerId,
          model: body.model,
          sysPrompt,
          messages,
          allText,
          lastUserText,
        });

        let reply = isCharB ? '晚晴在听呢，怎么啦？' : '小雨在呢，有什么事呀？';
        const thought = isCharB ? '轻声回应一下眼前的话题。' : '认真听着阿辰说的话。';

        // M3-01 Scenario 1: @苏晚晴 你好呀
        if (lastUserText.includes('@苏晚晴')) {
          reply = '晚晴听见你点名啦，你好呀阿辰！';
        }
        // M3-01 Scenario 2: 你们俩都在干嘛
        else if (lastUserText.includes('你们俩都在干嘛')) {
          reply = isCharB
            ? '晚晴正在客厅这边整理书签呢。'
            : '小雨正在客厅翻看刚才的画册呀。';
        }
        // M3-01 Scenario 3: 苏晚晴 和 林小雨 过来一下 (strict serial: B first, A sees B's reply!)
        else if (lastUserText.includes('苏晚晴') && lastUserText.includes('林小雨') && lastUserText.includes('过来一下')) {
          if (isCharB) {
            reply = '晚晴先过来啦，带上了专属串行暗号_M301！';
          } else {
            reply = allText.includes('专属串行暗号_M301')
              ? '小雨听见晚晴说专属串行暗号_M301啦，我也马上过来！'
              : '小雨没看见晚晴先说话。';
          }
        }
        // M3-03 Part 1: max_bot_chain=1 -> A calls B -> B calls A -> MUST STOP!
        else if (lastUserText.includes('书架上的书签')) {
          if (isCharA) {
            reply = '我来看看书架，苏晚晴你顺手帮我递一下那枚铜书签吧！';
          } else {
            reply = '给你铜书签，林小雨你也歇一会儿喝口茶吧！';
          }
        }
        // M3-03 Part 2: [SILENT] swallowing -> A calls B -> B outputs [SILENT]
        else if (lastUserText.includes('今天客厅真安静')) {
          if (isCharA) {
            reply = '今天客厅真的好安静呀，苏晚晴你说呢？';
          } else {
            reply = '[SILENT]';
          }
        }
        // M3-07c Core Card + normal recall turn
        else if (lastUserText.includes('点杯水果茶')) {
          reply = allText.includes('芒果过敏')
            ? '放心，我知道你芒果过敏，给你点一杯不含芒果的鲜橙乌龙茶，再顺便聊聊橘子汽水吧！'
            : '好呀，来一杯水果茶。';
        }
        // M3-07c One-sentence curation turn
        else if (lastUserText.includes('领养了橘猫')) {
          reply = '哇，原来你最近领养了橘猫而且超级喜欢猫呀！那我赶紧更新对你的印象啦。';
        }

        writeSseReply(res, reply, reply === '[SILENT]' ? '' : thought);
      });
      return;
    }

    res.writeHead(404);
    res.end();
  });

  return new Promise((resolve) =>
    server.listen(MOCK_PORT, '127.0.0.1', () => resolve({ server, state, todayDate, currentHour })),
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
    await new Promise((r) => setTimeout(r, 200));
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
  // Confirm port has actually closed before returning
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
  const afterCount = await page.locator('[data-testid="chat-msg-assistant"]:not(.empty-row)').count();
  return { beforeCount, afterCount };
}

// ---------------------------------------------------------------------------
// Worldbook UI Helpers
// ---------------------------------------------------------------------------

async function createWorldbookEntryViaUi(page, entry) {
  await page.click('[data-testid="wb-add-btn"]');
  await page.waitForSelector('[data-testid="wb-name-input"]');
  await page.fill('[data-testid="wb-name-input"]', entry.name);
  await page.selectOption('[data-testid="wb-trigger-mode-select"]', entry.trigger_mode);
  if (entry.insertion_slot) {
    await page.selectOption('[data-testid="wb-insertion-slot-select"]', entry.insertion_slot);
  }
  if (entry.keywords) {
    await page.fill('[data-testid="wb-keywords-input"]', entry.keywords);
  }
  if (entry.secondary_keys) {
    await page.fill('[data-testid="wb-secondary-keys-input"]', entry.secondary_keys);
  }
  if (entry.secondary_logic) {
    await page.selectOption('[data-testid="wb-secondary-logic-select"]', entry.secondary_logic);
  }
  if (entry.priority !== undefined) {
    await page.fill('[data-testid="wb-priority-input"]', String(entry.priority));
  }
  if (entry.scope_character_id) {
    await page.selectOption('[data-testid="wb-scope-character-select"]', entry.scope_character_id);
  }
  if (entry.scope_place_id) {
    await page.selectOption('[data-testid="wb-scope-place-select"]', entry.scope_place_id);
  }
  if (entry.scope_room_id) {
    await page.selectOption('[data-testid="wb-scope-room-select"]', entry.scope_room_id);
  }
  await page.fill('[data-testid="wb-content-input"]', entry.content);
  await page.click('[data-testid="wb-save-btn"]');
  await page.waitForSelector('[data-testid="wb-name-input"]', { state: 'detached', timeout: 10000 });
  await waitInflightZero(page);
}

function normalizeWorldbookSet(entries) {
  return entries
    .map((e) => ({
      name: e.name,
      enabled: Boolean(e.enabled),
      trigger_mode: e.trigger_mode,
      keywords: [...(e.keywords || [])],
      secondary_keys: [...(e.secondary_keys || [])],
      secondary_logic: e.secondary_logic,
      content: e.content,
      insertion_slot: e.insertion_slot,
      priority: Number(e.priority),
      scope_character_id: e.scope_character_id || null,
      scope_place_id: e.scope_place_id || null,
      scope_room_id: e.scope_room_id || null,
    }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

// ---------------------------------------------------------------------------
// Memory & Core Card UI Helpers
// ---------------------------------------------------------------------------

async function createMemoryViaUi(page, mem) {
  await page.click('[data-testid="memory-add-btn"]');
  await page.waitForSelector('[data-testid="memory-content-input"]');
  if (mem.tier) await page.selectOption('[data-testid="memory-tier-select"]', mem.tier);
  if (mem.imprint_level) await page.selectOption('[data-testid="memory-imprint-select"]', mem.imprint_level);
  if (mem.mention_policy) await page.selectOption('[data-testid="memory-policy-select"]', mem.mention_policy);
  if (mem.polarity) await page.selectOption('[data-testid="memory-polarity-select"]', mem.polarity);
  if (mem.atom_type) await page.selectOption('[data-testid="memory-atom-type-select"]', mem.atom_type);
  if (mem.durability) await page.selectOption('[data-testid="memory-durability-select"]', mem.durability);
  if (mem.importance !== undefined) {
    await page.fill('[data-testid="memory-importance-input"]', String(mem.importance));
  }
  if (mem.subject) await page.fill('[data-testid="memory-subject-input"]', mem.subject);
  await page.fill('[data-testid="memory-content-input"]', mem.content);
  if (mem.evidence_excerpt) {
    await page.fill('[data-testid="memory-excerpt-input"]', mem.evidence_excerpt);
  }
  if (mem.topics) {
    await page.fill('[data-testid="memory-topics-input"]', mem.topics);
  }
  await page.click('[data-testid="memory-save-btn"]');
  await page.waitForSelector('[data-testid="memory-content-input"]', { state: 'detached', timeout: 10000 });
  await waitInflightZero(page);
}

async function runRecallTestViaUi(page, query) {
  await page.fill('[data-testid="recall-query-input"]', query);
  await page.click('[data-testid="recall-test-btn"]');
  await page.waitForSelector('[data-testid="recall-route-layer"]', { timeout: 12000 });
  await waitInflightZero(page);
  const routeLayer = (await page.locator('[data-testid="recall-route-layer"]').innerText()).trim();
  const hitsText = await page.locator('[data-testid="recall-hits-list"]').innerText();
  const briefingText = await page.locator('[data-testid="recall-briefing-preview"]').innerText();
  const relevantText = await page.locator('[data-testid="recall-relevant-preview"]').innerText();
  const blockedText = await page.locator('[data-testid="recall-blocked-list"]').innerText();
  const degradedVisible = (await page.locator('[data-testid="recall-degraded-badge"]').count()) > 0;
  return { routeLayer, hitsText, briefingText, relevantText, blockedText, degradedVisible };
}

// ---------------------------------------------------------------------------
// Main E2E Suite
// ---------------------------------------------------------------------------

async function main() {
  fs.mkdirSync(SHOTS_OUT, { recursive: true });
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rp_town_m3_e2e_'));
  console.log(`[M3 E2E] Starting isolated backend (${BASE_URL}) + [STUB] mock upstream (${MOCK_BASE_URL})`);
  console.log(`[M3 E2E] Temp data dir: ${tmpDataDir}`);

  const mock = await startMockUpstream();
  let backend = startBackend(tmpDataDir);
  let browser = null;
  const pageErrors = [];

  try {
    await waitForHealth();
    const initialBackendPid = backend.pid;
    assert.ok(initialBackendPid > 0, 'Backend PID should be positive');

    browser = await chromium.launch({
      executablePath: CHROME_PATH,
      headless: true,
      args: ['--no-sandbox', '--disable-dev-shm-usage'],
    });
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      acceptDownloads: true,
    });
    const page = await context.newPage();
    page.on('pageerror', (err) => {
      pageErrors.push(String(err));
      console.error('[browser pageerror]', err);
    });

    // =========================================================================
    // 0. Login + Seed [STUB] Providers, Model Routes, and Two Characters (A & B)
    // =========================================================================
    await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' });
    await page.fill('[data-testid="login-password"]', PASSWORD);
    await page.click('[data-testid="login-submit"]');
    await page.waitForSelector('[data-testid="nav-town"]', { timeout: 15000 });
    await waitInflightZero(page);

    const { localDate: yesterdayDate } = getShanghaiDateParts(-1);
    const seedResult = await page.evaluate(
      async ({ mockUrl, yDate, curDate, curHour }) => {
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
          id: 'prov_m3_main',
          name: '[STUB] M3 Main RP',
          protocol: 'openai_chat',
          base_url: mockUrl,
          api_key: 'sk-stub-m3-main-1111',
          is_aether_tunnel: true,
          models: ['mock-rp-main'],
        });
        await req('/api/providers', 'POST', {
          id: 'prov_m3_util',
          name: '[STUB] M3 Cheap Utility & Embed',
          protocol: 'openai_chat',
          base_url: mockUrl,
          api_key: 'sk-stub-m3-util-2222',
          is_aether_tunnel: false,
          models: ['mock-cheap-mini', 'mock-embed-8d'],
        });
        await req('/api/providers', 'POST', {
          id: 'prov_m3_decision',
          name: '[STUB] M3 Air Decision',
          protocol: 'decision_systemone',
          base_url: mockUrl,
          api_key: 'sk-stub-m3-decision-3333',
          is_aether_tunnel: false,
          models: ['mock-decision-jev'],
        });
        await req('/api/model-routes', 'PUT', {
          routes: [
            { purpose: 'chat_main', provider_id: 'prov_m3_main', model_id: 'mock-rp-main' },
            { purpose: 'utility_default', provider_id: 'prov_m3_util', model_id: 'mock-cheap-mini' },
            { purpose: 'air_judge_a', provider_id: 'prov_m3_decision', model_id: 'mock-decision-jev' },
            { purpose: 'schedule_planner', provider_id: 'prov_m3_util', model_id: 'mock-cheap-mini' },
            { purpose: 'schedule_revisor', provider_id: 'prov_m3_util', model_id: 'mock-cheap-mini' },
            { purpose: 'memory_summarizer', provider_id: 'prov_m3_util', model_id: 'mock-cheap-mini' },
            { purpose: 'embedding', provider_id: 'prov_m3_util', model_id: 'mock-embed-8d' },
            { purpose: 'backstage', provider_id: 'prov_m3_util', model_id: 'mock-cheap-mini' },
          ],
        });

        await req('/api/system/config', 'PUT', {
          user_persona: { name: '阿辰', description: '住在温馨小镇的主角。' },
          user_room_id: 'home_living',
          phone_debounce_enabled: false,
        });

        await req('/api/characters', 'POST', {
          id: 'char_a',
          name: '林小雨',
          aliases: ['小雨'],
          short_bio: '温柔细心，喜欢泡热可可与画水彩',
          persona_text: '你是林小雨，温柔细心，和{{user}}住在小镇里。',
          room_id: 'home_living',
          sort_order: 1,
        });
        await req('/api/characters', 'POST', {
          id: 'char_b',
          name: '苏晚晴',
          aliases: ['晚晴'],
          short_bio: '冷静幽默，擅长手冲咖啡与阅读',
          persona_text: '你是苏晚晴，冷静幽默，喜欢手冲咖啡与读书。',
          room_id: 'home_living',
          sort_order: 2,
        });

        // Generate yesterday + today schedules so tick triggers BOTH backstage & catch-up diary organically
        await req('/api/schedules/generate', 'POST', { date: yDate });
        const todaySched = await req('/api/schedules/generate', 'POST', { date: curDate });
        for (const s of todaySched.schedules || []) {
          const slot = (s.slots || []).find((x) => x.hour === curHour);
          if (slot) {
            await req(`/api/schedules/slots/${slot.id}`, 'PATCH', {
              room_id: 'home_living',
              activity: s.character_id === 'char_b' ? '在客厅整理书签与手冲豆' : '在客厅泡桂花乌龙茶',
            });
          }
        }
        return { ok: true };
      },
      {
        mockUrl: MOCK_BASE_URL,
        yDate: yesterdayDate,
        curDate: mock.todayDate,
        curHour: mock.currentHour,
      },
    );
    assert.ok(seedResult.ok);

    // =========================================================================
    // 1. M3-08: Offline Backstage Theater & Character-Isolated Diary UI (/schedule)
    //    Executed before any user chat messages so `last_user_dt` is naturally idle!
    // =========================================================================
    await page.goto(`${BASE_URL}/schedule`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="schedule-page"]', { timeout: 12000 });
    await waitInflightZero(page);
    await assertZeroHorizontalOverflow(page, '/schedule desktop (1440x900)');

    await page.click('[data-testid="schedule-tab-backstage"]');
    await page.waitForSelector('[data-testid="backstage-list"]');
    await page.waitForSelector('[data-testid="diary-list"]');
    await waitInflightZero(page);

    // Trigger real background life tick via UI button and inspect response!
    const [tickResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/schedules/tick') && r.request().method() === 'POST', {
        timeout: 15000,
      }),
      page.click('[data-testid="schedule-tick-btn"]'),
    ]);
    const tickJson = await tickResp.json().catch(() => null);
    assert.equal(tickResp.status(), 200, `Expected 200 from /api/schedules/tick, got ${tickResp.status()}`);
    assert.equal(tickJson?.tick?.backstage_generated, 1, 'Expected tick to generate 1 backstage theater session');
    assert.ok((tickJson?.tick?.diaries_generated || 0) >= 2, 'Expected tick to generate independent diaries for both characters');
    await waitInflightZero(page);
    try {
      await page.waitForFunction(
        () => {
          const bs = document.querySelector('[data-testid="backstage-list"]')?.textContent || '';
          const dy = document.querySelectorAll('[data-testid^="diary-card-"]:not(.empty-row)').length;
          return bs.includes('桂花乌龙茶') && dy >= 1;
        },
        null,
        { timeout: 10000 },
      );
    } catch (waitErr) {
      const diag = await page.evaluate(() => ({
        bsText: document.querySelector('[data-testid="backstage-list"]')?.textContent || '',
        dyText: document.querySelector('[data-testid="diary-list"]')?.textContent || '',
        dyCount: document.querySelectorAll('[data-testid^="diary-card-"]:not(.empty-row)').length,
      }));
      console.error('[M3-08 diagnostic]', JSON.stringify(diag), 'utilityCalls=', JSON.stringify(mock.state.utilityCalls));
      throw waitErr;
    }
    await waitInflightZero(page);

    const backstageText = await page.locator('[data-testid="backstage-list"]').innerText();
    assert.ok(backstageText.includes('桂花乌龙茶'), 'Expected backstage-list to render char_a dialogue');
    assert.ok(backstageText.includes('书签理齐了'), 'Expected backstage-list to render char_b dialogue');

    const charADiaryCount = await page.locator('[data-testid^="diary-card-"]:not(.empty-row)').count();
    assert.ok(charADiaryCount >= 1, `Expected >= 1 diary card for char_a, got ${charADiaryCount}`);
    const charADiaryText = await page.locator('[data-testid="diary-list"]').innerText();
    assert.ok(charADiaryText.includes('CHARA_DIARY'), 'Expected char_a diary text in diary-list');
    assert.ok(!charADiaryText.includes('CHARB_DIARY'), 'char_a diary-list MUST NOT leak char_b diary');

    // Switch to char_b tab -> verify independent char_b diary rendered cleanly
    await page.click('[data-testid="schedule-char-tab-char_b"]');
    await page.waitForFunction(
      () => (document.querySelector('[data-testid="diary-list"]')?.textContent || '').includes('CHARB_DIARY'),
      null,
      { timeout: 10000 },
    );
    await waitInflightZero(page);
    const charBDiaryText = await page.locator('[data-testid="diary-list"]').innerText();
    assert.ok(charBDiaryText.includes('CHARB_DIARY'), 'Expected char_b diary text in diary-list');
    assert.ok(!charBDiaryText.includes('CHARA_DIARY'), 'char_b diary-list MUST NOT leak char_a diary');

    // Mobile viewport overflow check on /schedule (backstage & diary tab)
    await page.setViewportSize({ width: 390, height: 844 });
    await assertZeroHorizontalOverflow(page, '/schedule mobile (390x844)');
    await page.setViewportSize({ width: 1440, height: 900 });
    console.log('[PASS] M3-08 Backstage theater & character-isolated daily diary UI + dual-viewport verified');

    // =========================================================================
    // 2. M3-01 & M3-03: Dual-Character Co-Room Air Reading + Chain Cap + [SILENT]
    // =========================================================================
    await page.goto(`${BASE_URL}/room/home_living`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 12000 });
    await waitInflightZero(page);

    // Confirm both characters are present in home_living
    const headerText = await page.locator('header, [data-testid="chat-title"]').first().locator('..').innerText();
    assert.ok(
      headerText.includes('林小雨') || headerText.includes('苏晚晴') || (await page.locator('body').innerText()).includes('在场：林小雨、苏晚晴'),
      'Expected both char_a and char_b present in home_living',
    );

    // ① @苏晚晴 -> ONLY char_b replies, air_judge === 0
    const r1 = await sendChatAndWait(page, '@苏晚晴 你好呀');
    assert.equal(r1.afterCount - r1.beforeCount, 1, 'Expected exactly 1 assistant bubble for @苏晚晴');
    const lastBubble1 = await page.locator('[data-testid="chat-msg-assistant"]').last().innerText();
    assert.ok(lastBubble1.includes('苏晚晴') && lastBubble1.includes('晚晴听见你点名啦'), `Unexpected bubble 1: ${lastBubble1}`);
    assert.equal(mock.state.airJudgeCalls.length, 0, '0ms @mention must not invoke air_judge');

    // ② 你们俩都在干嘛 -> BOTH reply, air_judge === 0
    const r2 = await sendChatAndWait(page, '你们俩都在干嘛');
    assert.equal(r2.afterCount - r2.beforeCount, 2, 'Expected exactly 2 assistant bubbles for group wake');
    const b2a = await page.locator('[data-testid="chat-msg-assistant"]').nth(r2.beforeCount).innerText();
    const b2b = await page.locator('[data-testid="chat-msg-assistant"]').nth(r2.beforeCount + 1).innerText();
    assert.ok(
      (b2a.includes('林小雨') && b2b.includes('苏晚晴')) || (b2a.includes('苏晚晴') && b2b.includes('林小雨')),
      `Expected both characters to reply, got: [${b2a}] / [${b2b}]`,
    );
    assert.equal(mock.state.airJudgeCalls.length, 0, '0ms group wake must not invoke air_judge');

    // ③ 苏晚晴 和 林小雨 过来一下 -> strict serial order: 苏晚晴 FIRST, 林小雨 SECOND & sees 苏晚晴 full reply
    const callsBeforeSerial = mock.state.chatMainCalls.length;
    const r3 = await sendChatAndWait(page, '苏晚晴 和 林小雨 过来一下');
    assert.equal(r3.afterCount - r3.beforeCount, 2, 'Expected exactly 2 assistant bubbles for dual alias mention');
    const serialFirst = await page.locator('[data-testid="chat-msg-assistant"]').nth(r3.beforeCount).innerText();
    const serialSecond = await page.locator('[data-testid="chat-msg-assistant"]').nth(r3.beforeCount + 1).innerText();
    assert.ok(serialFirst.includes('苏晚晴') && serialFirst.includes('专属串行暗号_M301'), `Expected char_b first, got: ${serialFirst}`);
    assert.ok(serialSecond.includes('林小雨') && serialSecond.includes('专属串行暗号_M301'), `Expected char_a second seeing char_b reply, got: ${serialSecond}`);

    const serialCallB = mock.state.chatMainCalls[callsBeforeSerial];
    const serialCallA = mock.state.chatMainCalls[callsBeforeSerial + 1];
    assert.equal(serialCallB?.speakerId, 'char_b', 'First outbound LLM call must be char_b (苏晚晴)');
    assert.equal(serialCallA?.speakerId, 'char_a', 'Second outbound LLM call must be char_a (林小雨)');
    assert.ok(
      serialCallA.allText.includes('晚晴先过来啦，带上了专属串行暗号_M301！'),
      'Second speaker (林小雨) outbound request MUST contain first speaker (苏晚晴) verbatim full reply',
    );
    assert.equal(mock.state.airJudgeCalls.length, 0, '0ms alias-order wake must not invoke air_judge');

    // ④-a M3-03 max_bot_chain=1 cap: A mentions B -> B replies mentioning A -> MUST STOP (2 calls, 2 bubbles)
    const callsBeforeChain = mock.state.chatMainCalls.length;
    const r4a = await sendChatAndWait(page, '@林小雨 帮我看看书架上的书签');
    assert.equal(r4a.afterCount - r4a.beforeCount, 2, 'max_bot_chain=1 must produce exactly 2 bubbles (A -> B then stop)');
    assert.equal(
      mock.state.chatMainCalls.length - callsBeforeChain,
      2,
      'max_bot_chain=1 must stop after 2 LLM calls (zero infinite loop)',
    );
    const chainFirst = await page.locator('[data-testid="chat-msg-assistant"]').nth(r4a.beforeCount).innerText();
    const chainSecond = await page.locator('[data-testid="chat-msg-assistant"]').nth(r4a.beforeCount + 1).innerText();
    assert.ok(chainFirst.includes('林小雨') && chainFirst.includes('铜书签'));
    assert.ok(chainSecond.includes('苏晚晴') && chainSecond.includes('铜书签'));

    // ④-b M3-03 [SILENT] swallowing: A mentions B -> B returns [SILENT] -> 0 blank bubbles & 0 [SILENT] in DB
    const callsBeforeSilent = mock.state.chatMainCalls.length;
    const r4b = await sendChatAndWait(page, '@林小雨 今天客厅真安静');
    assert.equal(
      mock.state.chatMainCalls.length - callsBeforeSilent,
      2,
      'Expected char_a call + char_b [SILENT] call (2 LLM calls total)',
    );
    assert.equal(
      r4b.afterCount - r4b.beforeCount,
      1,
      '[SILENT] reply from char_b MUST NOT create a bubble (only char_a bubble added)',
    );
    const allAssistantTexts = await page.locator('[data-testid="chat-msg-assistant"]').allInnerTexts();
    for (const txt of allAssistantTexts) {
      assert.ok(txt.trim().length > 0, 'Assistant bubbles must never be blank');
      assert.ok(!txt.includes('[SILENT]'), `Assistant bubble leaked [SILENT]: ${txt}`);
    }
    const timelineCheck = await page.evaluate(async () => {
      const r = await fetch('/api/chat/timeline?room_key=room:home_living&limit=50');
      return r.json();
    });
    const timelineItems = Array.isArray(timelineCheck) ? timelineCheck : timelineCheck.messages || [];
    assert.ok(
      timelineItems.every((m) => !String(m.content || '').includes('[SILENT]')),
      'Persisted timeline MUST NOT contain any [SILENT] message',
    );
    console.log('[PASS] M3-01 & M3-03 Dual-room 0ms wake, strict serial order, max_bot_chain=1, and [SILENT] verified');

    // =========================================================================
    // 3. M3-04 & M3-05: Worldbook UI + Hit Tester + Budget Drop + Export/Import
    // =========================================================================
    await page.goto(`${BASE_URL}/knowledge`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="knowledge-tab-worldbook"]', { timeout: 12000 });
    await waitInflightZero(page);

    await page.click('[data-testid="knowledge-tab-worldbook"]');
    await page.waitForSelector('[data-testid="wb-section"]');
    await waitInflightZero(page);

    // Create 6 entries via real UI form (constant, keyword+not_any, place-scoped, R1<->R2 recursion, low-prio filler)
    const wbSpecs = [
      {
        name: '小镇晨钟常驻',
        trigger_mode: 'constant',
        insertion_slot: 'static_prefix',
        priority: 10,
        content: '  小镇守则：清晨七点钟声响起，白鸽掠过红瓦屋檐。  ',
      },
      {
        name: '蓝山咖啡秘方',
        trigger_mode: 'keyword',
        insertion_slot: 'dynamic_tail',
        keywords: '蓝山, 手冲',
        secondary_keys: '忌口',
        secondary_logic: 'not_any',
        priority: 20,
        content: '街角咖啡馆的蓝山手冲必须用92度手冲壶闷蒸三十秒。',
      },
      {
        name: '咖啡馆限定风铃',
        trigger_mode: 'keyword',
        insertion_slot: 'dynamic_tail',
        keywords: '风铃',
        scope_place_id: 'cafe',
        priority: 30,
        content: '推开街角咖啡馆木门时，铜风铃会发出清脆的双响。',
      },
      {
        name: '递归星图R1',
        trigger_mode: 'keyword',
        insertion_slot: 'dynamic_tail',
        keywords: '星图秘纹',
        priority: 40,
        content: '星图秘纹的背面刻着灯塔密匙的精确坐标。',
      },
      {
        name: '递归灯塔R2',
        trigger_mode: 'keyword',
        insertion_slot: 'dynamic_tail',
        keywords: '灯塔密匙',
        priority: 50,
        content: '灯塔密匙会重新指向星图秘纹的起点，形成防环闭环。',
      },
      {
        name: '低优小镇旧闻',
        trigger_mode: 'keyword',
        insertion_slot: 'dynamic_tail',
        keywords: '蓝山',
        priority: 90,
        content: '这是一段很长很长的低优先级小镇历史旧闻，用来触发字符预算上限并验证被准确记录进预算裁剪明细。'.repeat(3),
      },
    ];
    for (const spec of wbSpecs) {
      await createWorldbookEntryViaUi(page, spec);
    }

    const wbEntryCount = await page.locator('[data-testid="wb-entry-list"] [data-testid^="wb-entry-"]:not(.empty-row)').count();
    assert.equal(wbEntryCount, 6, `Expected 6 worldbook entries in list, got ${wbEntryCount}`);

    // Hit Test A: constant + keyword + cafe place scope + mutual recursion R1 <-> R2 (terminates cleanly!)
    await page.fill('[data-testid="wb-test-messages-input"]', '今天在咖啡馆聊蓝山手冲，听见风铃响，发现星图秘纹');
    await page.selectOption('[data-testid="wb-test-place-select"]', 'cafe');
    await page.fill('[data-testid="wb-test-max-chars-input"]', '');
    await page.click('[data-testid="wb-test-btn"]');
    await page.waitForSelector('[data-testid="wb-test-matched-list"]');
    await waitInflightZero(page);
    const matchedA = await page.locator('[data-testid="wb-test-matched-list"]').innerText();
    for (const expectedName of ['小镇晨钟常驻', '蓝山咖啡秘方', '咖啡馆限定风铃', '递归星图R1', '递归灯塔R2']) {
      assert.ok(matchedA.includes(expectedName), `Expected Hit Test A to match ${expectedName}, got:\n${matchedA}`);
    }

    // Hit Test B: `not_any` ("忌口") blocks 蓝山咖啡秘方 AND leaving `cafe` -> `home` blocks 咖啡馆限定风铃
    await page.fill('[data-testid="wb-test-messages-input"]', '我最近忌口不喝蓝山，只听见风铃声');
    await page.selectOption('[data-testid="wb-test-place-select"]', 'home');
    await page.click('[data-testid="wb-test-btn"]');
    await waitInflightZero(page);
    const matchedB = await page.locator('[data-testid="wb-test-matched-list"]').innerText();
    assert.ok(matchedB.includes('小镇晨钟常驻'), 'Constant entry must still match in Test B');
    assert.ok(!matchedB.includes('蓝山咖啡秘方'), '`not_any` exclusion keyword 忌口 MUST block 蓝山咖啡秘方');
    assert.ok(!matchedB.includes('咖啡馆限定风铃'), 'Place-scoped entry (cafe) MUST NOT trigger in home');

    // Hit Test C: Tight character budget (`max_chars = 120`) triggers explicit `dropped_items`
    await page.fill('[data-testid="wb-test-messages-input"]', '今天聊聊蓝山手冲和星图秘纹');
    await page.selectOption('[data-testid="wb-test-place-select"]', '');
    await page.fill('[data-testid="wb-test-max-chars-input"]', '120');
    await page.click('[data-testid="wb-test-btn"]');
    await waitInflightZero(page);
    const droppedC = await page.locator('[data-testid="wb-test-dropped-list"]').innerText();
    assert.ok(
      droppedC.includes('低优小镇旧闻'),
      `Expected low-priority entry in dropped_items under 120-char budget, got:\n${droppedC}`,
    );

    // Verify dual-viewport zero overflow on Worldbook tab
    await assertZeroHorizontalOverflow(page, '/knowledge (worldbook) desktop (1440x900)');
    await page.setViewportSize({ width: 390, height: 844 });
    await assertZeroHorizontalOverflow(page, '/knowledge (worldbook) mobile (390x844)');
    await page.setViewportSize({ width: 1440, height: 900 });

    // M3-05: Export JSON via browser download -> Delete ALL via UI -> Re-import JSON -> Exact set equality
    const beforeExportRaw = await page.evaluate(async () => (await fetch('/api/worldbook')).json());
    const expectedNormalizedSet = normalizeWorldbookSet(beforeExportRaw.entries || []);
    assert.equal(expectedNormalizedSet.length, 6);
    // Verify raw leading/trailing spaces preserved byte-for-byte
    const constEntryBefore = expectedNormalizedSet.find((e) => e.name === '小镇晨钟常驻');
    assert.equal(
      constEntryBefore?.content,
      '  小镇守则：清晨七点钟声响起，白鸽掠过红瓦屋檐。  ',
      'Worldbook content must preserve leading/trailing whitespace without trim',
    );

    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.click('[data-testid="wb-export-btn"]'),
    ]);
    const downloadPath = await download.path();
    assert.ok(downloadPath, 'Expected real browser JSON download from wb-export-btn');
    const exportedJsonText = fs.readFileSync(downloadPath, 'utf-8');
    const exportedObj = JSON.parse(exportedJsonText);
    assert.equal((exportedObj.entries || []).length, 6, 'Exported JSON must contain all 6 entries');
    await waitInflightZero(page);

    // Clear all entries via real UI delete buttons
    while ((await page.locator('[data-testid^="wb-delete-"]').count()) > 0) {
      await page.locator('[data-testid^="wb-delete-"]').first().click();
      await waitInflightZero(page);
    }
    assert.equal(
      await page.locator('[data-testid="wb-entry-list"] [data-testid^="wb-entry-"]:not(.empty-row)').count(),
      0,
      'Expected 0 worldbook entries after clearing',
    );

    // Re-import exported JSON via UI import panel
    await page.click('[data-testid="wb-import-btn"]');
    await page.waitForSelector('[data-testid="wb-import-panel"]');
    await page.fill('[data-testid="wb-import-textarea"]', exportedJsonText);
    await page.check('[data-testid="wb-import-replace-checkbox"]');
    await page.click('[data-testid="wb-import-submit-btn"]');
    await page.waitForSelector('[data-testid="wb-import-panel"]', { state: 'detached', timeout: 10000 });
    await waitInflightZero(page);

    const afterImportCount = await page.locator('[data-testid="wb-entry-list"] [data-testid^="wb-entry-"]:not(.empty-row)').count();
    assert.equal(afterImportCount, 6, `Expected 6 entries restored after import, got ${afterImportCount}`);
    const afterImportRaw = await page.evaluate(async () => (await fetch('/api/worldbook')).json());
    const restoredNormalizedSet = normalizeWorldbookSet(afterImportRaw.entries || []);
    assert.deepEqual(
      restoredNormalizedSet,
      expectedNormalizedSet,
      'Worldbook export -> clear -> import round-trip MUST achieve exact element-by-element set equality',
    );
    console.log('[PASS] M3-04 & M3-05 Worldbook CRUD, hit tester, budget dropped_items, and JSON round-trip verified');

    // =========================================================================
    // 4. M3-07, M3-07b, M3-07c: Character-Isolated Memory + Core Cards + Recall +
    //    Curation Undo + Cross-Restart Physical Delete
    // =========================================================================
    await page.click('[data-testid="knowledge-tab-memory"]');
    await page.waitForSelector('[data-testid="core-cards-section"]');
    await page.click('[data-testid="memory-char-tab-char_a"]');
    await waitInflightZero(page);

    // Create Core Card for char_a ("芒果过敏") via UI
    await page.click('[data-testid="core-card-add-btn"]');
    await page.waitForSelector('[data-testid="core-card-label-input"]');
    await page.fill('[data-testid="core-card-label-input"]', '饮食过敏禁忌');
    await page.selectOption('[data-testid="core-card-kind-select"]', 'boundary');
    await page.fill('[data-testid="core-card-priority-input"]', '95');
    await page.fill('[data-testid="core-card-content-input"]', '阿辰严重芒果过敏，绝对不能点含芒果的饮品或甜点。');
    await page.click('[data-testid="core-card-save-btn"]');
    await page.waitForSelector('[data-testid="core-card-label-input"]', { state: 'detached', timeout: 10000 });
    await waitInflightZero(page);
    assert.ok(
      (await page.locator('[data-testid="core-cards-section"]').innerText()).includes('芒果过敏'),
      'Expected char_a core card to render in core-cards-section',
    );

    // Create 5 memories for char_a via UI: normal(讨厌猫), imprint, tone_only, avoid_unless_asked, delete-target
    await createMemoryViaUi(page, {
      tier: 'atom',
      imprint_level: 'normal',
      mention_policy: 'direct',
      polarity: 'negate',
      atom_type: 'preference',
      durability: 'durable',
      importance: 0.78,
      subject: '宠物偏好',
      content: '阿辰讨厌猫，以前总说家里绝对不养猫。',
      topics: '猫, 宠物',
    });
    await createMemoryViaUi(page, {
      tier: 'pinned',
      imprint_level: 'imprint',
      mention_policy: 'direct',
      polarity: 'affirm',
      atom_type: 'relational',
      durability: 'pinned',
      importance: 0.96,
      subject: '天台约定',
      content: '我们约定世界末日也要带一瓶橘子汽水去天台，把秘境星辰钥匙藏在老地方。',
      evidence_excerpt: '世界末日也要带一瓶橘子汽水去天台',
      topics: '橘子汽水, 秘境星辰钥匙, 天台',
    });
    await createMemoryViaUi(page, {
      tier: 'atom',
      imprint_level: 'normal',
      mention_policy: 'tone_only',
      polarity: 'negate',
      atom_type: 'episodic',
      durability: 'durable',
      importance: 0.75,
      subject: '低谷心绪',
      content: '阿辰去年考试失利时独自在雨夜走回宿舍，心里非常委屈。',
      topics: '雨夜, 考试, 情绪',
    });
    await createMemoryViaUi(page, {
      tier: 'atom',
      imprint_level: 'important',
      mention_policy: 'avoid_unless_asked',
      polarity: 'negate',
      atom_type: 'relational',
      durability: 'durable',
      importance: 0.85,
      subject: '珍贵旧物',
      content: '阿辰弄丢了奶奶留下的银手链，一直觉得特别难过。',
      topics: '银手链, 礼物, 难过',
    });
    await createMemoryViaUi(page, {
      tier: 'atom',
      imprint_level: 'normal',
      mention_policy: 'direct',
      polarity: 'affirm',
      atom_type: 'factual',
      durability: 'normal',
      importance: 0.7,
      subject: '阁楼暗号',
      content: '绝密待删记忆_跨重启验证暗号_DEL9981，藏在阁楼的蓝盒子里。',
      topics: 'DEL9981, 蓝盒子, 阁楼',
    });

    // Also add 1 yesterday episodic memory via API with explicit `event_time` for sharp `time_window` & `current_state_guard` checks
    const yesterdayEventIso = getYesterdayNoonUtcIso();
    await page.evaluate(
      async (evIso) => {
        const r = await fetch('/api/memories', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            character_id: 'char_a',
            tier: 'episodic',
            atom_type: 'episodic',
            durability: 'short',
            imprint_level: 'normal',
            subject: '昨日下午茶',
            content: '昨天下午一起在客厅聊了樱花拿铁配方，准备改天试试。',
            topics: ['樱花拿铁', '客厅'],
            importance: 0.65,
            mention_policy: 'direct',
            event_time: evIso,
          }),
        });
        if (!r.ok) throw new Error(`Create yesterday episodic failed: ${r.status}`);
      },
      yesterdayEventIso,
    );
    await page.click('[data-testid="memory-refresh-btn"]');
    await waitInflightZero(page);

    // Record IDs and initial reinforcement_count (= 0) for char_a memories
    const charAMemsBefore = await page.evaluate(async () => {
      const r = await fetch('/api/memories?character_id=char_a&limit=100');
      const d = await r.json();
      return d.memories || [];
    });
    const catMem = charAMemsBefore.find((m) => String(m.content).includes('讨厌猫'));
    const imprintMem = charAMemsBefore.find((m) => String(m.content).includes('秘境星辰钥匙'));
    const deleteMem = charAMemsBefore.find((m) => String(m.content).includes('DEL9981'));
    assert.ok(catMem && imprintMem && deleteMem, 'All seeded char_a memories must exist');
    assert.equal(imprintMem.reinforcement_count, 0, 'Initial reinforcement_count must be 0');

    // ---- M3-07b: Switch to Character B tab -> STRICT ZERO leakage of Character A ----
    await page.click('[data-testid="memory-char-tab-char_b"]');
    await waitInflightZero(page);

    const charBCardText = await page.locator('[data-testid="core-cards-section"]').innerText();
    const charBListText = await page.locator('[data-testid="memory-list-section"]').innerText();
    for (const secret of ['芒果过敏', '秘境星辰钥匙', '橘子汽水', '讨厌猫', '银手链', 'DEL9981']) {
      assert.equal(charBCardText.includes(secret), false, `Char B core-cards leaked Char A secret: ${secret}`);
      assert.equal(charBListText.includes(secret), false, `Char B memory-list leaked Char A secret: ${secret}`);
    }

    const charBRecall = await runRecallTestViaUi(page, '秘境星辰钥匙 橘子汽水 芒果过敏 蓝盒子 讨厌猫');
    for (const secret of ['芒果过敏', '秘境星辰钥匙', '橘子汽水', '讨厌猫', '银手链', 'DEL9981']) {
      assert.equal(charBRecall.hitsText.includes(secret), false, `Char B recall hits leaked Char A: ${secret}`);
      assert.equal(charBRecall.relevantText.includes(secret), false, `Char B relevant preview leaked Char A: ${secret}`);
      assert.equal(charBRecall.briefingText.includes(secret), false, `Char B briefing preview leaked Char A: ${secret}`);
    }
    console.log('[PASS] M3-07b Character B hard isolation (0 occurrences across cards, list, and recall tester) verified');

    // ---- M3-07: Switch back to Character A -> 4 route layers + blocked + tone_only + 3x zero reinforcement ----
    await page.click('[data-testid="memory-char-tab-char_a"]');
    await waitInflightZero(page);

    // 1) 低信息: 摸摸头 -> skip_low_info
    const rtLowInfo = await runRecallTestViaUi(page, '摸摸头');
    assert.ok(rtLowInfo.routeLayer.includes('skip_low_info'), `Expected skip_low_info, got: ${rtLowInfo.routeLayer}`);
    assert.ok(rtLowInfo.hitsText.includes('命中记忆（0 条）'), `Expected 0 hits for skip_low_info, got: ${rtLowInfo.hitsText}`);

    // 2) 当下状态: 吃晚饭了吗 -> current_state_guard
    const rtCurrState = await runRecallTestViaUi(page, '吃晚饭了吗');
    assert.ok(
      rtCurrState.routeLayer.includes('current_state_guard'),
      `Expected current_state_guard, got: ${rtCurrState.routeLayer}`,
    );
    assert.ok(
      rtCurrState.blockedText.includes('current_state_guard'),
      `Expected current_state_guard in blocked_candidates, got: ${rtCurrState.blockedText}`,
    );

    // 3) 时间窗: 昨天聊了啥 -> time_window
    const rtTimeWin = await runRecallTestViaUi(page, '昨天聊了啥');
    assert.ok(rtTimeWin.routeLayer.includes('time_window'), `Expected time_window, got: ${rtTimeWin.routeLayer}`);
    assert.ok(
      rtTimeWin.hitsText.includes('樱花拿铁配方') || rtTimeWin.hitsText.includes('CHARA_DIARY'),
      `Expected yesterday slice recalled for 昨天聊了啥, got: ${rtTimeWin.hitsText}`,
    );
    assert.ok(
      !rtTimeWin.hitsText.includes('DEL9981'),
      'Today-only memory DEL9981 must NOT leak into yesterday time_window recall',
    );

    // 4) 普通问句 x 3 calls: verify blocked_candidates(avoid_unless_asked), tone_only zero verbatim leak,
    //    zero machine score fields in prompt previews, AND 3x recall-test reinforcement_count increment === 0!
    let rtStd = null;
    for (let i = 0; i < 3; i++) {
      rtStd = await runRecallTestViaUi(page, '雨夜想喝橘子汽水，顺便找找秘境星辰钥匙，顺带挑份小礼物');
    }
    assert.ok(rtStd.routeLayer.includes('standard_recall'), `Expected standard_recall, got: ${rtStd.routeLayer}`);
    assert.ok(rtStd.hitsText.includes('秘境星辰钥匙'), `Expected imprint memory recalled, got: ${rtStd.hitsText}`);
    assert.ok(
      rtStd.blockedText.includes('avoid_unless_asked') && rtStd.blockedText.includes('银手链'),
      `Expected avoid_unless_asked blocking 银手链 in blocked_candidates, got: ${rtStd.blockedText}`,
    );
    assert.ok(
      !rtStd.relevantText.includes('考试失利'),
      `tone_only verbatim text MUST NOT appear in <relevant_memories>: ${rtStd.relevantText}`,
    );
    assert.ok(
      !rtStd.briefingText.includes('考试失利'),
      `tone_only verbatim text MUST NOT appear in <memory_briefing>: ${rtStd.briefingText}`,
    );
    assert.ok(
      rtStd.briefingText.includes('相处氛围提示'),
      `tone_only should inject abstract atmosphere hint in <memory_briefing>, got: ${rtStd.briefingText}`,
    );
    assert.ok(
      !rtStd.relevantText.includes('银手链'),
      `avoid_unless_asked text MUST NOT appear in <relevant_memories>: ${rtStd.relevantText}`,
    );
    for (const forbiddenField of ['fts_score', 'vector_score', 'rerank_score', 'reinforcement_count']) {
      assert.ok(
        !rtStd.relevantText.includes(forbiddenField) && !rtStd.briefingText.includes(forbiddenField),
        `Machine metadata field ${forbiddenField} leaked into prompt preview`,
      );
    }

    const charAMemsAfter3RecallTests = await page.evaluate(async () => {
      const r = await fetch('/api/memories?character_id=char_a&limit=100');
      const d = await r.json();
      return d.memories || [];
    });
    const beforeReinfById = new Map(charAMemsBefore.map((m) => [m.id, Number(m.reinforcement_count || 0)]));
    for (const m of charAMemsAfter3RecallTests) {
      const prevCount = beforeReinfById.has(m.id) ? beforeReinfById.get(m.id) : 0;
      assert.equal(
        Number(m.reinforcement_count || 0),
        prevCount,
        `3x recall-test MUST NOT increment reinforcement_count (memory #${m.id}: ${prevCount} -> ${m.reinforcement_count})`,
      );
    }
    const imprintAfter3 = charAMemsAfter3RecallTests.find((m) => m.id === imprintMem.id);
    assert.equal(
      Number(imprintAfter3?.reinforcement_count || 0),
      0,
      'Recalled imprint memory reinforcement_count must remain strictly 0 after 3x recall-test',
    );

    // ---- Capture crisp Desktop (1440x900) & Mobile (390x844) full-window screenshots of /knowledge ----
    await assertZeroHorizontalOverflow(page, '/knowledge (memory) desktop (1440x900)');
    await page.evaluate(() => window.scrollTo(0, 0));
    const desktopShotPath = path.join(SHOTS_OUT, 'm3_knowledge_desktop_1440x900.png');
    await page.screenshot({ path: desktopShotPath, fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await assertZeroHorizontalOverflow(page, '/knowledge (memory) mobile (390x844)');
    await page.evaluate(() => window.scrollTo(0, 0));
    const mobileShotPath = path.join(SHOTS_OUT, 'm3_knowledge_mobile_390x844.png');
    await page.screenshot({ path: mobileShotPath, fullPage: false });
    await page.setViewportSize({ width: 1440, height: 900 });
    console.log(`[SHOT] Saved ${desktopShotPath} & ${mobileShotPath}`);

    // Bonus M3-07: Embedding 503 graceful degradation to FTS5 (`recall-degraded-badge`)
    mock.state.embedFail503 = true;
    const rtDegraded = await runRecallTestViaUi(page, '秘境星辰钥匙');
    mock.state.embedFail503 = false;
    assert.equal(rtDegraded.degradedVisible, true, 'Expected recall-degraded-badge when embedding returns 503');
    assert.ok(
      rtDegraded.hitsText.includes('秘境星辰钥匙'),
      'FTS5 fallback must still recall 秘境星辰钥匙 during embedding outage',
    );
    console.log('[PASS] M3-07 All 4 route layers, blocked_candidates, tone_only, 0 reinforcement on 3x test, & 503 FTS5 fallback verified');

    // ---- M3-07c: Core card in real chat + One-sentence curation badge + [撤销] restore ----
    await page.evaluate(async () => {
      const r = await fetch('/api/map/move-user', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ room_id: 'home_my_bedroom' }),
      });
      if (!r.ok) throw new Error(`move-user failed: ${r.status}`);
    });
    await page.goto(`${BASE_URL}/phone/char_a`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="chat-input"]', { timeout: 12000 });
    await waitInflightZero(page);

    // Normal chat turn -> verifies Core Card ("芒果过敏") in static_prefix & REAL injection increments reinforcement_count
    await sendChatAndWait(page, '帮我点杯水果茶吧，顺便聊聊橘子汽水和秘境星辰钥匙');
    const latestTrace = await page.evaluate(async () => (await fetch('/api/traces/latest-chat')).json());
    const traceWireText = JSON.stringify(latestTrace?.trace?.wire_request || {});
    assert.ok(traceWireText.includes('芒果过敏'), 'Core Card "芒果过敏" MUST be present in real outbound WireSnapshot');
    // Wait for async post-turn reinforcement to persist
    await page.waitForFunction(
      async (memId) => {
        const r = await fetch(`/api/memories/${memId}?character_id=char_a`);
        if (!r.ok) return false;
        const d = await r.json();
        return Number(d.reinforcement_count || 0) >= 1;
      },
      imprintMem.id,
      { timeout: 10000 },
    );

    // One-sentence correction turn -> triggers async curation -> WS pushes memory.curated -> badge + [撤销]
    await sendChatAndWait(page, '不对，我最近领养了橘猫超喜欢猫，以后别说我讨厌猫了');
    await page.waitForSelector('[data-testid="memory-curated-badge"]', { timeout: 15000 });
    await page.waitForSelector('[data-testid="memory-curate-undo-btn"]', { timeout: 15000 });

    const catAfterCurate = await page.evaluate(async (id) => {
      const r = await fetch(`/api/memories/${id}?character_id=char_a`);
      return r.json();
    }, catMem.id);
    assert.equal(catAfterCurate.status, 'superseded', `Expected old 讨厌猫 memory superseded, got ${catAfterCurate.status}`);
    assert.ok(catAfterCurate.superseded_by !== null, 'Expected superseded_by pointer populated');

    // Verify normal recall excludes superseded memory
    const rtAfterCurate = await page.evaluate(async () => {
      const r = await fetch('/api/memories/recall-test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ character_id: 'char_a', query: '猫 橘猫' }),
      });
      return r.json();
    });
    assert.ok(
      !(rtAfterCurate.recalled || []).some((m) => String(m.content || '').includes('讨厌猫')),
      'Superseded 讨厌猫 memory must not appear in active recalled list',
    );

    // Click [撤销] button in real browser UI -> verify clean rollback to active!
    await page.click('[data-testid="memory-curate-undo-btn"]');
    await page.waitForFunction(
      () => (document.querySelector('[data-testid="memory-curated-badge"]')?.textContent || '').includes('已撤销'),
      null,
      { timeout: 10000 },
    );
    await waitInflightZero(page);
    assert.equal(
      await page.locator('[data-testid="memory-curate-undo-btn"]').count(),
      0,
      'Undo button must disappear after successful undo',
    );
    const catAfterUndo = await page.evaluate(async (id) => {
      const r = await fetch(`/api/memories/${id}?character_id=char_a`);
      return r.json();
    }, catMem.id);
    assert.equal(catAfterUndo.status, 'active', `Undo MUST restore old memory status to active, got ${catAfterUndo.status}`);
    assert.equal(catAfterUndo.superseded_by, null, 'Undo MUST clear superseded_by back to null');
    console.log('[PASS] M3-07c Core card wire injection, real-turn reinforcement, one-sentence curation badge, & [撤销] verified');

    // ---- M3-07 Physical Hard Delete + REAL Uvicorn Process Stop & Restart Verification ----
    await page.goto(`${BASE_URL}/knowledge`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="memory-char-tab-char_a"]', { timeout: 12000 });
    await page.click('[data-testid="memory-char-tab-char_a"]');
    await waitInflightZero(page);

    const delItemSelector = `[data-testid="memory-item-${deleteMem.id}"]`;
    const delBtnSelector = `[data-testid="memory-delete-${deleteMem.id}"]`;
    await page.waitForSelector(delItemSelector, { timeout: 10000 });
    await page.click(delBtnSelector);
    await page.waitForSelector(delItemSelector, { state: 'detached', timeout: 10000 });
    await waitInflightZero(page);

    // ACTUALLY STOP AND RESTART UVICORN PROCESS
    console.log(`[M3 E2E] Stopping Uvicorn PID=${backend.pid} for real cross-restart deletion verification...`);
    await stopBackend(backend);
    assert.equal(await isPortListening(PORT), false, `Port ${PORT} must be closed after stopping Uvicorn`);

    backend = startBackend(tmpDataDir);
    await waitForHealth();
    assert.notEqual(backend.pid, initialBackendPid, 'Restarted Uvicorn must have a fresh PID');
    console.log(`[M3 E2E] Restarted Uvicorn PID=${backend.pid} successfully`);

    // Reload /knowledge in real Chrome & verify deleted memory NEVER resurrects in UI, API, or Recall Tester!
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('[data-testid="memory-char-tab-char_a"]', { timeout: 15000 });
    await page.click('[data-testid="memory-char-tab-char_a"]');
    await waitInflightZero(page);

    assert.equal(
      await page.locator(delItemSelector).count(),
      0,
      'Hard-deleted memory MUST NOT reappear in DOM after Uvicorn restart',
    );
    const listAfterRestart = await page.locator('[data-testid="memory-list-section"]').innerText();
    assert.ok(!listAfterRestart.includes('DEL9981'), 'Deleted memory content DEL9981 resurrected in list after restart');

    const rtAfterRestart = await runRecallTestViaUi(page, 'DEL9981 蓝盒子 阁楼');
    assert.ok(
      !rtAfterRestart.hitsText.includes('DEL9981') && !rtAfterRestart.relevantText.includes('DEL9981'),
      'Deleted memory DEL9981 resurrected in FTS5/Vector recall after restart',
    );
    const api404Status = await page.evaluate(async (id) => {
      const r = await fetch(`/api/memories/${id}?character_id=char_a`);
      return r.status;
    }, deleteMem.id);
    assert.equal(api404Status, 404, `Expected 404 for hard-deleted memory #${deleteMem.id} after restart, got ${api404Status}`);
    console.log('[PASS] M3-07 Cross-restart physical deletion (new Uvicorn PID + UI reload + recall + 404) verified');

    // Final error guard
    assert.equal(pageErrors.length, 0, `Unexpected browser pageerrors: ${pageErrors.join(' | ')}`);
    console.log('=== ALL M3 FULL TRUE-BROWSER E2E CHECKS (M3-01 ~ M3-08) PASSED [External LLM/Embedding = STUB] ===');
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
      `[M3 E2E Cleanup] tmpDataDir removed=${!fs.existsSync(tmpDataDir)}, port ${PORT} listening=${portBackendStillUp}, port ${MOCK_PORT} listening=${portMockStillUp}`,
    );
  }
}

main().catch((err) => {
  console.error('[M3-FULL E2E FAILED]', err);
  process.exit(1);
});
