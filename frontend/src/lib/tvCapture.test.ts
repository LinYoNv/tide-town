import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DwellFrameGate,
  captureVideoFrameAsJpeg,
  computeGrayscaleMad,
  computePlaybackCaptureIntervalSec,
  formatTvTimestamp,
  getSubtitleExcerptAt,
  parseClientSubtitles,
  shouldEmitInitialOpeningFrame,
  supportsDisplayMediaCapture,
} from './tvCapture.ts';

function makeFlatLuma(value: number, size = 32 * 32): Uint8Array {
  const arr = new Uint8Array(size);
  arr.fill(value);
  return arr;
}

test('supportsDisplayMediaCapture returns false in Node runtime without browser mediaDevices', () => {
  assert.equal(supportsDisplayMediaCapture(), false);
});

test('formatTvTimestamp formats MM:SS, H:MM:SS, and clamps invalid inputs', () => {
  assert.equal(formatTvTimestamp(0), '00:00');
  assert.equal(formatTvTimestamp(5), '00:05');
  assert.equal(formatTvTimestamp(65.9), '01:05');
  assert.equal(formatTvTimestamp(599), '09:59');
  assert.equal(formatTvTimestamp(3599), '59:59');
  assert.equal(formatTvTimestamp(3600), '1:00:00');
  assert.equal(formatTvTimestamp(3661), '1:01:01');
  assert.equal(formatTvTimestamp(36005), '10:00:05');
  assert.equal(formatTvTimestamp(-15), '00:00');
  assert.equal(formatTvTimestamp(Number.NaN), '00:00');
  assert.equal(formatTvTimestamp(Number.POSITIVE_INFINITY), '00:00');
});

test('parseClientSubtitles parses SRT with UTF-8 BOM, CRLF, multiline cues, and HTML tags', () => {
  const srt = [
    '\uFEFF1',
    '00:00:01,250 --> 00:00:04,500',
    '<i>海风吹过来</i>',
    '{\\an8}第一行 &amp; 第二行',
    '',
    '2',
    '00:01:05,050 --> 00:01:08,900',
    '<font color="#ffffff">灯塔亮起来了</font>',
    '',
    '3',
    'invalid timing line',
    'should be skipped',
  ].join('\r\n');

  const cues = parseClientSubtitles(srt);
  assert.equal(cues.length, 2);
  assert.equal(cues[0].startSec, 1.25);
  assert.equal(cues[0].endSec, 4.5);
  assert.equal(cues[0].text, '海风吹过来 第一行 & 第二行');
  assert.equal(cues[1].startSec, 65.05);
  assert.equal(cues[1].endSec, 68.9);
  assert.equal(cues[1].text, '灯塔亮起来了');
});

test('parseClientSubtitles parses WebVTT with headers, NOTE/STYLE blocks, short timestamps, and settings', () => {
  const vtt = [
    '\uFEFFWEBVTT - Demo Captions',
    'Kind: captions',
    'Language: zh-CN',
    '',
    'NOTE This comment block must be ignored',
    '00:00.000 --> 00:02.000',
    '不应该被解析',
    '',
    'STYLE',
    '::cue { color: white; }',
    '',
    'cue-later',
    '01:10.5 --> 01:14.000 align:start position:10%',
    '<c.yellow>后面的台词</c>',
    '',
    'cue-earlier',
    '00:08.250 --> 00:11.750 line:90%',
    '前面的台词&nbsp;&quot;引号&quot;',
  ].join('\n');

  const cues = parseClientSubtitles(vtt);
  assert.equal(cues.length, 2);
  // Sorted ascending by startSec
  assert.equal(cues[0].startSec, 8.25);
  assert.equal(cues[0].endSec, 11.75);
  assert.equal(cues[0].text, '前面的台词 "引号"');
  assert.equal(cues[1].startSec, 70.5);
  assert.equal(cues[1].endSec, 74);
  assert.equal(cues[1].text, '后面的台词');

  assert.deepEqual(parseClientSubtitles(''), []);
  assert.deepEqual(parseClientSubtitles('   \n\n  '), []);
});

test('getSubtitleExcerptAt strictly blocks future spoilers and keeps only recent window cues', () => {
  const cues = [
    { startSec: 2, endSec: 5, text: '很久以前的对白' },
    { startSec: 15, endSec: 19, text: '刚刚发生的事' },
    { startSec: 20, endSec: 24, text: '此刻正在说的话' },
    { startSec: 20.5, endSec: 23, text: '此刻正在说的话' }, // duplicate consecutive line
    { startSec: 24.01, endSec: 28, text: '绝不能泄露的未来剧透' },
    { startSec: 40, endSec: 45, text: '大结局反转剧透' },
  ];

  // At t=24s with window=12s -> window is [12, 24]
  const excerpt = getSubtitleExcerptAt(cues, 24, 12);
  assert.equal(excerpt, '刚刚发生的事 此刻正在说的话');
  assert.equal(excerpt.includes('很久以前的对白'), false);
  assert.equal(excerpt.includes('绝不能泄露的未来剧透'), false);
  assert.equal(excerpt.includes('大结局反转剧透'), false);

  // Exact boundary check: cue starting at 24.01 is strictly excluded at 24.00, included at 24.01
  assert.equal(getSubtitleExcerptAt(cues, 24.0, 12).includes('绝不能泄露的未来剧透'), false);
  assert.equal(getSubtitleExcerptAt(cues, 24.01, 12).includes('绝不能泄露的未来剧透'), true);

  // Defensive invalid inputs
  assert.equal(getSubtitleExcerptAt(cues, -1, 12), '');
  assert.equal(getSubtitleExcerptAt(cues, Number.NaN, 12), '');
  assert.equal(getSubtitleExcerptAt([], 20, 12), '');
});

test('computeGrayscaleMad computes exact mean absolute difference and handles edge cases', () => {
  const a = makeFlatLuma(100);
  const b = makeFlatLuma(100);
  const c = makeFlatLuma(112);

  assert.equal(computeGrayscaleMad(a, b), 0);
  assert.equal(computeGrayscaleMad(a, c), 12);
  assert.equal(computeGrayscaleMad(c, a), 12);

  // Mixed pixels: half diff 0, half diff 20 -> MAD 10
  const mixed = new Uint8Array(1024);
  for (let i = 0; i < 1024; i += 1) {
    mixed[i] = i < 512 ? 100 : 120;
  }
  assert.equal(computeGrayscaleMad(a, mixed), 10);

  // Max contrast & edge lengths
  assert.equal(computeGrayscaleMad(makeFlatLuma(0), makeFlatLuma(255)), 255);
  assert.equal(computeGrayscaleMad(new Uint8Array(0), new Uint8Array(0)), 0);
  assert.equal(computeGrayscaleMad(makeFlatLuma(50, 16), makeFlatLuma(50, 32)), 255);
});

test('DwellFrameGate blocks rapid swiping, emits once after dwell threshold, and skips static frames', () => {
  const gate = new DwellFrameGate({
    sceneChangeThreshold: 5.5,
    dwellMs: 3500,
    minIntervalMs: 6000,
  });

  // 1. Rapid swiping every 1000ms (A -> B -> C -> D) must NEVER emit
  const swipe1 = gate.evaluate(makeFlatLuma(20), 0);
  assert.equal(swipe1.shouldEmit, false);
  assert.equal(swipe1.reason, 'wait_dwell');

  const swipe2 = gate.evaluate(makeFlatLuma(80), 1000);
  assert.equal(swipe2.shouldEmit, false);
  assert.equal(swipe2.reason, 'scene_changed');

  const swipe3 = gate.evaluate(makeFlatLuma(150), 2000);
  assert.equal(swipe3.shouldEmit, false);
  assert.equal(swipe3.reason, 'scene_changed');

  const swipe4 = gate.evaluate(makeFlatLuma(220), 3000);
  assert.equal(swipe4.shouldEmit, false);
  assert.equal(swipe4.reason, 'scene_changed');

  // 2. User stops on scene D (luma ~220): stays below dwell threshold at +2000ms
  const settle1 = gate.evaluate(makeFlatLuma(221), 5000);
  assert.equal(settle1.shouldEmit, false);
  assert.equal(settle1.reason, 'wait_dwell');

  // 3. Reaches dwellMs (6500 - 3000 = 3500ms) -> EMITS!
  const emit1 = gate.evaluate(makeFlatLuma(222), 6500);
  assert.equal(emit1.shouldEmit, true);
  assert.equal(emit1.reason, 'emit');

  // 4. Static screen after emit -> MUST skip even far past minIntervalMs
  const still1 = gate.evaluate(makeFlatLuma(222), 10000);
  assert.equal(still1.shouldEmit, false);
  assert.equal(still1.reason, 'still');

  const still2 = gate.evaluate(makeFlatLuma(223), 25000);
  assert.equal(still2.shouldEmit, false);
  assert.equal(still2.reason, 'still');

  // 5. Genuine new scene E (luma 40) appears at t=26000 -> waits dwell -> emits at t=29500
  const sceneE = gate.evaluate(makeFlatLuma(40), 26000);
  assert.equal(sceneE.shouldEmit, false);
  assert.equal(sceneE.reason, 'scene_changed');

  const waitE = gate.evaluate(makeFlatLuma(41), 28500);
  assert.equal(waitE.shouldEmit, false);
  assert.equal(waitE.reason, 'wait_dwell');

  const emitE = gate.evaluate(makeFlatLuma(42), 29500);
  assert.equal(emitE.shouldEmit, true);
  assert.equal(emitE.reason, 'emit');
});

test('DwellFrameGate enforces minIntervalMs cooldown and markEmitted suppression', () => {
  const gate = new DwellFrameGate({
    sceneChangeThreshold: 5.5,
    dwellMs: 2000,
    minIntervalMs: 8000,
  });

  // Emit scene A at t=2000
  assert.equal(gate.evaluate(makeFlatLuma(30), 0).shouldEmit, false);
  assert.equal(gate.evaluate(makeFlatLuma(30), 2000).shouldEmit, true);

  // Switch to scene B at t=3000; stable at t=5000 (dwell=2000 satisfied) but cooldown (5000-2000=3000 < 8000) blocks
  assert.equal(gate.evaluate(makeFlatLuma(160), 3000).reason, 'scene_changed');
  const blockedByCooldown = gate.evaluate(makeFlatLuma(161), 5000);
  assert.equal(blockedByCooldown.shouldEmit, false);
  assert.equal(blockedByCooldown.reason, 'cooldown');

  // Once t=10000 (10000 - 2000 = 8000 >= minIntervalMs), scene B emits
  const emitAfterCooldown = gate.evaluate(makeFlatLuma(161), 10000);
  assert.equal(emitAfterCooldown.shouldEmit, true);
  assert.equal(emitAfterCooldown.reason, 'emit');

  // Manual markEmitted on scene C prevents immediate redundant auto-emit on static C
  gate.markEmitted(makeFlatLuma(240), 12000);
  const afterManual = gate.evaluate(makeFlatLuma(241), 22000);
  assert.equal(afterManual.shouldEmit, false);
  assert.equal(afterManual.reason, 'still');

  // Reset returns gate to fresh state
  gate.reset();
  const afterReset = gate.evaluate(makeFlatLuma(241), 23000);
  assert.equal(afterReset.shouldEmit, false);
  assert.equal(afterReset.reason, 'wait_dwell');
});

test('DwellFrameGate snapshots input buffers defensively and captureVideoFrameAsJpeg degrades cleanly without DOM', () => {
  const gate = new DwellFrameGate({
    sceneChangeThreshold: 5.5,
    dwellMs: 2000,
    minIntervalMs: 4000,
  });

  // Reuse and mutate the exact same Uint8Array instance across calls
  const reusable = makeFlatLuma(50);
  assert.equal(gate.evaluate(reusable, 0).shouldEmit, false);
  reusable.fill(200); // mutate buffer in place
  // Because gate snapshotted the previous frame (50), mutated buffer (200) must register as scene_changed
  const second = gate.evaluate(reusable, 2500);
  assert.equal(second.shouldEmit, false);
  assert.equal(second.reason, 'scene_changed');

  // Node runtime has no DOM document -> captureVideoFrameAsJpeg returns explicit not_ready instead of throwing
  const result = captureVideoFrameAsJpeg(null as unknown as HTMLVideoElement);
  assert.deepEqual(result, { error: 'not_ready' });
});

test('computePlaybackCaptureIntervalSec enforces per-mode clamps and token-saving cadence', () => {
  // screen_share: clamp(configured, 4, 60)
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', 1), 4);
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', 4), 4);
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', 8), 8);
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', 60), 60);
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', 120), 60);
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', -10), 4);
  assert.equal(computePlaybackCaptureIntervalSec('screen_share', Number.NaN), 8);

  // local_blob: clamp(configured, 5, 60)
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', 3), 5);
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', 5), 5);
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', 8), 8);
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', 45), 45);
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', 90), 60);
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', 0), 5);
  assert.equal(computePlaybackCaptureIntervalSec('local_blob', Number.POSITIVE_INFINITY), 8);

  // proxy_video & direct_video: max(18, min(60, round(configured * 2)))
  for (const mode of ['proxy_video', 'direct_video'] as const) {
    assert.equal(computePlaybackCaptureIntervalSec(mode, 8), 18);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 3), 18);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 9), 18);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 10), 20);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 12), 24);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 15.4), 31);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 30), 60);
    assert.equal(computePlaybackCaptureIntervalSec(mode, 45), 60);
    assert.equal(computePlaybackCaptureIntervalSec(mode, -5), 18);
    assert.equal(computePlaybackCaptureIntervalSec(mode, Number.NaN), 18);
  }

  // Fallback for other/unknown playback modes remains safely bounded
  assert.equal(computePlaybackCaptureIntervalSec('unknown_mode', 2), 5);
  assert.equal(computePlaybackCaptureIntervalSec('unknown_mode', 12), 12);
  assert.equal(computePlaybackCaptureIntervalSec('unknown_mode', 99), 60);
});

test('shouldEmitInitialOpeningFrame gates opening frame by delay, prior upload state, and valid inputs', () => {
  // Below default 3000ms threshold -> false
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: 0, hasUploadedAnyFrame: false }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: 2999, hasUploadedAnyFrame: false }),
    false,
  );

  // At and above default 3000ms with no prior upload -> true
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: 3000, hasUploadedAnyFrame: false }),
    true,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: 8500, hasUploadedAnyFrame: false }),
    true,
  );

  // Already uploaded at least one live frame -> always false
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: 3000, hasUploadedAnyFrame: true }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: 60000, hasUploadedAnyFrame: true }),
    false,
  );

  // Custom minOpeningDelayMs boundary checks
  assert.equal(
    shouldEmitInitialOpeningFrame({
      elapsedPlayMs: 4999,
      hasUploadedAnyFrame: false,
      minOpeningDelayMs: 5000,
    }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({
      elapsedPlayMs: 5000,
      hasUploadedAnyFrame: false,
      minOpeningDelayMs: 5000,
    }),
    true,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({
      elapsedPlayMs: 0,
      hasUploadedAnyFrame: false,
      minOpeningDelayMs: 0,
    }),
    true,
  );

  // Defensive handling of negative / non-finite elapsedPlayMs and invalid minOpeningDelayMs
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: -100, hasUploadedAnyFrame: false }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({ elapsedPlayMs: Number.NaN, hasUploadedAnyFrame: false }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({
      elapsedPlayMs: Number.POSITIVE_INFINITY,
      hasUploadedAnyFrame: false,
    }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({
      elapsedPlayMs: 2500,
      hasUploadedAnyFrame: false,
      minOpeningDelayMs: -500,
    }),
    false,
  );
  assert.equal(
    shouldEmitInitialOpeningFrame({
      elapsedPlayMs: 3000,
      hasUploadedAnyFrame: false,
      minOpeningDelayMs: Number.NaN,
    }),
    true,
  );
});

