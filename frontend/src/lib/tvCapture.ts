/**
 * Pure frontend utilities for the Tide Town TV extension:
 * - Client-side SRT / WebVTT subtitle parsing & anti-spoiler excerpting
 * - 32x32 grayscale MAD & dwell-debounce / static-skip frame gate
 * - Safe <video> frame JPEG capture with explicit CORS taint detection
 * - 2x2 timestamped contact-sheet JPEG composer (<= 60 KB)
 * - Runtime display-media capability probing & timestamp formatting
 *
 * Pure helpers have zero DOM side effects so Node 26 `--experimental-strip-types`
 * can import and unit-test this module directly.
 */

export interface ClientSubtitleCue {
  startSec: number;
  endSec: number;
  text: string;
}

export interface DwellFrameGateOptions {
  /** MAD threshold (0..255) above which a frame is treated as a scene change. Default: 5.5 */
  sceneChangeThreshold?: number;
  /** Minimum continuous stability duration (ms) before emitting. Default: 3500 */
  dwellMs?: number;
  /** Minimum elapsed time (ms) between two emissions. Default: 6000 */
  minIntervalMs?: number;
}

export type DwellFrameDecisionReason =
  | 'emit'
  | 'scene_changed'
  | 'wait_dwell'
  | 'cooldown'
  | 'still';

export interface DwellFrameDecision {
  shouldEmit: boolean;
  reason: DwellFrameDecisionReason;
  mad: number;
  stableDurationMs: number;
}

export interface CaptureVideoFrameOptions {
  maxWidth?: number;
  quality?: number;
}

export type CaptureVideoFrameResult =
  | { dataUri: string; luma32: Uint8Array }
  | { error: 'cors_tainted' | 'not_ready' };

export type SampleVideoLumaResult = Uint8Array | { error: 'cors_tainted' | 'not_ready' };

export interface ContactSheetFrame {
  dataUri: string;
  atSec: number;
}

export const DEFAULT_SCENE_CHANGE_THRESHOLD = 5.5;
export const DEFAULT_DWELL_MS = 3500;
export const DEFAULT_MIN_EMIT_INTERVAL_MS = 6000;
export const DEFAULT_PLAYBACK_CAPTURE_INTERVAL_SEC = 8;
export const DEFAULT_OPENING_FRAME_DELAY_MS = 3000;
export const CONTACT_SHEET_MAX_DATA_URI_BYTES = 60 * 1024;
export const SINGLE_FRAME_MAX_DATA_URI_BYTES = 240 * 1024;

const LUMA_GRID_SIZE = 32;
const SUBTITLE_EXCERPT_MAX_CHARS = 280;

/**
 * Runtime-safe capability probe for browser screen/tab sharing.
 * Returns false in Node.js, Android Capacitor WebView, or non-secure contexts.
 */
export function supportsDisplayMediaCapture(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.mediaDevices?.getDisplayMedia === 'function'
  );
}

/**
 * Format seconds into `MM:SS` or `H:MM:SS` (for durations >= 1 hour).
 * Clamps non-finite or negative values safely to `00:00`.
 */
export function formatTvTimestamp(sec: number): string {
  const safeSec = Number.isFinite(sec) && sec > 0 ? Math.floor(sec) : 0;
  const hours = Math.floor(safeSec / 3600);
  const minutes = Math.floor((safeSec % 3600) / 60);
  const seconds = safeSec % 60;
  const mm = String(minutes).padStart(2, '0');
  const ss = String(seconds).padStart(2, '0');
  if (hours > 0) {
    return `${hours}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}

function clampNumber(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/**
 * Compute the effective periodic capture interval (seconds) for a given playback mode.
 * - `screen_share`: clamp(configured, 4, 60)
 * - `local_blob`: clamp(configured, 5, 60)
 * - `proxy_video` / `direct_video`: max(18, min(60, round(configured * 2))) so 2x2 contact
 *   sheets capture key visual transitions while keeping vision token usage low.
 */
export function computePlaybackCaptureIntervalSec(
  playbackMode: string,
  configuredIntervalSec: number,
): number {
  const safeConfigured = Number.isFinite(configuredIntervalSec)
    ? configuredIntervalSec
    : DEFAULT_PLAYBACK_CAPTURE_INTERVAL_SEC;

  if (playbackMode === 'screen_share') {
    return clampNumber(Math.round(safeConfigured), 4, 60);
  }
  if (playbackMode === 'local_blob') {
    return clampNumber(Math.round(safeConfigured), 5, 60);
  }
  if (playbackMode === 'proxy_video' || playbackMode === 'direct_video') {
    return Math.max(18, Math.min(60, Math.round(safeConfigured * 2)));
  }
  return clampNumber(Math.round(safeConfigured), 5, 60);
}

/**
 * Decide whether a newly started video should proactively emit one opening real frame
 * once active playback has elapsed past `minOpeningDelayMs` (~3s) and no live frame has
 * been uploaded for this item yet.
 */
export function shouldEmitInitialOpeningFrame(opts: {
  elapsedPlayMs: number;
  hasUploadedAnyFrame: boolean;
  minOpeningDelayMs?: number;
}): boolean {
  if (opts.hasUploadedAnyFrame) {
    return false;
  }
  if (!Number.isFinite(opts.elapsedPlayMs) || opts.elapsedPlayMs < 0) {
    return false;
  }
  const delayMs =
    typeof opts.minOpeningDelayMs === 'number' &&
    Number.isFinite(opts.minOpeningDelayMs) &&
    opts.minOpeningDelayMs >= 0
      ? opts.minOpeningDelayMs
      : DEFAULT_OPENING_FRAME_DELAY_MS;
  return opts.elapsedPlayMs >= delayMs;
}

function parseSubtitleTimestampToken(token: string): number | null {
  const cleaned = token.trim().replace(',', '.');
  const match = /^(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d+))?$/.exec(cleaned);
  if (!match) return null;

  const hours = match[1] ? Number.parseInt(match[1], 10) : 0;
  const minutes = Number.parseInt(match[2], 10);
  const seconds = Number.parseInt(match[3], 10);
  const fracRaw = match[4] ?? '';
  if (
    !Number.isFinite(hours) ||
    !Number.isFinite(minutes) ||
    !Number.isFinite(seconds) ||
    minutes >= 60 ||
    seconds >= 60
  ) {
    return null;
  }

  let fractionalSec = 0;
  if (fracRaw.length > 0) {
    const msStr = fracRaw.slice(0, 3).padEnd(3, '0');
    fractionalSec = Number.parseInt(msStr, 10) / 1000;
  }
  return hours * 3600 + minutes * 60 + seconds + fractionalSec;
}

function decodeBasicHtmlEntities(text: string): string {
  return text
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'");
}

function cleanSubtitleTextLines(lines: string[]): string {
  const merged = lines
    .map((line) =>
      decodeBasicHtmlEntities(
        line
          // Strip WebVTT inline timestamp tags and HTML/formatting tags
          .replace(/<[^>]*>/g, '')
          // Strip ASS/SSA style override blocks like {\an8}
          .replace(/\{\\[^}]*\}/g, ''),
      )
        .replace(/\s+/g, ' ')
        .trim(),
    )
    .filter((line) => line.length > 0)
    .join(' ');
  return merged.replace(/\s+/g, ' ').trim();
}

/**
 * Parse `.srt` and `.vtt` subtitle text into time-sorted cues.
 * Handles UTF-8 BOM, CRLF/LF, comma or dot milliseconds, optional hours,
 * WebVTT NOTE/STYLE/REGION blocks, multi-line cues, and basic HTML tags.
 */
export function parseClientSubtitles(rawText: string): ClientSubtitleCue[] {
  if (typeof rawText !== 'string' || rawText.trim().length === 0) {
    return [];
  }

  const normalized = rawText
    .replace(/^\uFEFF/, '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n');

  const blocks = normalized.split(/\n{2,}/);
  const cues: ClientSubtitleCue[] = [];

  for (const rawBlock of blocks) {
    const lines = rawBlock
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    if (lines.length === 0) continue;

    const firstLineUpper = lines[0].toUpperCase();
    // WebVTT comment/style/region blocks are always ignored in full (even if they mention `-->`)
    if (
      firstLineUpper === 'NOTE' ||
      firstLineUpper.startsWith('NOTE ') ||
      firstLineUpper.startsWith('NOTE\t') ||
      firstLineUpper === 'STYLE' ||
      firstLineUpper.startsWith('STYLE ') ||
      firstLineUpper === 'REGION' ||
      firstLineUpper.startsWith('REGION ')
    ) {
      continue;
    }
    if (firstLineUpper.startsWith('WEBVTT')) {
      const arrowIdxInHeader = lines.findIndex((line) => line.includes('-->'));
      if (arrowIdxInHeader === -1) {
        continue;
      }
      lines.splice(0, arrowIdxInHeader);
    }

    const timingIdx = lines.findIndex((line) => line.includes('-->'));
    if (timingIdx === -1) continue;

    const timingLine = lines[timingIdx];
    const arrowParts = timingLine.split('-->');
    if (arrowParts.length < 2) continue;

    const startToken = arrowParts[0].trim().split(/\s+/)[0] ?? '';
    const endToken = arrowParts[1].trim().split(/\s+/)[0] ?? '';
    const startSec = parseSubtitleTimestampToken(startToken);
    const endSec = parseSubtitleTimestampToken(endToken);
    if (startSec === null || endSec === null) continue;

    const text = cleanSubtitleTextLines(lines.slice(timingIdx + 1));
    if (!text) continue;

    cues.push({
      startSec,
      endSec: Math.max(startSec, endSec),
      text,
    });
  }

  cues.sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);
  return cues;
}

/**
 * Extract recent subtitle text strictly up to `currentTimeSec` (anti-spoiler).
 * Never returns any cue with `cue.startSec > currentTimeSec`.
 */
export function getSubtitleExcerptAt(
  cues: readonly ClientSubtitleCue[],
  currentTimeSec: number,
  windowSec = 12,
): string {
  if (!Array.isArray(cues) || cues.length === 0) return '';
  if (!Number.isFinite(currentTimeSec) || currentTimeSec < 0) return '';

  const safeWindow = Number.isFinite(windowSec) && windowSec >= 0 ? windowSec : 12;
  const windowStart = Math.max(0, currentTimeSec - safeWindow);
  const selected: string[] = [];

  for (const cue of cues) {
    if (!cue || !Number.isFinite(cue.startSec) || !Number.isFinite(cue.endSec)) continue;
    // Strict anti-spoiler boundary: never include future cues
    if (cue.startSec > currentTimeSec) continue;
    if (cue.endSec < windowStart && cue.startSec < windowStart) continue;

    const trimmed = cue.text.trim();
    if (!trimmed) continue;
    if (selected.length > 0 && selected[selected.length - 1] === trimmed) continue;
    selected.push(trimmed);
  }

  if (selected.length === 0) return '';
  const joined = selected.join(' ');
  if (joined.length <= SUBTITLE_EXCERPT_MAX_CHARS) {
    return joined;
  }
  return joined.slice(joined.length - SUBTITLE_EXCERPT_MAX_CHARS).trimStart();
}

/**
 * Compute Mean Absolute Difference (0..255) between two grayscale frame buffers
 * (typically 32x32 = 1024 bytes).
 */
export function computeGrayscaleMad(prev: Uint8Array, next: Uint8Array): number {
  if (prev.length === 0 && next.length === 0) return 0;
  if (prev.length !== next.length) return 255;

  let diffSum = 0;
  for (let i = 0; i < prev.length; i += 1) {
    const delta = prev[i] - next[i];
    diffSum += delta < 0 ? -delta : delta;
  }
  return diffSum / prev.length;
}

/**
 * Dwell-debounce + static-skip frame gate.
 * - Sudden scene change (mad >= sceneChangeThreshold): resets dwell timer, waits for stability.
 * - Stable for >= dwellMs and >= minIntervalMs since last emission: emits.
 * - Still / static without a new scene change after last emission: skips upload.
 */
export class DwellFrameGate {
  private readonly sceneChangeThreshold: number;
  private readonly dwellMs: number;
  private readonly minIntervalMs: number;

  private prevFrame: Uint8Array | null = null;
  private lastEmittedFrame: Uint8Array | null = null;
  private stableSinceMs: number | null = null;
  private lastEmitMs: number | null = null;
  private pendingEmit = false;

  constructor(options: DwellFrameGateOptions = {}) {
    this.sceneChangeThreshold =
      typeof options.sceneChangeThreshold === 'number' &&
      Number.isFinite(options.sceneChangeThreshold) &&
      options.sceneChangeThreshold >= 0
        ? options.sceneChangeThreshold
        : DEFAULT_SCENE_CHANGE_THRESHOLD;
    this.dwellMs =
      typeof options.dwellMs === 'number' && Number.isFinite(options.dwellMs) && options.dwellMs >= 0
        ? options.dwellMs
        : DEFAULT_DWELL_MS;
    this.minIntervalMs =
      typeof options.minIntervalMs === 'number' &&
      Number.isFinite(options.minIntervalMs) &&
      options.minIntervalMs >= 0
        ? options.minIntervalMs
        : DEFAULT_MIN_EMIT_INTERVAL_MS;
  }

  reset(): void {
    this.prevFrame = null;
    this.lastEmittedFrame = null;
    this.stableSinceMs = null;
    this.lastEmitMs = null;
    this.pendingEmit = false;
  }

  /**
   * Record an out-of-band manual emission (e.g., user clicked "看这幕")
   * so the automatic gate does not immediately re-upload the same static frame.
   */
  markEmitted(luma32: Uint8Array, nowMs: number = Date.now()): void {
    const copy = new Uint8Array(luma32);
    this.prevFrame = copy;
    this.lastEmittedFrame = copy;
    this.stableSinceMs = nowMs;
    this.lastEmitMs = nowMs;
    this.pendingEmit = false;
  }

  evaluate(luma32: Uint8Array, nowMs: number = Date.now()): DwellFrameDecision {
    const frameCopy = new Uint8Array(luma32);

    // First sample ever: enter pending stability wait
    if (this.prevFrame === null) {
      this.prevFrame = frameCopy;
      this.stableSinceMs = nowMs;
      this.pendingEmit = true;
      if (this.dwellMs === 0) {
        this.lastEmittedFrame = frameCopy;
        this.lastEmitMs = nowMs;
        this.pendingEmit = false;
        return { shouldEmit: true, reason: 'emit', mad: 255, stableDurationMs: 0 };
      }
      return { shouldEmit: false, reason: 'wait_dwell', mad: 255, stableDurationMs: 0 };
    }

    // Already emitted current scene; watch for a meaningful change from lastEmittedFrame
    if (!this.pendingEmit) {
      const baseline = this.lastEmittedFrame ?? this.prevFrame;
      const madFromEmitted = computeGrayscaleMad(baseline, frameCopy);
      this.prevFrame = frameCopy;

      if (madFromEmitted < this.sceneChangeThreshold) {
        const stableDurationMs =
          this.stableSinceMs !== null ? Math.max(0, nowMs - this.stableSinceMs) : 0;
        return { shouldEmit: false, reason: 'still', mad: madFromEmitted, stableDurationMs };
      }

      // Scene changed significantly: begin dwell timer
      this.pendingEmit = true;
      this.stableSinceMs = nowMs;
      if (this.dwellMs === 0) {
        if (this.lastEmitMs !== null && nowMs - this.lastEmitMs < this.minIntervalMs) {
          return { shouldEmit: false, reason: 'cooldown', mad: madFromEmitted, stableDurationMs: 0 };
        }
        this.lastEmittedFrame = frameCopy;
        this.lastEmitMs = nowMs;
        this.pendingEmit = false;
        return { shouldEmit: true, reason: 'emit', mad: madFromEmitted, stableDurationMs: 0 };
      }
      return { shouldEmit: false, reason: 'scene_changed', mad: madFromEmitted, stableDurationMs: 0 };
    }

    // Currently waiting for a new scene to stabilize
    const stepMad = computeGrayscaleMad(this.prevFrame, frameCopy);
    this.prevFrame = frameCopy;

    if (stepMad >= this.sceneChangeThreshold) {
      // Still changing / user swiping rapidly: reset dwell timer
      this.stableSinceMs = nowMs;
      return { shouldEmit: false, reason: 'scene_changed', mad: stepMad, stableDurationMs: 0 };
    }

    const stableSince = this.stableSinceMs ?? nowMs;
    const stableDurationMs = Math.max(0, nowMs - stableSince);

    if (stableDurationMs < this.dwellMs) {
      return { shouldEmit: false, reason: 'wait_dwell', mad: stepMad, stableDurationMs };
    }

    if (this.lastEmitMs !== null && nowMs - this.lastEmitMs < this.minIntervalMs) {
      return { shouldEmit: false, reason: 'cooldown', mad: stepMad, stableDurationMs };
    }

    // If the user swiped away and immediately landed back on the exact same static frame
    if (
      this.lastEmittedFrame !== null &&
      computeGrayscaleMad(this.lastEmittedFrame, frameCopy) < this.sceneChangeThreshold
    ) {
      this.pendingEmit = false;
      return { shouldEmit: false, reason: 'still', mad: stepMad, stableDurationMs };
    }

    this.lastEmittedFrame = frameCopy;
    this.lastEmitMs = nowMs;
    this.pendingEmit = false;
    return { shouldEmit: true, reason: 'emit', mad: stepMad, stableDurationMs };
  }
}

function isSecurityError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const candidate = err as { name?: unknown; message?: unknown };
  if (candidate.name === 'SecurityError') return true;
  if (typeof candidate.message === 'string') {
    const lower = candidate.message.toLowerCase();
    return lower.includes('tainted') || lower.includes('cross-origin');
  }
  return false;
}

function extractLuma32FromSource(
  source: CanvasImageSource,
): Uint8Array | { error: 'cors_tainted' | 'not_ready' } {
  if (typeof document === 'undefined') {
    return { error: 'not_ready' };
  }
  const lumaCanvas = document.createElement('canvas');
  lumaCanvas.width = LUMA_GRID_SIZE;
  lumaCanvas.height = LUMA_GRID_SIZE;
  const lumaCtx = lumaCanvas.getContext('2d', { willReadFrequently: true });
  if (!lumaCtx) {
    return { error: 'not_ready' };
  }

  try {
    lumaCtx.drawImage(source, 0, 0, LUMA_GRID_SIZE, LUMA_GRID_SIZE);
    const pixels = lumaCtx.getImageData(0, 0, LUMA_GRID_SIZE, LUMA_GRID_SIZE).data;
    const luma = new Uint8Array(LUMA_GRID_SIZE * LUMA_GRID_SIZE);
    for (let i = 0, px = 0; i < luma.length; i += 1, px += 4) {
      luma[i] = Math.round(0.299 * pixels[px] + 0.587 * pixels[px + 1] + 0.114 * pixels[px + 2]);
    }
    return luma;
  } catch (err) {
    if (isSecurityError(err)) {
      console.warn('[tvCapture] Canvas read blocked by CORS taint while sampling luma32');
      return { error: 'cors_tainted' };
    }
    console.warn('[tvCapture] Failed to sample luma32 from video:', err);
    return { error: 'not_ready' };
  }
}

/**
 * Fast 32x32 grayscale frame sampling for low-overhead motion / dwell checks
 * without encoding a full JPEG on skipped ticks.
 */
export function sampleVideoLuma32(video: HTMLVideoElement): SampleVideoLumaResult {
  if (
    typeof document === 'undefined' ||
    !video ||
    video.readyState < 2 ||
    video.videoWidth <= 0 ||
    video.videoHeight <= 0
  ) {
    return { error: 'not_ready' };
  }
  return extractLuma32FromSource(video);
}

/**
 * Capture the current <video> frame as a compact JPEG data URI + 32x32 grayscale signature.
 * Explicitly catches CORS tainted canvas SecurityError and returns `{ error: 'cors_tainted' }`.
 */
export function captureVideoFrameAsJpeg(
  video: HTMLVideoElement,
  opts: CaptureVideoFrameOptions = {},
): CaptureVideoFrameResult {
  if (
    typeof document === 'undefined' ||
    !video ||
    video.readyState < 2 ||
    video.videoWidth <= 0 ||
    video.videoHeight <= 0
  ) {
    return { error: 'not_ready' };
  }

  const maxWidth =
    typeof opts.maxWidth === 'number' && Number.isFinite(opts.maxWidth) && opts.maxWidth >= 64
      ? Math.round(opts.maxWidth)
      : 540;
  const baseQuality =
    typeof opts.quality === 'number' && Number.isFinite(opts.quality)
      ? Math.min(0.95, Math.max(0.2, opts.quality))
      : 0.72;

  const scale = Math.min(1, maxWidth / video.videoWidth);
  const targetWidth = Math.max(1, Math.round(video.videoWidth * scale));
  const targetHeight = Math.max(1, Math.round(video.videoHeight * scale));

  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return { error: 'not_ready' };
  }

  try {
    ctx.drawImage(video, 0, 0, targetWidth, targetHeight);
    let dataUri = canvas.toDataURL('image/jpeg', baseQuality);
    if (!dataUri || !dataUri.startsWith('data:image/')) {
      return { error: 'not_ready' };
    }
    if (dataUri.length > SINGLE_FRAME_MAX_DATA_URI_BYTES) {
      dataUri = canvas.toDataURL('image/jpeg', Math.max(0.42, baseQuality - 0.22));
    }

    const lumaResult = extractLuma32FromSource(canvas);
    if (!(lumaResult instanceof Uint8Array)) {
      return lumaResult;
    }

    return { dataUri, luma32: lumaResult };
  } catch (err) {
    if (isSecurityError(err)) {
      console.warn('[tvCapture] Video frame capture blocked by CORS tainted canvas');
      return { error: 'cors_tainted' };
    }
    console.warn('[tvCapture] Video frame capture failed:', err);
    return { error: 'not_ready' };
  }
}

function loadImageFromDataUri(dataUri: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode keyframe data URI'));
    img.src = dataUri;
  });
}

function drawContactSheetCanvas(
  items: Array<{ img: HTMLImageElement; atSec: number }>,
  tileWidth: number,
  tileHeight: number,
): HTMLCanvasElement | null {
  if (typeof document === 'undefined' || items.length === 0) return null;

  const cols = items.length === 1 ? 1 : 2;
  const rows = items.length <= 2 ? 1 : 2;
  const gap = 2;
  const canvasWidth = cols * tileWidth + (cols - 1) * gap;
  const canvasHeight = rows * tileHeight + (rows - 1) * gap;

  const canvas = document.createElement('canvas');
  canvas.width = canvasWidth;
  canvas.height = canvasHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#1C1917';
  ctx.fillRect(0, 0, canvasWidth, canvasHeight);

  const fontSize = Math.max(10, Math.round(tileHeight * 0.075));
  ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
  ctx.textBaseline = 'middle';

  items.forEach(({ img, atSec }, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const tileX = col * (tileWidth + gap);
    const tileY = row * (tileHeight + gap);

    ctx.fillStyle = '#11100F';
    ctx.fillRect(tileX, tileY, tileWidth, tileHeight);

    const imgW = img.naturalWidth || img.width || tileWidth;
    const imgH = img.naturalHeight || img.height || tileHeight;
    const fitScale = Math.min(tileWidth / imgW, tileHeight / imgH);
    const drawW = Math.max(1, Math.round(imgW * fitScale));
    const drawH = Math.max(1, Math.round(imgH * fitScale));
    const offsetX = tileX + Math.floor((tileWidth - drawW) / 2);
    const offsetY = tileY + Math.floor((tileHeight - drawH) / 2);
    ctx.drawImage(img, offsetX, offsetY, drawW, drawH);

    // Draw crisp `t=MM:SS` timestamp pill on top-left corner of each tile
    const label = `t=${formatTvTimestamp(atSec)}`;
    const padX = 6;
    const badgeH = fontSize + 8;
    const textW = Math.ceil(ctx.measureText(label).width);
    const badgeW = Math.min(tileWidth - 10, textW + padX * 2);
    const badgeX = tileX + 5;
    const badgeY = tileY + 5;

    ctx.fillStyle = 'rgba(28, 25, 23, 0.8)';
    ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
    ctx.fillStyle = '#FAF7F2';
    ctx.fillText(label, badgeX + padX, badgeY + badgeH / 2 + 0.5);
  });

  return canvas;
}

/**
 * Stitch 1-4 keyframes into a compact 2x2 (or 1x1 / 2x1) JPEG contact sheet
 * with `t=MM:SS` corner badges, iteratively compressed to <= 60 KB.
 */
export async function composeContactSheet2x2(frames: ContactSheetFrame[]): Promise<string> {
  if (typeof document === 'undefined' || !Array.isArray(frames) || frames.length === 0) {
    return '';
  }

  const sliced = frames.slice(0, 4).filter((f) => Boolean(f?.dataUri));
  if (sliced.length === 0) return '';

  const loaded: Array<{ img: HTMLImageElement; atSec: number }> = [];
  for (const frame of sliced) {
    try {
      const img = await loadImageFromDataUri(frame.dataUri);
      loaded.push({ img, atSec: frame.atSec });
    } catch (err) {
      console.warn('[tvCapture] Skipping undecodable frame in contact sheet:', err);
    }
  }
  if (loaded.length === 0) return '';

  const sizeSteps: Array<[number, number]> =
    loaded.length === 1
      ? [
          [480, 270],
          [384, 216],
          [320, 180],
        ]
      : [
          [320, 180],
          [256, 144],
          [208, 117],
        ];
  const qualitySteps = [0.72, 0.6, 0.5, 0.4];

  let lastResult = '';
  for (const [tileW, tileH] of sizeSteps) {
    const canvas = drawContactSheetCanvas(loaded, tileW, tileH);
    if (!canvas) continue;
    for (const quality of qualitySteps) {
      const uri = canvas.toDataURL('image/jpeg', quality);
      if (!uri.startsWith('data:image/')) continue;
      lastResult = uri;
      if (uri.length <= CONTACT_SHEET_MAX_DATA_URI_BYTES) {
        return uri;
      }
    }
  }

  return lastResult;
}

/**
 * Select the best supported MediaRecorder audio MIME type for tab audio slicing.
 */
export function pickSupportedAudioRecorderMime(): string | null {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return null;
  }
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/ogg;codecs=opus',
    'audio/mp4',
  ];
  for (const mime of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    } catch {
      // ignore unsupported probe error
    }
  }
  return null;
}

/**
 * Convert a recorded audio Blob into a raw base64 string (without data URI prefix).
 */
export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    if (typeof FileReader === 'undefined') {
      reject(new Error('FileReader is unavailable'));
      return;
    }
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const commaIdx = result.indexOf(',');
      resolve(commaIdx >= 0 ? result.slice(commaIdx + 1) : result);
    };
    reader.onerror = () => reject(reader.error ?? new Error('Failed to encode audio blob'));
    reader.readAsDataURL(blob);
  });
}
