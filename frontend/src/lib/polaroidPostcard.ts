import { buildApiUrl, getApiBase, getStoredToken } from './api';

export type PolaroidPostcardKind = 'quote' | 'diary' | 'photo';

export interface PolaroidPostcardInput {
  kind?: PolaroidPostcardKind;
  title?: string;
  subtitle?: string;
  content?: string;
  note?: string;
  imageUrl?: string | null;
  dateStr?: string;
  weekdayCn?: string;
  lunarText?: string;
  solarTerm?: string | null;
  festival?: string | null;
  weather?: string;
  worldName?: string;
  filename?: string;
}

const CANVAS_WIDTH = 760;
const DPR = 2;
const OUTER_PAD = 36;
const CARD_PAD_X = 34;
const CARD_PAD_TOP = 34;
const CARD_PAD_BOTTOM = 30;
const PHOTO_RADIUS = 14;
const IMAGE_FETCH_TIMEOUT_MS = 15_000;

const SANS_FONT =
  '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans SC", system-ui, -apple-system, sans-serif';
const SERIF_FONT =
  '"Songti SC", "STSong", "Noto Serif SC", "Source Han Serif SC", Georgia, serif';

const KIND_BADGE_MAP: Record<
  PolaroidPostcardKind,
  { label: string; bg: string; border: string; ink: string }
> = {
  quote: {
    label: '收藏金句',
    bg: '#FCEEE8',
    border: '#F0CEBE',
    ink: '#A84E32',
  },
  diary: {
    label: '角色日记',
    bg: '#ECF4EE',
    border: '#C9DFD0',
    ink: '#365D47',
  },
  photo: {
    label: '小镇留影',
    bg: '#FAF2E1',
    border: '#E9D4AC',
    ink: '#8C5B19',
  },
};

function sanitizeFilenamePart(raw: string, fallback: string): string {
  const cleaned = raw
    .replace(/[\\/:*?"<>|\u0000-\u001F\s]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 48);
  return cleaned || fallback;
}

function buildDefaultFilename(input: PolaroidPostcardInput): string {
  const worldPart = sanitizeFilenamePart(input.worldName || 'tide-town', 'tide-town');
  const kindPart = input.kind ?? 'photo';
  const datePart = sanitizeFilenamePart(
    input.dateStr || new Date().toISOString().slice(0, 10),
    'postcard',
  );
  return `${worldPart}-${kindPart}-${datePart}.png`;
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

export function wrapCanvasText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
  maxLines: number,
): string[] {
  if (maxLines <= 0 || text.length === 0) return [];
  const normalized = text.replace(/\r\n?/g, '\n');
  const paragraphs = normalized.split('\n');
  const lines: string[] = [];
  let truncated = false;

  for (let pIdx = 0; pIdx < paragraphs.length; pIdx += 1) {
    const para = paragraphs[pIdx];
    if (lines.length >= maxLines) {
      if (paragraphs.slice(pIdx).some((p) => p.length > 0)) {
        truncated = true;
      }
      break;
    }
    if (para.length === 0) {
      lines.push('');
      continue;
    }

    let current = '';
    const chars = Array.from(para);
    for (let i = 0; i < chars.length; i += 1) {
      const ch = chars[i];
      const next = current + ch;
      if (ctx.measureText(next).width <= maxWidth || current.length === 0) {
        current = next;
      } else {
        lines.push(current);
        if (lines.length >= maxLines) {
          truncated = true;
          current = '';
          break;
        }
        current = ch;
      }
    }
    if (current.length > 0) {
      if (lines.length < maxLines) {
        lines.push(current);
      } else {
        truncated = true;
      }
    }
  }

  if (truncated) {
    while (lines.length > 1 && lines[lines.length - 1] === '') {
      lines.pop();
    }
    if (lines.length > 0) {
      const lastChars = Array.from(lines[lines.length - 1]);
      while (lastChars.length > 1 && ctx.measureText(`${lastChars.join('')}…`).width > maxWidth) {
        lastChars.pop();
      }
      lines[lines.length - 1] = `${lastChars.join('')}…`;
    }
  }

  return lines;
}

/**
 * Determine whether a resolved HTTP(S) URL targets the trusted API origin
 * (configured `getApiBase()` origin when set, or same-origin `window.location.origin`
 * otherwise). Only trusted API origins may receive Bearer tokens or cookies.
 */
export function resolveTrustedApiOrigin(): string | null {
  if (typeof window === 'undefined' || !window.location?.href) return null;
  const apiBase = getApiBase().trim();
  if (apiBase) {
    try {
      const parsedBase = new URL(apiBase, window.location.href);
      if (parsedBase.protocol === 'http:' || parsedBase.protocol === 'https:') {
        return parsedBase.origin;
      }
    } catch {
      return null;
    }
    return null;
  }
  try {
    const pageUrl = new URL(window.location.href);
    if (
      (pageUrl.protocol === 'http:' || pageUrl.protocol === 'https:') &&
      pageUrl.origin !== 'null'
    ) {
      return pageUrl.origin;
    }
  } catch {
    // ignore
  }
  return null;
}

/**
 * Safely fetch an image and decode it from a local blob ObjectURL so the output `<canvas>`
 * is never CORS-tainted.
 * Credentials (Authorization Bearer header and cookies) are strictly attached ONLY when the
 * resolved URL matches the trusted API origin; external third-party origins are fetched
 * anonymously (`credentials: 'omit'`) and degrade cleanly to pure-text stationery on failure.
 */
async function loadSafeCanvasImage(rawUrl?: string | null): Promise<HTMLImageElement | null> {
  const trimmed = rawUrl?.trim();
  if (!trimmed) return null;

  const resolvedUrl = buildApiUrl(trimmed);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), IMAGE_FETCH_TIMEOUT_MS);

  let objectUrl: string | null = null;
  try {
    let blob: Blob;
    if (/^(?:blob:|data:)/i.test(resolvedUrl)) {
      const res = await fetch(resolvedUrl, { signal: controller.signal });
      if (!res.ok) return null;
      blob = await res.blob();
    } else {
      let targetUrl: URL;
      try {
        targetUrl = new URL(resolvedUrl, window.location.href);
      } catch {
        return null;
      }
      if (targetUrl.protocol !== 'http:' && targetUrl.protocol !== 'https:') {
        return null;
      }

      const trustedApiOrigin = resolveTrustedApiOrigin();
      const isTrustedOrigin =
        trustedApiOrigin !== null && targetUrl.origin === trustedApiOrigin;

      let res: Response;
      if (isTrustedOrigin) {
        const headers = new Headers();
        const token = getStoredToken()?.trim();
        if (token) {
          headers.set('Authorization', `Bearer ${token}`);
        }
        res = await fetch(targetUrl.href, {
          credentials: 'include',
          headers,
          signal: controller.signal,
        });
      } else {
        // Never send Bearer tokens or cookies to third-party origins
        res = await fetch(targetUrl.href, {
          credentials: 'omit',
          mode: 'cors',
          signal: controller.signal,
        });
      }
      if (!res.ok) return null;
      blob = await res.blob();
    }

    if (!blob || blob.size === 0) return null;
    if (blob.type && !blob.type.toLowerCase().startsWith('image/')) {
      return null;
    }

    objectUrl = URL.createObjectURL(blob);
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.decoding = 'async';
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('image_decode_failed'));
      el.src = objectUrl!;
    });

    if (!img.naturalWidth || !img.naturalHeight) return null;
    return img;
  } catch (err) {
    console.warn('[polaroidPostcard] image load skipped, degrading to stationery mode:', err);
    return null;
  } finally {
    window.clearTimeout(timer);
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
    }
  }
}

function drawPaperTexture(ctx: CanvasRenderingContext2D, width: number, height: number): void {
  // Warm stationery gradient base
  const bgGrad = ctx.createLinearGradient(0, 0, width, height);
  bgGrad.addColorStop(0, '#FBF5EB');
  bgGrad.addColorStop(0.55, '#F6EDE0');
  bgGrad.addColorStop(1, '#F1E4D2');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  // Subtle deterministic paper grain flecks (zero external assets)
  let seed = 20261217;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };
  const dotCount = Math.min(900, Math.floor((width * height) / 720));
  for (let i = 0; i < dotCount; i += 1) {
    const x = nextRand() * width;
    const y = nextRand() * height;
    const r = 0.45 + nextRand() * 0.9;
    const isWarm = nextRand() > 0.42;
    ctx.fillStyle = isWarm ? 'rgba(176, 134, 98, 0.055)' : 'rgba(255, 253, 248, 0.18)';
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Subtle outer corner rules
  ctx.save();
  ctx.strokeStyle = 'rgba(196, 168, 138, 0.28)';
  ctx.lineWidth = 1;
  drawRoundedRectPath(ctx, 14, 14, width - 28, height - 28, 22);
  ctx.stroke();
  ctx.restore();
}

function drawWashiTape(ctx: CanvasRenderingContext2D, centerX: number, topY: number): void {
  ctx.save();
  ctx.translate(centerX, topY);
  ctx.rotate(-0.025);
  const w = 128;
  const h = 24;
  ctx.fillStyle = 'rgba(214, 152, 122, 0.34)';
  drawRoundedRectPath(ctx, -w / 2, -h / 2, w, h, 4);
  ctx.fill();
  ctx.strokeStyle = 'rgba(190, 122, 92, 0.25)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
}

function drawPostmarkStamp(
  ctx: CanvasRenderingContext2D,
  centerX: number,
  centerY: number,
  dateStr: string,
  topRingText: string,
  bottomRingText: string,
): void {
  ctx.save();
  ctx.translate(centerX, centerY);
  ctx.rotate(-0.11);

  const ink = 'rgba(182, 86, 58, 0.80)';
  const inkSoft = 'rgba(182, 86, 58, 0.52)';
  const outerR = 46;
  const innerR = 39;

  // Wavy cancellation lines to the left of the postmark
  ctx.strokeStyle = inkSoft;
  ctx.lineWidth = 1.3;
  for (let row = -1; row <= 1; row += 1) {
    const yBase = row * 9;
    ctx.beginPath();
    for (let x = -112; x <= -outerR - 6; x += 6) {
      const waveY = yBase + Math.sin((x + row * 8) * 0.22) * 2.4;
      if (x === -112) ctx.moveTo(x, waveY);
      else ctx.lineTo(x, waveY);
    }
    ctx.stroke();
  }

  // Concentric circular rings
  ctx.strokeStyle = ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(0, 0, outerR, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = inkSoft;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(0, 0, innerR, 0, Math.PI * 2);
  ctx.stroke();

  // Center date band rules
  ctx.strokeStyle = ink;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(-innerR + 4, -12);
  ctx.lineTo(innerR - 4, -12);
  ctx.moveTo(-innerR + 4, 12);
  ctx.lineTo(innerR - 4, 12);
  ctx.stroke();

  // Center date text
  ctx.fillStyle = ink;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `700 12.5px ui-monospace, SFMono-Regular, Menlo, monospace`;
  const compactDate = dateStr.replace(/-/g, '.');
  ctx.fillText(compactDate.slice(0, 10), 0, 0.5);

  // Upper ring caption (lunar / festival / solar term)
  ctx.font = `600 9.5px ${SANS_FONT}`;
  const cleanTop = topRingText.slice(0, 9);
  ctx.fillText(cleanTop || '潮汐邮戳', 0, -24);

  // Lower ring caption (weather or weekday)
  ctx.font = `500 9.5px ${SANS_FONT}`;
  const cleanBottom = bottomRingText.slice(0, 9);
  ctx.fillText(cleanBottom || '晴朗微风', 0, 24);

  ctx.restore();
}

function drawFramedPhoto(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  x: number,
  y: number,
  frameW: number,
  frameH: number,
): void {
  ctx.save();
  drawRoundedRectPath(ctx, x, y, frameW, frameH, PHOTO_RADIUS);
  ctx.clip();

  // Warm matte background behind photo
  ctx.fillStyle = '#F3EBE0';
  ctx.fillRect(x, y, frameW, frameH);

  const imgRatio = img.naturalWidth / img.naturalHeight;
  const frameRatio = frameW / frameH;
  const ratioDiff = Math.max(imgRatio / frameRatio, frameRatio / imgRatio);

  if (ratioDiff <= 1.45) {
    // Crisp cover crop with upper-third bias for vertical portraits so faces stay centered
    let drawW = frameW;
    let drawH = frameH;
    let dx = x;
    let dy = y;
    if (imgRatio > frameRatio) {
      drawH = frameH;
      drawW = frameH * imgRatio;
      dx = x - (drawW - frameW) / 2;
    } else {
      drawW = frameW;
      drawH = frameW / imgRatio;
      const verticalBias = imgRatio < 0.9 ? 0.22 : 0.45;
      dy = y - (drawH - frameH) * verticalBias;
    }
    ctx.drawImage(img, dx, dy, drawW, drawH);
  } else {
    // Very tall or wide images: contain with subtle warm matte margin
    const pad = 10;
    const innerW = frameW - pad * 2;
    const innerH = frameH - pad * 2;
    let drawW = innerW;
    let drawH = innerW / imgRatio;
    if (drawH > innerH) {
      drawH = innerH;
      drawW = innerH * imgRatio;
    }
    const dx = x + (frameW - drawW) / 2;
    const dy = y + (frameH - drawH) / 2;
    ctx.drawImage(img, dx, dy, drawW, drawH);
  }

  ctx.restore();

  // Subtle photo frame inner hairline
  ctx.save();
  ctx.strokeStyle = 'rgba(130, 108, 90, 0.16)';
  ctx.lineWidth = 1;
  drawRoundedRectPath(ctx, x + 0.5, y + 0.5, frameW - 1, frameH - 1, PHOTO_RADIUS);
  ctx.stroke();
  ctx.restore();
}

function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    if (typeof canvas.toBlob === 'function') {
      canvas.toBlob((blob) => {
        if (blob) {
          resolve(blob);
          return;
        }
        reject(new Error('导出明信片图片失败'));
      }, 'image/png');
      return;
    }
    try {
      const dataUrl = canvas.toDataURL('image/png');
      const parts = dataUrl.split(',');
      const bin = atob(parts[1] ?? '');
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) {
        bytes[i] = bin.charCodeAt(i);
      }
      resolve(new Blob([bytes], { type: 'image/png' }));
    } catch (err) {
      reject(err instanceof Error ? err : new Error('导出明信片图片失败'));
    }
  });
}

/**
 * Render a warm-paper polaroid postcard entirely on local `<canvas>` (2x DPR, zero external requests).
 */
export async function renderPolaroidPostcardBlob(
  input: PolaroidPostcardInput,
): Promise<Blob> {
  if (typeof document === 'undefined') {
    throw new Error('当前环境不支持生成明信片');
  }

  const kind: PolaroidPostcardKind = input.kind ?? (input.imageUrl ? 'photo' : 'quote');
  const badge = KIND_BADGE_MAP[kind];
  const worldName = (input.worldName || '潮汐小镇').trim() || '潮汐小镇';
  const dateStr = (input.dateStr || new Date().toISOString().slice(0, 10)).trim();
  const title = (input.title || '').trim();
  const subtitle = (input.subtitle || '').trim();
  // Preserve original body & note text verbatim (never `.trim()` away user formatting)
  const rawContent = input.content ?? '';
  const hasContent = rawContent.trim().length > 0;
  const rawNote = input.note ?? '';
  const hasNote = rawNote.trim().length > 0;

  const loadedImg = await loadSafeCanvasImage(input.imageUrl);

  const cardX = OUTER_PAD;
  const cardW = CANVAS_WIDTH - OUTER_PAD * 2;
  const innerX = cardX + CARD_PAD_X;
  const innerW = cardW - CARD_PAD_X * 2;

  // Measure layout height dynamically using a scratch 2D context
  const measureCanvas = document.createElement('canvas');
  const mCtx = measureCanvas.getContext('2d');
  if (!mCtx) {
    throw new Error('浏览器 Canvas 2D 上下文不可用');
  }

  // Photo box height (for quote/diary with portrait avatar, use a compact side/header portrait; for photo, full polaroid stage)
  const isFullPhotoLayout = kind === 'photo' && loadedImg !== null;
  const isPortraitChip = !isFullPhotoLayout && loadedImg !== null;

  let photoH = 0;
  if (isFullPhotoLayout && loadedImg) {
    const imgRatio = loadedImg.naturalWidth / loadedImg.naturalHeight;
    const clampedRatio = Math.max(0.82, Math.min(1.62, imgRatio));
    photoH = Math.round(Math.min(580, Math.max(300, innerW / clampedRatio)));
  }

  // Wrap main content lines
  const contentFontSize = kind === 'quote' ? 23 : kind === 'diary' ? 19 : 17;
  const contentLineHeight = kind === 'quote' ? 37 : kind === 'diary' ? 32 : 28;
  const contentFont =
    kind === 'quote'
      ? `500 ${contentFontSize}px ${SERIF_FONT}`
      : `400 ${contentFontSize}px ${SANS_FONT}`;
  const contentTextWidth = kind === 'quote' ? innerW - 28 : innerW;
  mCtx.font = contentFont;
  const displayContent = hasContent
    ? kind === 'quote'
      ? `“${rawContent}”`
      : rawContent
    : '';
  const contentLines = displayContent
    ? wrapCanvasText(mCtx, displayContent, contentTextWidth, kind === 'photo' ? 6 : 14)
    : [];

  // Wrap note lines
  const noteFont = `400 15px ${SANS_FONT}`;
  const noteLineHeight = 24;
  mCtx.font = noteFont;
  const noteLines = hasNote
    ? wrapCanvasText(mCtx, `手账批注：${rawNote}`, innerW - 36, 5)
    : [];

  // Compute total height
  let cursorY = OUTER_PAD + CARD_PAD_TOP;
  if (isFullPhotoLayout) {
    cursorY += photoH + 24;
  }

  // Top header row (badge + optional avatar + title/subtitle)
  cursorY += isPortraitChip ? 62 : subtitle ? 50 : 34;

  // Content block
  if (contentLines.length > 0) {
    cursorY += 16 + contentLines.length * contentLineHeight + 10;
  }

  // Note callout block
  let noteBoxH = 0;
  if (noteLines.length > 0) {
    noteBoxH = 22 + noteLines.length * noteLineHeight;
    cursorY += 12 + noteBoxH;
  }

  // Footer with world signature + circular postmark stamp
  const footerH = 122;
  cursorY += 22 + footerH;
  const totalHeight = Math.max(460, cursorY + CARD_PAD_BOTTOM + OUTER_PAD);

  // Allocate final 2x crisp canvas
  const canvas = document.createElement('canvas');
  canvas.width = CANVAS_WIDTH * DPR;
  canvas.height = totalHeight * DPR;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('无法初始化明信片画布');
  }
  ctx.scale(DPR, DPR);

  // 1. Warm handmade stationery background
  drawPaperTexture(ctx, CANVAS_WIDTH, totalHeight);

  // 2. Polaroid / postcard mount with warm shadow
  const cardH = totalHeight - OUTER_PAD * 2;
  ctx.save();
  ctx.shadowColor = 'rgba(44, 37, 32, 0.12)';
  ctx.shadowBlur = 28;
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = 12;
  ctx.fillStyle = '#FFFEFA';
  drawRoundedRectPath(ctx, cardX, OUTER_PAD, cardW, cardH, 24);
  ctx.fill();
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = '#E8DFD2';
  ctx.lineWidth = 1.25;
  drawRoundedRectPath(ctx, cardX, OUTER_PAD, cardW, cardH, 24);
  ctx.stroke();
  ctx.restore();

  // Subtle decorative washi tape at top center
  drawWashiTape(ctx, CANVAS_WIDTH / 2, OUTER_PAD + 2);

  let y = OUTER_PAD + CARD_PAD_TOP;

  // 3. Full Polaroid Image Stage (for photo postcards)
  if (isFullPhotoLayout && loadedImg) {
    drawFramedPhoto(ctx, loadedImg, innerX, y, innerW, photoH);
    y += photoH + 24;
  }

  // 4. Header row: Category badge + optional portrait avatar + title / subtitle
  let textStartX = innerX;
  if (isPortraitChip && loadedImg) {
    const avatarSize = 52;
    ctx.save();
    ctx.beginPath();
    ctx.arc(innerX + avatarSize / 2, y + avatarSize / 2, avatarSize / 2, 0, Math.PI * 2);
    ctx.clip();
    const imgRatio = loadedImg.naturalWidth / loadedImg.naturalHeight;
    let dw = avatarSize;
    let dh = avatarSize;
    let dx = innerX;
    let dy = y;
    if (imgRatio > 1) {
      dw = avatarSize * imgRatio;
      dx = innerX - (dw - avatarSize) / 2;
    } else {
      dh = avatarSize / imgRatio;
      dy = y - (dh - avatarSize) * 0.2;
    }
    ctx.drawImage(loadedImg, dx, dy, dw, dh);
    ctx.restore();

    ctx.save();
    ctx.strokeStyle = '#E5D6C5';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(innerX + avatarSize / 2, y + avatarSize / 2, avatarSize / 2, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    textStartX = innerX + avatarSize + 14;
  }

  // Category pill badge
  ctx.font = `600 12px ${SANS_FONT}`;
  const badgeTextW = ctx.measureText(badge.label).width;
  const badgeW = badgeTextW + 20;
  const badgeH = 24;
  ctx.fillStyle = badge.bg;
  drawRoundedRectPath(ctx, textStartX, y + 2, badgeW, badgeH, 12);
  ctx.fill();
  ctx.strokeStyle = badge.border;
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = badge.ink;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(badge.label, textStartX + 10, y + 2 + badgeH / 2 + 0.5);

  // Title beside badge
  if (title) {
    ctx.fillStyle = '#2C2520';
    ctx.font = `700 18px ${SANS_FONT}`;
    ctx.textBaseline = 'middle';
    const titleX = textStartX + badgeW + 12;
    const availTitleW = innerX + innerW - titleX;
    const [singleTitle] = wrapCanvasText(ctx, title, Math.max(80, availTitleW), 1);
    ctx.fillText(singleTitle || title, titleX, y + 14.5);
  }

  // Subtitle below badge/title when portrait chip is present or on right
  if (subtitle) {
    ctx.fillStyle = '#8C7F74';
    ctx.font = `400 12.5px ${SANS_FONT}`;
    ctx.textBaseline = 'top';
    const subY = isPortraitChip ? y + 32 : y + 30;
    const [singleSub] = wrapCanvasText(ctx, subtitle, innerX + innerW - textStartX, 1);
    ctx.fillText(singleSub || subtitle, textStartX, subY);
  }

  y += isPortraitChip ? 62 : subtitle ? 50 : 34;

  // 5. Main body text (Quote / Diary / Photo Caption)
  if (contentLines.length > 0) {
    y += 14;
    if (kind === 'quote') {
      // Soft vertical terracotta accent rule for quotes
      const blockH = contentLines.length * contentLineHeight;
      ctx.fillStyle = '#DF9578';
      drawRoundedRectPath(ctx, innerX, y + 4, 4, Math.max(24, blockH - 8), 2);
      ctx.fill();
    }
    ctx.fillStyle = '#2C2520';
    ctx.font = contentFont;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const bodyX = kind === 'quote' ? innerX + 20 : innerX;
    for (let i = 0; i < contentLines.length; i += 1) {
      ctx.fillText(contentLines[i], bodyX, y + i * contentLineHeight);
    }
    y += contentLines.length * contentLineHeight + 10;
  }

  // 6. Hand-journal annotation block (`note`)
  if (noteLines.length > 0) {
    y += 10;
    ctx.fillStyle = '#FAF0E4';
    drawRoundedRectPath(ctx, innerX, y, innerW, noteBoxH, 14);
    ctx.fill();
    ctx.strokeStyle = '#EFE0CE';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#C86D4E';
    drawRoundedRectPath(ctx, innerX + 10, y + 10, 3.5, noteBoxH - 20, 2);
    ctx.fill();

    ctx.fillStyle = '#7E4F33';
    ctx.font = noteFont;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    for (let i = 0; i < noteLines.length; i += 1) {
      ctx.fillText(noteLines[i], innerX + 22, y + 11 + i * noteLineHeight);
    }
    y += noteBoxH;
  }

  // 7. Footer: Dashed stationery divider + World Signature + Postmark Stamp
  const footerTopY = totalHeight - OUTER_PAD - CARD_PAD_BOTTOM - footerH;
  ctx.save();
  ctx.strokeStyle = '#E8DFD2';
  ctx.lineWidth = 1;
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(innerX, footerTopY + 8);
  ctx.lineTo(innerX + innerW, footerTopY + 8);
  ctx.stroke();
  ctx.restore();

  // Left footer metadata (world signature & date line)
  const metaY = footerTopY + 32;
  ctx.fillStyle = '#2C2520';
  ctx.font = `700 17px ${SERIF_FONT}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(worldName, innerX, metaY);

  const dateLineParts = [
    dateStr,
    input.weekdayCn?.trim(),
    input.lunarText?.trim(),
    input.solarTerm?.trim(),
    input.festival?.trim(),
  ].filter(Boolean);
  ctx.fillStyle = '#7D7066';
  ctx.font = `400 12.5px ${SANS_FONT}`;
  const [metaDateLine] = wrapCanvasText(
    ctx,
    dateLineParts.join(' · '),
    innerW - 190,
    1,
  );
  if (metaDateLine) {
    ctx.fillText(metaDateLine, innerX, metaY + 28);
  }

  const weatherText = input.weather?.trim() || '';
  const signCaption = weatherText
    ? `${weatherText} · 纸短情长`
    : '纸短情长 · 本地手账留念';
  ctx.fillStyle = '#A09082';
  ctx.font = `400 11.5px ${SANS_FONT}`;
  const [metaSignLine] = wrapCanvasText(ctx, signCaption, innerW - 190, 1);
  ctx.fillText(metaSignLine || signCaption, innerX, metaY + 52);

  // Right footer circular postmark stamp
  const topStamp =
    input.festival?.trim() ||
    input.solarTerm?.trim() ||
    input.lunarText?.trim() ||
    worldName;
  const bottomStamp = weatherText || input.weekdayCn?.trim() || '时光留念';
  drawPostmarkStamp(
    ctx,
    innerX + innerW - 58,
    footerTopY + 66,
    dateStr,
    topStamp,
    bottomStamp,
  );

  return canvasToPngBlob(canvas);
}

/**
 * Generate and immediately download a local warm-paper polaroid postcard PNG.
 * Returns the downloaded filename.
 */
export async function downloadPolaroidPostcard(
  input: PolaroidPostcardInput,
): Promise<string> {
  const blob = await renderPolaroidPostcardBlob(input);
  const filename = input.filename?.trim() || buildDefaultFilename(input);
  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
  return filename;
}
