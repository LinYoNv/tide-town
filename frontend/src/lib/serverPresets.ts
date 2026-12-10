export interface ServerPreset {
  id: string;
  label: string;
  url: string;
  desc?: string;
}

const HTTP_URL_RE = /^https?:\/\//i;

/**
 * Trim whitespace, strip trailing slashes, and validate that `raw` is a
 * well-formed `http://` or `https://` URL with a non-empty hostname.
 * Returns `null` for empty or invalid values.
 */
export function normalizeHttpUrl(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.trim().replace(/\/+$/, '');
  if (!cleaned || !HTTP_URL_RE.test(cleaned)) return null;
  try {
    const parsed = new URL(cleaned);
    if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !parsed.hostname) {
      return null;
    }
    return cleaned;
  } catch {
    return null;
  }
}

function makeUniquePresetId(rawId: unknown, fallbackIndex: number, usedIds: Set<string>): string {
  const base =
    typeof rawId === 'string' && rawId.trim()
      ? rawId.trim().replace(/[^a-zA-Z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') ||
        `preset-${fallbackIndex}`
      : `preset-${fallbackIndex}`;
  let candidate = base;
  let suffix = 2;
  while (usedIds.has(candidate)) {
    candidate = `${base}-${suffix}`;
    suffix += 1;
  }
  usedIds.add(candidate);
  return candidate;
}

/**
 * Parse and validate `VITE_DEFAULT_API_BASE`.
 * Trims whitespace, strips trailing slashes, and enforces `http://` or `https://`.
 * Invalid non-empty values log a warning and fall back to `''`.
 */
export function parseDefaultApiBase(raw: string | undefined | null): string {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed) return '';
  const normalized = normalizeHttpUrl(trimmed);
  if (!normalized) {
    console.warn(
      '[serverPresets] Ignoring invalid VITE_DEFAULT_API_BASE (must be a valid http(s):// URL):',
      raw,
    );
    return '';
  }
  return normalized;
}

/**
 * Parse and validate `VITE_SERVER_PRESETS`.
 * Supports:
 *   1. JSON array: `[{"id":"main","label":"主站","url":"https://town.example.com","desc":"HTTPS"}]`
 *   2. Shorthand:  `主站|https://town.example.com,内网|http://198.51.100.20:8411`
 *      (optional 3rd pipe segment for description: `主站|https://town.example.com|HTTPS 直连`)
 * Enforces `http(s)://`, strips trailing slashes, deduplicates by normalized URL,
 * and logs `console.warn` while skipping malformed entries.
 */
export function parseServerPresets(raw: string | undefined | null): ServerPreset[] {
  if (typeof raw !== 'string') return [];
  const trimmed = raw.trim();
  if (!trimmed) return [];

  const result: ServerPreset[] = [];
  const seenUrls = new Set<string>();
  const usedIds = new Set<string>();

  const pushEntry = (
    rawId: unknown,
    rawLabel: unknown,
    rawUrl: unknown,
    rawDesc: unknown,
    idx: number,
    sourceForLog: unknown,
  ) => {
    const label = typeof rawLabel === 'string' ? rawLabel.trim() : '';
    const url = normalizeHttpUrl(rawUrl);
    if (!label || !url) {
      console.warn('[serverPresets] Skipping invalid server preset entry:', sourceForLog);
      return;
    }
    if (seenUrls.has(url)) {
      return;
    }
    seenUrls.add(url);
    const id = makeUniquePresetId(rawId, idx + 1, usedIds);
    const desc = typeof rawDesc === 'string' && rawDesc.trim() ? rawDesc.trim() : undefined;
    result.push(desc ? { id, label, url, desc } : { id, label, url });
  };

  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      console.warn('[serverPresets] Failed to parse JSON VITE_SERVER_PRESETS:', err);
      return [];
    }
    if (!Array.isArray(parsed)) {
      console.warn('[serverPresets] Ignoring non-array JSON VITE_SERVER_PRESETS');
      return [];
    }
    parsed.forEach((item, idx) => {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        console.warn('[serverPresets] Skipping non-object server preset entry:', item);
        return;
      }
      const rec = item as Record<string, unknown>;
      pushEntry(rec.id, rec.label, rec.url, rec.desc, idx, item);
    });
    return result;
  }

  const segments = trimmed.split(',');
  segments.forEach((segment, idx) => {
    const entry = segment.trim();
    if (!entry) return;
    const parts = entry.split('|');
    if (parts.length < 2 || parts.length > 3) {
      console.warn('[serverPresets] Skipping malformed shorthand server preset entry:', entry);
      return;
    }
    pushEntry(undefined, parts[0], parts[1], parts[2], idx, entry);
  });

  return result;
}

const viteEnv = (import.meta as { env?: ImportMetaEnv }).env;

export const DEFAULT_NATIVE_API_BASE: string = parseDefaultApiBase(
  viteEnv?.VITE_DEFAULT_API_BASE,
);

export const SERVER_PRESETS: readonly ServerPreset[] = Object.freeze(
  parseServerPresets(viteEnv?.VITE_SERVER_PRESETS),
);
