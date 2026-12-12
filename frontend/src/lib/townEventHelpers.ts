export const DEFAULT_STALE_TOWN_EVENT_MS = 30 * 60 * 1000;

const ISO_TIMESTAMP_RE = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/i;

/** Only suppress a toast when the frame has a trustworthy timestamp. */
export function isStaleTownEventTs(
  rawTs: unknown,
  nowMs = Date.now(),
  maxAgeMs = DEFAULT_STALE_TOWN_EVENT_MS,
): boolean {
  if (typeof rawTs !== 'string') return false;
  const ts = rawTs.trim();
  let eventMs: number;
  if (/^\d{10}(?:\d{3})?$/.test(ts)) {
    eventMs = Number(ts) * (ts.length === 10 ? 1000 : 1);
  } else {
    if (!ISO_TIMESTAMP_RE.test(ts)) return false;
    // Date.parse can roll an impossible date (e.g. February 30) into the next month.
    if (new Date(ts.slice(0, 10)).getUTCDate() !== Number(ts.slice(8, 10))) return false;
    eventMs = Date.parse(ts);
  }
  return Number.isFinite(eventMs) && eventMs < nowMs - maxAgeMs;
}

/** Rebuild the query from decoded, allowed values rather than forwarding arbitrary input. */
export function normalizeScheduleDeepLink(rawSearch: string): string {
  const params = new URLSearchParams(rawSearch);
  const query = new URLSearchParams();
  const tabs = params.getAll('tab');
  const tab = tabs.length === 1 ? tabs[0] : null;
  if (tab === 'timeline' || tab === 'backstage' || tab === 'diary') {
    query.set('tab', tab);
  }
  const chars = params.getAll('char');
  const char = chars.length === 1 ? chars[0].trim() : '';
  if (char && char !== '.' && char !== '..' && !/[/\\\p{Cc}]/u.test(char)) {
    query.set('char', char);
  }
  return query.size ? `/schedule?${query}` : '/schedule';
}
