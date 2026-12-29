export const APP_WEB_VERSION = '1.4.0';

/**
 * Format a version string with a single leading `v` prefix (e.g. `'1.2.0'` or `'v1.2.0'` -> `'v1.2.0'`).
 * Falls back to `fallback` (defaulting to `APP_WEB_VERSION`) when the input is blank.
 */
export function formatAppVersion(
  version?: string | null,
  fallback: string = APP_WEB_VERSION,
): string {
  const clean = typeof version === 'string' ? version.trim().replace(/^v+/i, '').trim() : '';
  if (clean) return `v${clean}`;
  const cleanFallback =
    typeof fallback === 'string' ? fallback.trim().replace(/^v+/i, '').trim() : '';
  return cleanFallback ? `v${cleanFallback}` : '';
}
