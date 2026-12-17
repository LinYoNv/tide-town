/**
 * Pure search snippet centering & match segmentation helper shared by
 * PhoneListPage (global search) and ChatRoomPage (in-room search).
 */

export interface HighlightedSnippetParts {
  prefix: string;
  before: string;
  match: string;
  after: string;
  suffix: string;
}

export function buildHighlightedSnippetParts(
  text: string,
  query: string,
  options?: { beforeChars?: number; afterChars?: number; fallbackMaxChars?: number },
): HighlightedSnippetParts {
  const cleanText = String(text ?? '').replace(/\s+/g, ' ').trim();
  const q = String(query ?? '').trim();
  const fallbackMax = options?.fallbackMaxChars ?? 140;
  if (!q) {
    return {
      prefix: '',
      before: cleanText,
      match: '',
      after: '',
      suffix: '',
    };
  }
  const lowerText = cleanText.toLowerCase();
  const lowerQ = q.toLowerCase();
  const idx = lowerText.indexOf(lowerQ);
  if (idx < 0) {
    const truncated = cleanText.length > fallbackMax ? cleanText.slice(0, fallbackMax) : cleanText;
    return {
      prefix: '',
      before: truncated,
      match: '',
      after: '',
      suffix: cleanText.length > fallbackMax ? '…' : '',
    };
  }

  const beforeChars = options?.beforeChars ?? 32;
  const afterChars = options?.afterChars ?? 72;
  const start = Math.max(0, idx - beforeChars);
  const end = Math.min(cleanText.length, idx + q.length + afterChars);
  return {
    prefix: start > 0 ? '…' : '',
    before: cleanText.slice(start, idx),
    match: cleanText.slice(idx, idx + q.length),
    after: cleanText.slice(idx + q.length, end),
    suffix: end < cleanText.length ? '…' : '',
  };
}
