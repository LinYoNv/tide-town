export const DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S = 30;
export const MIN_FIRST_TOKEN_TIMEOUT_S = 5;
export const MAX_FIRST_TOKEN_TIMEOUT_S = 300;

export type FirstTokenTimeoutValidationResult =
  | { ok: true; value: number | undefined }
  | { ok: false; error: string };

const NON_NUMERIC_ERROR = '首字生成超时请输入数字（0 表示关闭，或 5~300 秒）';
const OUT_OF_RANGE_ERROR = '首字生成超时需为 0（关闭）或 5~300 秒之间';

/**
 * Read `first_token_timeout_s` from a route's `params` object for display in a controlled input.
 * Unset / nullish / malformed values default to `DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S` (`'30'`).
 */
export function readFirstTokenTimeoutInput(
  params?: Record<string, unknown> | null,
): string {
  const raw = params?.first_token_timeout_s;
  if (raw === undefined || raw === null) {
    return String(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S);
  }
  if (typeof raw === 'number') {
    if (Number.isFinite(raw) && raw >= 0) {
      return raw === 0 ? '0' : String(raw);
    }
    return String(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S);
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (trimmed !== '') {
      const parsed = Number(trimmed);
      if (Number.isFinite(parsed) && parsed >= 0) {
        return parsed === 0 ? '0' : String(parsed);
      }
    }
  }
  return String(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S);
}

/**
 * Validate raw input text for `first_token_timeout_s`.
 * - Empty/whitespace resets to backend default (`value: undefined`, omitting the key).
 * - `0` explicitly disables the first-token timeout (`value: 0`).
 * - `[5, 300]` is accepted and rounded to at most 1 decimal place.
 */
export function validateFirstTokenTimeoutInput(
  raw: string,
): FirstTokenTimeoutValidationResult {
  const trimmed = raw.trim();
  if (trimmed === '') {
    return { ok: true, value: undefined };
  }

  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) {
    return { ok: false, error: NON_NUMERIC_ERROR };
  }

  if (parsed === 0) {
    return { ok: true, value: 0 };
  }

  if (parsed < MIN_FIRST_TOKEN_TIMEOUT_S || parsed > MAX_FIRST_TOKEN_TIMEOUT_S) {
    return { ok: false, error: OUT_OF_RANGE_ERROR };
  }

  const normalized = Math.round(parsed * 10) / 10;
  return { ok: true, value: normalized };
}

/**
 * Return a shallow copy of `params` with `first_token_timeout_s` updated or removed,
 * preserving all sibling keys without mutating the input object.
 */
export function applyFirstTokenTimeoutToParams(
  params: Record<string, unknown> | undefined | null,
  value: number | undefined,
): Record<string, unknown> {
  const next: Record<string, unknown> = params ? { ...params } : {};
  if (value === undefined) {
    delete next.first_token_timeout_s;
  } else {
    next.first_token_timeout_s = value;
  }
  return next;
}

/**
 * Compare current draft input against saved route `params` to determine whether the
 * first-token timeout setting has unsaved changes.
 */
export function isFirstTokenTimeoutDirty(
  savedParams: Record<string, unknown> | undefined | null,
  rawInput: string,
  badInput = false,
): boolean {
  if (badInput) return true;

  const current = validateFirstTokenTimeoutInput(rawInput);
  if (!current.ok) return true;

  const saved = validateFirstTokenTimeoutInput(readFirstTokenTimeoutInput(savedParams));
  const savedEffective = saved.ok
    ? (saved.value ?? DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S)
    : DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S;
  const currentEffective = current.value ?? DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S;
  return currentEffective !== savedEffective;
}
