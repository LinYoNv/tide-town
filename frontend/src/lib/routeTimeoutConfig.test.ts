import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S,
  MAX_FIRST_TOKEN_TIMEOUT_S,
  MIN_FIRST_TOKEN_TIMEOUT_S,
  applyFirstTokenTimeoutToParams,
  isFirstTokenTimeoutDirty,
  readFirstTokenTimeoutInput,
  validateFirstTokenTimeoutInput,
} from './routeTimeoutConfig.ts';

test('timeout constants match expected defaults and bounds', () => {
  assert.equal(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S, 30);
  assert.equal(MIN_FIRST_TOKEN_TIMEOUT_S, 5);
  assert.equal(MAX_FIRST_TOKEN_TIMEOUT_S, 300);
});

test('readFirstTokenTimeoutInput handles missing, nullish, zero, numeric, and malformed params', () => {
  assert.equal(readFirstTokenTimeoutInput(undefined), '30');
  assert.equal(readFirstTokenTimeoutInput(null), '30');
  assert.equal(readFirstTokenTimeoutInput({}), '30');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: null }), '30');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: undefined }), '30');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: 0 }), '0');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: 45 }), '45');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: 12.5 }), '12.5');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: '45' }), '45');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: '0' }), '0');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: Number.NaN }), '30');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: Number.POSITIVE_INFINITY }), '30');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: -5 }), '30');
  assert.equal(readFirstTokenTimeoutInput({ first_token_timeout_s: 'bad' }), '30');
});

test('validateFirstTokenTimeoutInput accepts blank reset, 0 disable, and 5..300 seconds', () => {
  assert.deepEqual(validateFirstTokenTimeoutInput(''), { ok: true, value: undefined });
  assert.deepEqual(validateFirstTokenTimeoutInput('   '), { ok: true, value: undefined });
  assert.deepEqual(validateFirstTokenTimeoutInput('0'), { ok: true, value: 0 });
  assert.deepEqual(validateFirstTokenTimeoutInput(' 0 '), { ok: true, value: 0 });
  assert.deepEqual(validateFirstTokenTimeoutInput('5'), { ok: true, value: 5 });
  assert.deepEqual(validateFirstTokenTimeoutInput('30'), { ok: true, value: 30 });
  assert.deepEqual(validateFirstTokenTimeoutInput('300'), { ok: true, value: 300 });
  assert.deepEqual(validateFirstTokenTimeoutInput('12.5'), { ok: true, value: 12.5 });
  assert.deepEqual(validateFirstTokenTimeoutInput('12.34'), { ok: true, value: 12.3 });
});

test('validateFirstTokenTimeoutInput rejects out-of-range and non-numeric inputs', () => {
  const outOfRangeCases = ['-1', '4', '4.9', '300.1', '301'];
  for (const input of outOfRangeCases) {
    const res = validateFirstTokenTimeoutInput(input);
    assert.equal(res.ok, false, `expected ${JSON.stringify(input)} to fail range validation`);
    if (!res.ok) {
      assert.equal(res.error, '首字生成超时需为 0（关闭）或 5~300 秒之间');
    }
  }

  const nonNumericCases = ['abc', 'Infinity', '-Infinity', 'NaN', '12s'];
  for (const input of nonNumericCases) {
    const res = validateFirstTokenTimeoutInput(input);
    assert.equal(res.ok, false, `expected ${JSON.stringify(input)} to fail numeric validation`);
    if (!res.ok) {
      assert.equal(res.error, '首字生成超时请输入数字（0 表示关闭，或 5~300 秒）');
    }
  }
});

test('applyFirstTokenTimeoutToParams preserves sibling keys and never mutates input', () => {
  const original: Record<string, unknown> = {
    gemini_disable_safety: true,
    custom_flag: 'keep',
    first_token_timeout_s: 60,
  };
  const snapshot = { ...original };

  const updated = applyFirstTokenTimeoutToParams(original, 45);
  assert.deepEqual(updated, {
    gemini_disable_safety: true,
    custom_flag: 'keep',
    first_token_timeout_s: 45,
  });
  assert.notEqual(updated, original);
  assert.deepEqual(original, snapshot);

  const disabled = applyFirstTokenTimeoutToParams(original, 0);
  assert.deepEqual(disabled, {
    gemini_disable_safety: true,
    custom_flag: 'keep',
    first_token_timeout_s: 0,
  });
  assert.deepEqual(original, snapshot);

  const cleared = applyFirstTokenTimeoutToParams(original, undefined);
  assert.deepEqual(cleared, {
    gemini_disable_safety: true,
    custom_flag: 'keep',
  });
  assert.equal('first_token_timeout_s' in cleared, false);
  assert.deepEqual(original, snapshot);

  assert.deepEqual(applyFirstTokenTimeoutToParams(undefined, 30), { first_token_timeout_s: 30 });
  assert.deepEqual(applyFirstTokenTimeoutToParams(null, undefined), {});
});

test('isFirstTokenTimeoutDirty detects real changes without false positives on default load', () => {
  assert.equal(isFirstTokenTimeoutDirty({}, '30'), false);
  assert.equal(isFirstTokenTimeoutDirty(undefined, '30'), false);
  assert.equal(isFirstTokenTimeoutDirty({}, ''), false);
  assert.equal(isFirstTokenTimeoutDirty({ first_token_timeout_s: 30 }, '30'), false);
  assert.equal(isFirstTokenTimeoutDirty({ first_token_timeout_s: 45 }, '45'), false);
  assert.equal(isFirstTokenTimeoutDirty({ first_token_timeout_s: 0 }, '0'), false);

  assert.equal(isFirstTokenTimeoutDirty({}, '45'), true);
  assert.equal(isFirstTokenTimeoutDirty({}, '0'), true);
  assert.equal(isFirstTokenTimeoutDirty({ first_token_timeout_s: 45 }, '30'), true);
  assert.equal(isFirstTokenTimeoutDirty({ first_token_timeout_s: 45 }, ''), true);
  assert.equal(isFirstTokenTimeoutDirty({ first_token_timeout_s: 0 }, ''), true);
  assert.equal(isFirstTokenTimeoutDirty({}, '4'), true);
  assert.equal(isFirstTokenTimeoutDirty({}, 'abc'), true);
  assert.equal(isFirstTokenTimeoutDirty({}, '', true), true);
});
