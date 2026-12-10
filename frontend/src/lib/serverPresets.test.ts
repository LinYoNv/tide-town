import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_NATIVE_API_BASE,
  SERVER_PRESETS,
  normalizeHttpUrl,
  parseDefaultApiBase,
  parseServerPresets,
} from './serverPresets.ts';

function captureWarnings<T>(fn: () => T): { value: T; warnings: unknown[][] } {
  const warnings: unknown[][] = [];
  const origWarn = console.warn;
  console.warn = (...args: unknown[]) => {
    warnings.push(args);
  };
  try {
    return { value: fn(), warnings };
  } finally {
    console.warn = origWarn;
  }
}

test('default module exports are empty when Vite env vars are unset', () => {
  assert.equal(DEFAULT_NATIVE_API_BASE, '');
  assert.deepEqual(SERVER_PRESETS, []);
});

test('parseDefaultApiBase handles empty values, trims whitespace, and strips trailing slashes', () => {
  const { value: emptyResults, warnings } = captureWarnings(() => [
    parseDefaultApiBase(undefined),
    parseDefaultApiBase(null),
    parseDefaultApiBase(''),
    parseDefaultApiBase('   \t\n  '),
  ]);
  assert.deepEqual(emptyResults, ['', '', '', '']);
  assert.equal(warnings.length, 0);

  assert.equal(parseDefaultApiBase('https://town.example.com'), 'https://town.example.com');
  assert.equal(
    parseDefaultApiBase('  https://town.example.com///  '),
    'https://town.example.com',
  );
  assert.equal(
    parseDefaultApiBase('http://198.51.100.20:8411/'),
    'http://198.51.100.20:8411',
  );
  assert.equal(
    parseDefaultApiBase('https://town.example.com/subpath///'),
    'https://town.example.com/subpath',
  );
});

test('parseDefaultApiBase warns and falls back to empty string on invalid protocols or malformed URLs', () => {
  const invalids = [
    'ftp://town.example.com',
    'javascript:alert(1)',
    'ws://town.example.com',
    'town.example.com',
    'https://',
    'http://   ',
  ];
  for (const input of invalids) {
    const { value, warnings } = captureWarnings(() => parseDefaultApiBase(input));
    assert.equal(value, '', `Expected empty string for invalid input: ${input}`);
    assert.equal(warnings.length, 1, `Expected console.warn for invalid input: ${input}`);
  }
});

test('parseServerPresets handles empty values cleanly without warnings', () => {
  const { value, warnings } = captureWarnings(() => [
    parseServerPresets(undefined),
    parseServerPresets(null),
    parseServerPresets(''),
    parseServerPresets('   '),
  ]);
  assert.deepEqual(value, [[], [], [], []]);
  assert.equal(warnings.length, 0);
});

test('parseServerPresets parses JSON array, strips trailing slashes, deduplicates URLs, and skips invalid entries', () => {
  const payload = JSON.stringify([
    {
      id: 'primary',
      label: ' 主站 HTTPS ',
      url: ' https://town.example.com/// ',
      desc: ' 推荐公网入口 ',
    },
    {
      id: 'dup-primary',
      label: '重复地址',
      url: 'https://town.example.com',
    },
    {
      id: 'bad-proto',
      label: '非法协议',
      url: 'ftp://town.example.com',
    },
    {
      id: 'empty-label',
      label: '   ',
      url: 'https://backup.example.com',
    },
    'not-an-object',
    {
      label: '局域网直连',
      url: 'http://198.51.100.20:8411/',
    },
  ]);

  const { value, warnings } = captureWarnings(() => parseServerPresets(payload));
  assert.deepEqual(value, [
    {
      id: 'primary',
      label: '主站 HTTPS',
      url: 'https://town.example.com',
      desc: '推荐公网入口',
    },
    {
      id: 'preset-6',
      label: '局域网直连',
      url: 'http://198.51.100.20:8411',
    },
  ]);
  assert.equal(warnings.length, 3);
});

test('parseServerPresets warns and returns empty array on malformed or non-array JSON', () => {
  for (const raw of ['[{"label":"broken"', '{"label":"obj","url":"https://town.example.com"}']) {
    const { value, warnings } = captureWarnings(() => parseServerPresets(raw));
    assert.deepEqual(value, []);
    assert.equal(warnings.length, 1);
  }
});

test('parseServerPresets parses shorthand label|URL pairs with dedupe, slash cleanup, and invalid warnings', () => {
  const raw = [
    '主站|https://town.example.com///',
    '  内网 | http://198.51.100.20:8411/ | 低延迟直连 ',
    '主站重复|https://town.example.com/',
    '缺少分隔符',
    '非法协议|ws://town.example.com',
    '|https://no-label.example.com',
    '   ',
  ].join(',');

  const { value, warnings } = captureWarnings(() => parseServerPresets(raw));
  assert.deepEqual(value, [
    {
      id: 'preset-1',
      label: '主站',
      url: 'https://town.example.com',
    },
    {
      id: 'preset-2',
      label: '内网',
      url: 'http://198.51.100.20:8411',
      desc: '低延迟直连',
    },
  ]);
  assert.equal(warnings.length, 3);
});

test('normalizeHttpUrl accepts valid http(s) URLs and rejects empty or non-http protocols', () => {
  assert.equal(normalizeHttpUrl('https://town.example.com///'), 'https://town.example.com');
  assert.equal(
    normalizeHttpUrl('  http://198.51.100.20:8411/ '),
    'http://198.51.100.20:8411',
  );
  for (const invalid of [
    '',
    '   ',
    'town.example.com',
    'ftp://town.example.com',
    'ws://town.example.com',
    'javascript:alert(1)',
    'https://',
    'http://   ',
    null,
    undefined,
  ]) {
    assert.equal(normalizeHttpUrl(invalid), null, `Expected null for ${String(invalid)}`);
  }
});
