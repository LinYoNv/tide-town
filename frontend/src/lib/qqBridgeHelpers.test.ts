import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_LOCAL_QQ_WS_URL,
  DEFAULT_QQ_BRIDGE_CONFIG,
  DEFAULT_QQ_WS_ENDPOINT_PATH,
  buildCanonicalQqBridgeSnapshot,
  buildNapcatDockerComposeExample,
  buildReverseWsUrls,
  classifyQqBridgeFieldMode,
  detectOwnerBotOverlap,
  formatQqBridgeRelativeTime,
  isValidQqId,
  parseOwnerQqWhitelist,
  pickMultiBotAccountForCharacter,
  upsertMultiBotAccountList,
  validateOptionalQqId,
  validateOwnerQqWhitelist,
  validateQqBridgeDraft,
  validateRequiredQqId,
} from './qqBridgeHelpers.ts';

test('isValidQqId validates 5-15 digit QQ/group numbers without leading zeros', () => {
  assert.equal(isValidQqId('10000'), true);
  assert.equal(isValidQqId(' 10001 '), true);
  assert.equal(isValidQqId('123456789012345'), true); // 15 digits

  assert.equal(isValidQqId(''), false);
  assert.equal(isValidQqId('   '), false);
  assert.equal(isValidQqId('1234'), false); // 4 digits (too short)
  assert.equal(isValidQqId('1234567890123456'), false); // 16 digits (too long)
  assert.equal(isValidQqId('012345'), false); // leading 0
  assert.equal(isValidQqId('12345a'), false); // non-digit
  assert.equal(isValidQqId('-10001'), false);
  assert.equal(isValidQqId('10001.5'), false);
});

test('validateOptionalQqId and validateRequiredQqId return clear Chinese messages', () => {
  assert.equal(validateOptionalQqId('', '主小号 QQ 号'), null);
  assert.equal(validateOptionalQqId('   ', '主小号 QQ 号'), null);
  assert.equal(validateOptionalQqId('20001', '主小号 QQ 号'), null);
  assert.match(validateOptionalQqId('0123', '主小号 QQ 号') ?? '', /5–15 位纯数字/);

  assert.match(validateRequiredQqId('', '目标 QQ 号') ?? '', /请填写目标 QQ 号/);
  assert.equal(validateRequiredQqId('10001', '目标 QQ 号'), null);
  assert.match(validateRequiredQqId('abc', '目标 QQ 号') ?? '', /格式有误/);
});

test('parseOwnerQqWhitelist handles multiline, mixed punctuation, dedupe, and invalid tokens', () => {
  const parsed = parseOwnerQqWhitelist(
    '10001, 10002，10001\n10003; 01234；bad_qq 10002\t10004',
  );
  assert.deepEqual(parsed.validIds, ['10001', '10002', '10003', '10004']);
  assert.deepEqual(parsed.invalidTokens, ['01234', 'bad_qq']);
  assert.equal(parsed.duplicatesRemoved, 2);

  const empty = parseOwnerQqWhitelist('  \n , ； ');
  assert.deepEqual(empty.validIds, []);
  assert.deepEqual(empty.invalidTokens, []);
  assert.equal(empty.duplicatesRemoved, 0);
});

test('validateOwnerQqWhitelist enforces required-when-enabled and rejects invalid entries', () => {
  assert.equal(validateOwnerQqWhitelist('', { required: false }), null);
  assert.match(validateOwnerQqWhitelist('', { required: true }) ?? '', /至少填写 1 个主人 QQ 号/);
  assert.equal(validateOwnerQqWhitelist('10001\n10002', { required: true }), null);
  assert.match(
    validateOwnerQqWhitelist('10001, 09999', { required: false }) ?? '',
    /09999/,
  );
});

test('validateQqBridgeDraft catches single-bot group collisions and family group conflict', () => {
  const nameMap = { char_a: '角色甲', char_b: '角色乙', char_c: '角色丙' };

  // Collision with family group + duplicate DM group across two characters
  const res = validateQqBridgeDraft({
    enabled: true,
    mode: 'single_bot',
    ownerWhitelistText: '10001',
    single_bot_qq: '20001',
    single_group_id: '90001',
    single_dm_group_map: {
      char_a: '90001', // collides with single_group_id
      char_b: '90002',
      char_c: '90002', // collides with char_b
    },
    multi_group_id: '',
    multi_fallback_bot_qq: '',
    multi_bot_accounts: [],
    characterNameById: nameMap,
  });

  assert.ok(res.fieldErrors['single_dm_group:char_a']);
  assert.match(res.fieldErrors['single_dm_group:char_a'], /小镇全员家庭群号/);
  assert.match(res.fieldErrors['single_group_id'] ?? '', /角色甲/);
  assert.ok(res.fieldErrors['single_dm_group:char_b']);
  assert.ok(res.fieldErrors['single_dm_group:char_c']);
  assert.match(res.fieldErrors['single_dm_group:char_c'], /角色乙/);
  assert.equal(res.firstErrorMode, 'single_bot');

  // Clean single-bot configuration passes with zero errors
  const clean = validateQqBridgeDraft({
    enabled: true,
    mode: 'single_bot',
    ownerWhitelistText: '10001\n10002',
    single_bot_qq: '20001',
    single_group_id: '90001',
    single_dm_group_map: {
      char_a: '90002',
      char_b: '90003',
    },
    multi_group_id: '',
    multi_fallback_bot_qq: '',
    multi_bot_accounts: [],
    characterNameById: nameMap,
  });
  assert.deepEqual(clean.fieldErrors, {});
  assert.equal(clean.firstErrorField, null);
  assert.equal(clean.firstErrorMode, null);
});

test('validateQqBridgeDraft catches multi-bot missing QQ when enabled and duplicate enabled bot QQ', () => {
  const nameMap = { char_a: '角色甲', char_b: '角色乙', char_c: '角色丙' };

  const res = validateQqBridgeDraft({
    enabled: true,
    mode: 'multi_bot',
    ownerWhitelistText: '10001',
    single_bot_qq: '',
    single_group_id: '',
    single_dm_group_map: {},
    multi_group_id: '90099',
    multi_fallback_bot_qq: '20099',
    multi_bot_accounts: [
      { character_id: 'char_a', bot_qq: '', enabled: true },
      { character_id: 'char_b', bot_qq: '20002', enabled: true },
      { character_id: 'char_c', bot_qq: '20002', enabled: true },
    ],
    characterNameById: nameMap,
  });

  assert.match(res.fieldErrors['multi_bot:char_a'] ?? '', /填写对应的 QQ 号/);
  assert.match(res.fieldErrors['multi_bot:char_b'] ?? '', /冲突/);
  assert.match(res.fieldErrors['multi_bot:char_c'] ?? '', /角色乙/);
  assert.equal(res.firstErrorField, 'multi_bot:char_a');
  assert.equal(res.firstErrorMode, 'multi_bot');

  // Disabled duplicate row should NOT trigger enabled-duplicate collision
  const okWithDisabled = validateQqBridgeDraft({
    enabled: true,
    mode: 'multi_bot',
    ownerWhitelistText: '10001',
    single_bot_qq: '',
    single_group_id: '',
    single_dm_group_map: {},
    multi_group_id: '90099',
    multi_fallback_bot_qq: '20099',
    multi_bot_accounts: [
      { character_id: 'char_b', bot_qq: '20002', enabled: true },
      { character_id: 'char_c', bot_qq: '20002', enabled: false },
    ],
    characterNameById: nameMap,
  });
  assert.deepEqual(okWithDisabled.fieldErrors, {});
  assert.equal(okWithDisabled.firstErrorField, null);
});

test('validateQqBridgeDraft prioritizes active mode error and flags inactive mode errors cleanly', () => {
  const res = validateQqBridgeDraft({
    enabled: false,
    mode: 'multi_bot',
    ownerWhitelistText: '',
    single_bot_qq: 'invalid-qq',
    single_group_id: '',
    single_dm_group_map: {},
    multi_group_id: '',
    multi_fallback_bot_qq: '',
    multi_bot_accounts: [],
  });
  assert.equal(res.firstErrorField, 'single_bot_qq');
  assert.equal(res.firstErrorMode, 'single_bot');
});

test('detectOwnerBotOverlap identifies owner QQ overlapping bot QQ without duplicates', () => {
  assert.deepEqual(detectOwnerBotOverlap(['10001', '10002'], ['20001', '10002', '10002']), [
    '10002',
  ]);
  assert.deepEqual(detectOwnerBotOverlap(['10001'], ['20001', '20002']), []);
});

test('buildReverseWsUrls derives ws/wss URLs from apiBaseUrl or locationOrigin accurately', () => {
  const fromHttps = buildReverseWsUrls({
    endpointPath: '/api/qq-bridge/onebot/ws',
    locationOrigin: 'https://town.example.com',
  });
  assert.equal(fromHttps.endpointPath, DEFAULT_QQ_WS_ENDPOINT_PATH);
  assert.equal(fromHttps.localUrl, DEFAULT_LOCAL_QQ_WS_URL);
  assert.equal(fromHttps.remoteUrl, 'wss://town.example.com/api/qq-bridge/onebot/ws');

  const fromHttpPort = buildReverseWsUrls({
    endpointPath: 'api/qq-bridge/onebot/ws',
    apiBaseUrl: 'http://198.51.100.20:8411/',
    locationOrigin: 'https://ignored.example.com',
  });
  assert.equal(fromHttpPort.remoteUrl, 'ws://198.51.100.20:8411/api/qq-bridge/onebot/ws');

  const withSubpath = buildReverseWsUrls({
    apiBaseUrl: 'https://town.example.com/rp-town///',
  });
  assert.equal(withSubpath.remoteUrl, 'wss://town.example.com/rp-town/api/qq-bridge/onebot/ws');

  const invalidOrigin = buildReverseWsUrls({
    apiBaseUrl: '',
    locationOrigin: 'capacitor://localhost',
  });
  assert.equal(invalidOrigin.remoteUrl, null);
  assert.equal(invalidOrigin.localUrl, DEFAULT_LOCAL_QQ_WS_URL);
});

test('buildNapcatDockerComposeExample produces sanitized template bound to 127.0.0.1', () => {
  const single = buildNapcatDockerComposeExample({
    wsUrl: 'ws://127.0.0.1:8410/api/qq-bridge/onebot/ws',
    mode: 'single_bot',
  });
  assert.match(single, /127\.0\.0\.1:6099:6099/);
  assert.match(single, /ws:\/\/127\.0\.0\.1:8410\/api\/qq-bridge\/onebot\/ws/);
  assert.match(single, /<在潮汐小镇本页生成的随机AccessToken>/);
  assert.equal(single.includes('napcat-char2'), false);

  const multi = buildNapcatDockerComposeExample({
    wsUrl: 'invalid url with spaces',
    mode: 'multi_bot',
  });
  assert.match(multi, /ws:\/\/127\.0\.0\.1:8410\/api\/qq-bridge\/onebot\/ws/);
  assert.match(multi, /napcat-char2/);
});

test('formatQqBridgeRelativeTime handles recent, older, empty, and invalid timestamps', () => {
  const now = Date.parse('2026-12-24T12:00:00Z');
  assert.equal(formatQqBridgeRelativeTime(null, now), '—');
  assert.equal(formatQqBridgeRelativeTime('', now), '—');
  assert.equal(formatQqBridgeRelativeTime('2026-12-24T11:59:55Z', now), '刚刚');
  assert.equal(formatQqBridgeRelativeTime('2026-12-24T11:59:20Z', now), '40 秒前');
  assert.equal(formatQqBridgeRelativeTime('2026-12-24T11:45:00Z', now), '15 分钟前');
  assert.equal(formatQqBridgeRelativeTime('2026-12-24T09:00:00Z', now), '3 小时前');
  assert.equal(formatQqBridgeRelativeTime('not-a-date', now), 'not-a-date');
});

test('buildCanonicalQqBridgeSnapshot is stable across key ordering and detects real changes', () => {
  const snapA = buildCanonicalQqBridgeSnapshot({
    config: {
      ...DEFAULT_QQ_BRIDGE_CONFIG,
      single_dm_group_map: { char_b: '90002', char_a: '90001' },
    },
    ownerWhitelistText: '10001, 10002',
    manualAccessToken: '',
    clearAccessToken: false,
  });
  const snapB = buildCanonicalQqBridgeSnapshot({
    config: {
      ...DEFAULT_QQ_BRIDGE_CONFIG,
      single_dm_group_map: { char_a: ' 90001 ', char_b: '90002', char_empty: '  ' },
    },
    ownerWhitelistText: '10001\n10002\n10001',
    manualAccessToken: '   ',
    clearAccessToken: false,
  });
  assert.equal(snapA, snapB);

  const snapChanged = buildCanonicalQqBridgeSnapshot({
    config: {
      ...DEFAULT_QQ_BRIDGE_CONFIG,
      single_dm_group_map: { char_a: '90001', char_b: '90002' },
    },
    ownerWhitelistText: '10001\n10002',
    manualAccessToken: 'new-token',
    clearAccessToken: false,
  });
  assert.notEqual(snapA, snapChanged);
});

test('pickMultiBotAccountForCharacter and upsertMultiBotAccountList prefer enabled row and deduplicate same character_id', () => {
  const legacy = [
    { character_id: 'char_a', bot_qq: '20001', enabled: false },
    { character_id: 'char_b', bot_qq: '20002', enabled: true },
    { character_id: 'char_a', bot_qq: '20003', enabled: true },
  ];

  assert.deepEqual(pickMultiBotAccountForCharacter(legacy, 'char_a'), {
    character_id: 'char_a',
    bot_qq: '20003',
    enabled: true,
  });
  assert.deepEqual(pickMultiBotAccountForCharacter(legacy, 'char_missing'), {
    character_id: 'char_missing',
    bot_qq: '',
    enabled: false,
  });

  // Editing char_a collapses duplicate rows into a single entry
  const updated = upsertMultiBotAccountList(legacy, 'char_a', { bot_qq: '20009' });
  assert.deepEqual(updated, [
    { character_id: 'char_a', bot_qq: '20009', enabled: true },
    { character_id: 'char_b', bot_qq: '20002', enabled: true },
  ]);

  // Filling QQ into an unconfigured row auto-enables it; clearing QQ auto-disables it
  const added = upsertMultiBotAccountList(updated, 'char_c', { bot_qq: '20010' });
  assert.deepEqual(added[2], { character_id: 'char_c', bot_qq: '20010', enabled: true });

  const cleared = upsertMultiBotAccountList(added, 'char_c', { bot_qq: '' });
  assert.deepEqual(cleared[2], { character_id: 'char_c', bot_qq: '', enabled: false });
});

test('classifyQqBridgeFieldMode classifies common, single_bot, and multi_bot fields accurately', () => {
  assert.equal(classifyQqBridgeFieldMode('owner_qq_ids'), null);
  assert.equal(classifyQqBridgeFieldMode('single_bot_qq'), 'single_bot');
  assert.equal(classifyQqBridgeFieldMode('single_group_id'), 'single_bot');
  assert.equal(classifyQqBridgeFieldMode('single_dm_group:char_a'), 'single_bot');
  assert.equal(classifyQqBridgeFieldMode('multi_group_id'), 'multi_bot');
  assert.equal(classifyQqBridgeFieldMode('multi_fallback_bot_qq'), 'multi_bot');
  assert.equal(classifyQqBridgeFieldMode('multi_bot:char_a'), 'multi_bot');
});
