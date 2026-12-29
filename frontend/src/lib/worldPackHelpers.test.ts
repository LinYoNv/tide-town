import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ALLOWED_ROOM_ROLES,
  ALLOWED_THEME_KEYS,
  RECOMMENDED_WORLD_PROMPT_CHARS,
  WORLD_PACK_FORMAT,
  WORLD_PACK_SCHEMA_VERSION,
  buildExternalAgentPromptTemplate,
  clampMapCoord,
  createStarterWorldPack,
  downloadBlobFile,
  isImageGenConfigReady,
  sanitizeWorldSlug,
  summarizeWorldPack,
  validateWorldPackClient,
} from './worldPackHelpers.ts';

test('clampMapCoord clamps out-of-range values, rounds to 1 decimal, and handles invalid inputs', () => {
  assert.equal(clampMapCoord(50), 50);
  assert.equal(clampMapCoord(-12), 0);
  assert.equal(clampMapCoord(145.8), 100);
  assert.equal(clampMapCoord(33.456), 33.5);
  assert.equal(clampMapCoord('72.24'), 72.2);
  assert.equal(clampMapCoord(4, 6, 94), 6);
  assert.equal(clampMapCoord(98, 6, 94), 94);
  assert.equal(clampMapCoord(Number.NaN, 6, 94, 48), 48);
  assert.equal(clampMapCoord(null, 0, 100, 50), 50);
  assert.equal(clampMapCoord(undefined, 10, 90, 5), 10);
});

test('sanitizeWorldSlug produces safe ASCII slugs, collapses consecutive underscores, and rejects reserved tide_town', () => {
  assert.equal(sanitizeWorldSlug('Astral Academy!'), 'astral_academy');
  assert.equal(sanitizeWorldSlug('  my-world.01  '), 'my-world_01');
  assert.equal(sanitizeWorldSlug('cyber__neon___city'), 'cyber_neon_city');
  assert.equal(sanitizeWorldSlug('starry   __  academy'), 'starry_academy');
  assert.equal(sanitizeWorldSlug('潮汐学院', 'fallback__world'), 'fallback_world');
  assert.equal(sanitizeWorldSlug('潮汐学院', 'fallback_world'), 'fallback_world');
  assert.notEqual(sanitizeWorldSlug('tide_town', 'custom'), 'tide_town');
  assert.match(sanitizeWorldSlug('tide_town', 'custom'), /^[a-z0-9][a-z0-9_-]*$/);
  assert.ok(!sanitizeWorldSlug('a__b___c').includes('__'));
});

test('validateWorldPackClient rejects world.id containing double underscores "__"', () => {
  const pack = createStarterWorldPack({ id: 'cyber_city', name: '赛博港城' });
  pack.world.id = 'cyber__city';
  const res = validateWorldPackClient(pack);
  assert.equal(res.valid, false);
  const widErr = res.errors.find((e) => e.path === 'world.id');
  assert.ok(widErr, 'Expected world.id validation error');
  assert.ok(widErr.message.includes('__'), `Expected error mentioning "__", got: ${widErr.message}`);
});

test('createStarterWorldPack generates a 100% valid starter world-pack v1 with required roles', () => {
  const pack = createStarterWorldPack({
    id: 'astral_haven',
    name: '星语庄园',
    badgeChar: '星',
    themeKey: 'starry_academy',
    worldPrompt: '一座安静温暖的星语庄园，大家住在主居所里，白天去中心广场散步。',
  });

  assert.equal(pack.format, WORLD_PACK_FORMAT);
  assert.equal(pack.schema_version, WORLD_PACK_SCHEMA_VERSION);
  assert.equal(pack.world.id, 'astral_haven');
  assert.equal(pack.world.theme_key, 'starry_academy');
  assert.equal(pack.world.home_place_id, 'home_residence');
  assert.equal(pack.world.default_spawn_room_id, 'home_living');
  assert.equal(pack.world.user_bedroom_room_id, 'home_user_bedroom');
  assert.equal(pack.places.length, 2);

  const roles = pack.places.flatMap((p) => p.rooms.map((r) => r.room_role));
  assert.ok(roles.includes('living'));
  assert.ok(roles.includes('user_bedroom'));
  assert.ok(roles.filter((r) => r === 'char_bedroom').length >= 2);
  assert.ok(roles.includes('public'));

  const validation = validateWorldPackClient(pack);
  assert.equal(validation.valid, true, JSON.stringify(validation.errors));
  assert.equal(validation.errors.length, 0);
  assert.ok(validation.parsed !== null);
  assert.equal(validation.summary?.places, 2);
  assert.equal(validation.summary?.floors, 3);
  assert.equal(validation.summary?.rooms, 5);
  assert.equal(validation.summary?.enabledRooms, 5);
  assert.equal(validation.summary?.worldbookEntries, 1);
  assert.ok((validation.summary?.promptCount ?? 0) >= 8);
});

test('validateWorldPackClient catches malformed JSON, bad schema, invalid enums, coords, and dangling pointers', () => {
  const badJson = validateWorldPackClient('{not-json');
  assert.equal(badJson.valid, false);
  assert.equal(badJson.errors[0]?.path, '$');

  const emptyStr = validateWorldPackClient('   ');
  assert.equal(emptyStr.valid, false);
  assert.equal(emptyStr.errors[0]?.path, '$');

  const broken = {
    format: 'wrong-format',
    schema_version: '1',
    world: {
      id: 'tide_town',
      name: '',
      theme_key: 'neon_unknown',
      world_prompt: 'a'.repeat(RECOMMENDED_WORLD_PROMPT_CHARS + 50),
      home_place_id: 'missing_place',
      default_spawn_room_id: 'missing_room',
      user_bedroom_room_id: 'missing_user_bed',
    },
    places: [
      {
        id: 'dup_place',
        name: '一处场所',
        map_x: 150,
        map_y: -5,
        floors: [{ id: '1f', name: '一楼' }],
        rooms: [
          {
            id: 'room_1',
            name: '房间一',
            floor_id: '9f',
            room_role: 'not_a_role',
            room_x: 200,
            room_y: 50,
          },
          {
            id: 'room_1',
            name: '重复房间',
            floor_id: '1f',
          },
        ],
      },
      {
        id: 'dup_place',
        name: '重复场所',
        rooms: [],
      },
    ],
  };

  const res = validateWorldPackClient(broken);
  assert.equal(res.valid, false);
  const paths = new Set(res.errors.map((e) => e.path));
  assert.ok(paths.has('format'));
  assert.ok(paths.has('schema_version'));
  assert.ok(paths.has('world.id'));
  assert.ok(paths.has('world.name'));
  assert.ok(paths.has('world.theme_key'));
  assert.ok(paths.has('places[0].map_x'));
  assert.ok(paths.has('places[0].map_y'));
  assert.ok(paths.has('places[0].rooms[0].floor_id'));
  assert.ok(paths.has('places[0].rooms[0].room_role'));
  assert.ok(paths.has('places[0].rooms[0].room_x'));
  assert.ok(paths.has('places[0].rooms[1].id'));
  assert.ok(paths.has('places[1].id'));
  assert.ok(paths.has('world.home_place_id'));
  assert.ok(paths.has('world.default_spawn_room_id'));
  assert.ok(paths.has('world.user_bedroom_room_id'));
  assert.ok(res.warnings.some((w) => w.path === 'world.world_prompt'));
});

test('validateWorldPackClient accepts JSON string and optional top-level rooms[]', () => {
  const doc = {
    format: WORLD_PACK_FORMAT,
    schema_version: WORLD_PACK_SCHEMA_VERSION,
    world: {
      id: 'sky_harbor',
      name: '云港',
      theme_key: 'warm_paper',
      home_place_id: 'harbor_home',
      default_spawn_room_id: 'harbor_hall',
    },
    places: [
      {
        id: 'harbor_home',
        name: '云港小屋',
        map_x: 30,
        map_y: 40,
        floors: [{ id: '1f', name: '一楼' }],
        rooms: [],
      },
    ],
    rooms: [
      {
        id: 'harbor_hall',
        place_id: 'harbor_home',
        floor_id: '1f',
        name: '起居大厅',
        room_role: 'living',
        room_x: 45,
        room_y: 55,
      },
    ],
  };

  const res = validateWorldPackClient(JSON.stringify(doc));
  assert.equal(res.valid, true, JSON.stringify(res.errors));
  assert.equal(res.summary?.places, 1);
  assert.equal(res.summary?.rooms, 1);
  assert.equal(res.summary?.enabledRooms, 1);
});

test('summarizeWorldPack accurately counts assets, floors, rooms, and worldbook entries', () => {
  const pack = createStarterWorldPack({ id: 'asset_count_world', name: '计数测试' });
  pack.overview = {
    day_asset: 'assets/overview-day.png',
    night_asset: 'assets/overview-night.png',
    day_prompt: 'no humans, day',
    night_prompt: 'no humans, night',
  };
  pack.places[0].cover_asset = 'assets/home-cover.png';
  pack.places[0].floors![0].floorplan_asset = 'assets/home-1f.png';
  pack.places[0].rooms[0].bg_asset = 'assets/living.png';
  pack.places[0].rooms[1].enabled = false;

  const summary = summarizeWorldPack(pack);
  assert.equal(summary.worldId, 'asset_count_world');
  assert.equal(summary.places, 2);
  assert.equal(summary.enabledPlaces, 2);
  assert.equal(summary.floors, 3);
  assert.equal(summary.rooms, 5);
  assert.equal(summary.enabledRooms, 4);
  assert.equal(summary.assets, 5);
  assert.equal(summary.worldbookEntries, 1);
});

test('buildExternalAgentPromptTemplate has zero private addresses and includes schema/import endpoints & enums', () => {
  const defaultPrompt = buildExternalAgentPromptTemplate();
  assert.ok(defaultPrompt.includes('http://127.0.0.1:8410/api/worlds/schema'));
  assert.ok(defaultPrompt.includes('http://127.0.0.1:8410/api/worlds/import?dry_run=true'));
  assert.ok(defaultPrompt.includes('http://127.0.0.1:8410/api/worlds/import?activate=true'));
  assert.ok(defaultPrompt.includes('<YOUR_PASSWORD>'));
  assert.ok(defaultPrompt.includes('__'));
  for (const theme of ALLOWED_THEME_KEYS) {
    assert.ok(defaultPrompt.includes(theme), `Missing theme ${theme}`);
  }
  for (const role of ALLOWED_ROOM_ROLES) {
    assert.ok(defaultPrompt.includes(role), `Missing room_role ${role}`);
  }

  const customPrompt = buildExternalAgentPromptTemplate('https://town.example.com/');
  assert.ok(customPrompt.includes('https://town.example.com/api/worlds/schema'));
  assert.ok(!customPrompt.includes('https://town.example.com//api'));
});

test('isImageGenConfigReady and downloadBlobFile behave safely in Node environment', () => {
  assert.equal(isImageGenConfigReady(null), false);
  assert.equal(isImageGenConfigReady({ enabled: false, configured_backends: { nai_native: true } }), false);
  assert.equal(isImageGenConfigReady({ enabled: false, active_backend: 'moss_image', configured_backends: { moss_image: true } }), false);
  assert.equal(isImageGenConfigReady({ enabled: true, configured_backends: { nai_native: false, sta1n: false, gpt_image: false, moss_image: false } }), false);
  assert.equal(isImageGenConfigReady({ enabled: true, active_backend: 'nai_native', configured_backends: { nai_native: true } }), true);
  assert.equal(isImageGenConfigReady({ enabled: true, sta1n: { base_url: 'https://img.example.com', has_token: true } }), true);
  assert.equal(isImageGenConfigReady({ enabled: true, active_backend: 'moss_image', configured_backends: { moss_image: true } }), true);
  assert.equal(isImageGenConfigReady({ enabled: true, active_backend: 'nai_native', configured_backends: { nai_native: false, sta1n: false, gpt_image: false, moss_image: true } }), true);
  assert.equal(isImageGenConfigReady({ enabled: true, active_backend: 'moss_image', moss_image: { has_api_key: true } }), true);
  assert.equal(isImageGenConfigReady({ enabled: true, moss_image: { has_api_key: true } }), true);
  assert.equal(isImageGenConfigReady({ enabled: true, active_backend: 'moss_image', moss_image: { has_api_key: false } }), false);
  assert.equal(isImageGenConfigReady({ enabled: true, active_backend: 'moss_image', configured_backends: { moss_image: false }, moss_image: { has_api_key: true } }), false);

  // Must safely no-op outside browser DOM
  assert.doesNotThrow(() => {
    downloadBlobFile(new Blob(['{}'], { type: 'application/json' }), 'test.json');
  });
});
