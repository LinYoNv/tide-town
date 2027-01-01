import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import test from 'node:test';
import { splitLegacyOutfit } from '../splitLegacyOutfit.ts';

const cases = [
  ['白衬衫和蓝色牛仔裤', ['top', 'bottom']],
  ['黑色连衣裙配白色运动鞋', ['one_piece', 'footwear']],
  ['白衬衫配黑色外套', ['top', 'outerwear']],
  ['白色针织衫与浅蓝牛仔裤以及运动鞋', ['top', 'bottom', 'footwear']],
  ['white shirt and blue jeans', ['top', 'bottom']],
  ['raincoat, sneakers', ['outerwear', 'footwear']],
  ['无外套，白衬衫，牛仔裤', ['top', 'bottom']],
  ['无袖连衣裙 / no jacket', ['one_piece']],
] as const;
for (const [text, slots] of cases) {
  test(`splitLegacyOutfit: ${text}`, () => {
    assert.deepEqual(splitLegacyOutfit(text, '').map(p => p.slot), slots);
  });
}

test('specific phrases outrank broad garment matches', () => {
  for (const [slot, phrases] of Object.entries({
    top: ['dress shirt', '正装衬衫', '礼服衬衫'],
    socks: ['黑丝连裤袜', '裤袜', '丝袜', '打底袜', 'pantyhose', 'tights'],
    outerwear: ['raincoat', 'windbreaker', 'trench', 'puffer', 'overcoat', '卫衣外套'],
  })) {
    for (const phrase of phrases) assert.deepEqual(splitLegacyOutfit(phrase, '').map(p => p.slot), [slot], phrase);
  }
});

test('English connectors respect word boundaries and hyphens', () => {
  const pieces = splitLegacyOutfit('2-piece T-shirt with blue jeans / white sneakers', '');
  assert.deepEqual(pieces.map(p => p.description), ['2-piece T-shirt', 'blue jeans', 'white sneakers']);
});

test('tags enrich matching pieces without replacing text or conflicting with separates', () => {
  const pieces = splitLegacyOutfit('白衬衫和蓝色牛仔裤', 'dress, hoodie, white shirt, black shirt, skirt, blue jeans');
  assert.deepEqual(pieces.map(p => [p.slot, p.name, p.description, p.visual_tags]), [
    ['top', '白衬衫', '白衬衫', 'white shirt'],
    ['bottom', '蓝色牛仔裤', '蓝色牛仔裤', 'blue jeans'],
  ]);
  assert.deepEqual(splitLegacyOutfit('连衣裙', 'shirt, jeans, sneakers').map(p => p.slot), ['one_piece', 'footwear']);
});

test('keep descriptions over 100 characters when they fit; budget the whole outfit by code point', () => {
  const shirt = '白色针织衫' + '绣有细小花纹'.repeat(21);
  const [single] = splitLegacyOutfit(shirt, '');
  assert.equal(single.name, '白色针织衫');
  assert.equal(single.description, shirt);
  const pieces = splitLegacyOutfit(`${shirt}，${'浅蓝色水洗'.repeat(45)}牛仔裤，白色运动鞋，风衣${'🌧'.repeat(160)}`, '');
  assert.deepEqual(pieces.map(p => p.slot), ['top', 'bottom', 'footwear', 'outerwear']);
  assert.equal(pieces[2].description, '白色运动鞋');
  const combined = pieces.map(p => `${p.name}：${p.description}`).join('； ');
  assert.ok(Array.from(combined).length <= 300);
  assert.doesNotMatch(combined, /[\uD800-\uDFFF]/u);
  for (const p of pieces) assert.ok(p.description && Array.from(p.name).length <= 16);
});

const updater = readFileSync(new URL('../appUpdater.ts', import.meta.url), 'utf8');
const card = readFileSync(new URL('../../components/AppUpdateCard.tsx', import.meta.url), 'utf8');
test('OTA compares the active bundle ID before falling back to the entry script', () => {
  assert.match(updater, /nativeInfo\.activeWebBundleId\s*\? latestWeb\.bundle_id !== nativeInfo\.activeWebBundleId\s*: latestWeb\.entry_script !== currentEntryScript/);
});

test('malformed release responses reject; partial failures warn instead of claiming no updates', () => {
  for (const name of ['fetchLatestAndroidRelease', 'fetchLatestWebBundle']) {
    const start = updater.indexOf(`export async function ${name}(`);
    const body = updater.slice(start, updater.indexOf('\n}', start));
    assert.match(body, /if \(!data \|\| typeof data\.available !== 'boolean'\) throw new Error\(.+\);\s*if \(!data\.available\) return \{ available: false, latest: null \}/);
  }
  assert.match(updater, /checkWarning: \[\s*androidSettled\.status === 'rejected' && '安装包检查失败',\s*webSettled\.status === 'rejected' && '界面热更新检查失败'/);
  assert.match(card, /setCheckError\(next\.checkWarning \?\? null\)/);
  assert.match(card, /manual && \(!next\.checkWarning \|\| next\.hasUpdate\)/);
});

test('updater rejects fractional Android and web version codes', async () => {
  // Load the real normalizers without the browser-only API dependency.
  const source = updater.replace(/^import .* from '\.\/api';/m, '') + '\nexport { normalizeReleaseInfo };';
  const { normalizeReleaseInfo, normalizeWebBundleInfo } = await import(
    `data:text/javascript,${encodeURIComponent(stripTypeScriptTypes(source))}`
  );
  const sha256 = 'a'.repeat(64);
  const apk = { version_name: '1.0', sha256, version_code: 1 };
  const web = { bundle_id: 'web-1', entry_script: 'index-abc.js', sha256, min_native_version_code: 1 };
  assert.equal(normalizeReleaseInfo(apk)?.version_code, 1);
  assert.equal(normalizeWebBundleInfo(web)?.min_native_version_code, 1);
  for (const code of [0.5, 1.5]) {
    assert.equal(normalizeReleaseInfo({ ...apk, version_code: code }), null);
    assert.equal(normalizeWebBundleInfo({ ...web, min_native_version_code: code }), null);
  }
});
