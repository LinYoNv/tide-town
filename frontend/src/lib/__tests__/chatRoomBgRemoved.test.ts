import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { APP_WEB_VERSION } from '../appVersion.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');
const REPO_ROOT = path.resolve(FRONTEND_ROOT, '..');

const CHAT_ROOM_PAGE_PATH = path.join(FRONTEND_ROOT, 'src', 'pages', 'ChatRoomPage.tsx');
const README_PATH = path.join(REPO_ROOT, 'README.md');
const QQ_GROUP_QR_PATH = path.join(REPO_ROOT, 'docs', 'assets', 'qq-group-qr.jpg');

const QQ_GROUP_NUMBER = '1138364613';
const QQ_GROUP_QR_SRC = 'docs/assets/qq-group-qr.jpg';

test('ChatRoomPage.tsx fully removes the room ambience backdrop layer and its settings toggle', () => {
  const src = fs.readFileSync(CHAT_ROOM_PAGE_PATH, 'utf8');

  for (const removedToken of [
    'chat-room-bg-ambience',
    'chat-room-bg-toggle',
    'ROOM_BG_STORAGE_KEY',
    'TOD_AMBIENCE_TINT_CLS',
    'readStoredShowRoomBg',
    'showRoomBg',
    'showRoomAmbienceBackdrop',
    '房间氛围底纹',
  ]) {
    assert.ok(
      !src.includes(removedToken),
      `ChatRoomPage.tsx must no longer contain "${removedToken}"`,
    );
  }

  // The empty-state guidance card is not a chat background image and must stay intact.
  assert.ok(
    src.includes('data-testid="room-scene-empty-card"'),
    'ChatRoomPage.tsx must retain the empty-room guidance card',
  );
});

test('README.md documents the official QQ feedback group and links an existing QR image', () => {
  const readme = fs.readFileSync(README_PATH, 'utf8');

  assert.ok(
    readme.includes(QQ_GROUP_NUMBER),
    `README.md must mention the QQ group number ${QQ_GROUP_NUMBER}`,
  );
  assert.ok(
    readme.includes(QQ_GROUP_QR_SRC),
    `README.md must embed the QR image path ${QQ_GROUP_QR_SRC}`,
  );
  assert.ok(
    fs.existsSync(QQ_GROUP_QR_PATH),
    `QR image asset must exist at ${QQ_GROUP_QR_PATH}`,
  );
});

test('APP_WEB_VERSION is bumped to 1.6.2', () => {
  assert.equal(APP_WEB_VERSION, '1.6.2');
});
