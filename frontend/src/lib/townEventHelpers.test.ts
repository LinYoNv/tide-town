import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';
import {
  DEFAULT_STALE_TOWN_EVENT_MS,
  isStaleTownEventTs,
  normalizeScheduleDeepLink,
} from './townEventHelpers.ts';

const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    const resolvedSpecifier =
      specifier.startsWith('.') && !/\.[cm]?[jt]sx?$/.test(specifier)
        ? `${specifier}.ts`
        : specifier;
    return nextResolve(resolvedSpecifier, context);
  },
});
const { parseDeepLinkPath } = await import('./nativePush.ts');
hooks.deregister();

const NOW_MS = Date.parse('2026-12-12T12:00:00.000Z');

test('isStaleTownEventTs preserves current, recent, future, and untrustworthy event times', () => {
  assert.equal(DEFAULT_STALE_TOWN_EVENT_MS, 30 * 60 * 1000);
  assert.equal(isStaleTownEventTs('2026-12-12T12:00:00.000Z', NOW_MS), false);
  assert.equal(isStaleTownEventTs('2026-12-12T11:31:00.000Z', NOW_MS), false);
  assert.equal(isStaleTownEventTs('2026-12-12T12:01:00.000Z', NOW_MS), false);
  assert.equal(isStaleTownEventTs(undefined, NOW_MS), false);
  assert.equal(isStaleTownEventTs(null, NOW_MS), false);
  assert.equal(isStaleTownEventTs('not-a-timestamp', NOW_MS), false);
  assert.equal(isStaleTownEventTs('2026-02-30T10:00:00.000Z', NOW_MS), false);
});

test('isStaleTownEventTs rejects valid ISO and Unix timestamps older than the age threshold', () => {
  assert.equal(isStaleTownEventTs('2026-12-12T11:29:00.000Z', NOW_MS), true);
  assert.equal(isStaleTownEventTs(String((NOW_MS - 31 * 60 * 1000) / 1000), NOW_MS), true);
  assert.equal(isStaleTownEventTs(String(NOW_MS - 31 * 60 * 1000), NOW_MS), true);
});

test('normalizeScheduleDeepLink keeps only valid tab and safe single-segment char parameters', () => {
  assert.equal(normalizeScheduleDeepLink(''), '/schedule');
  assert.equal(normalizeScheduleDeepLink('?unknown=1&tab=backstage'), '/schedule?tab=backstage');
  assert.equal(
    normalizeScheduleDeepLink('?tab=diary&char=char_1&date=2026-12-12'),
    '/schedule?tab=diary&char=char_1',
  );
  assert.equal(normalizeScheduleDeepLink('?tab=invalid&char=..'), '/schedule');
  assert.equal(normalizeScheduleDeepLink('?tab=diary&char=%2E%2E'), '/schedule?tab=diary');
  assert.equal(normalizeScheduleDeepLink('?tab=diary&char=a%2Fb'), '/schedule?tab=diary');
  assert.equal(normalizeScheduleDeepLink('?tab=diary&char=a%5Cb'), '/schedule?tab=diary');
  assert.equal(normalizeScheduleDeepLink('?tab=diary&char=a%0Ab'), '/schedule?tab=diary');
  assert.equal(normalizeScheduleDeepLink('?tab=timeline&char=%20%20'), '/schedule?tab=timeline');
  assert.equal(
    normalizeScheduleDeepLink('?tab=diary&tab=backstage&char=char_1'),
    '/schedule?char=char_1',
  );
  assert.equal(normalizeScheduleDeepLink('?tab=diary&char=char_1&char=char_2'), '/schedule?tab=diary');
});

test('parseDeepLinkPath supports allowlisted schedule links and preserves legacy routes', () => {
  assert.equal(parseDeepLinkPath('/schedule'), '/schedule');
  assert.equal(parseDeepLinkPath('rptown://schedule'), '/schedule');
  assert.equal(parseDeepLinkPath('rptown://schedule?tab=backstage'), '/schedule?tab=backstage');
  assert.equal(parseDeepLinkPath('http://example.com/schedule?tab=timeline'), '/schedule?tab=timeline');
  assert.equal(
    parseDeepLinkPath('https://example.com/schedule?tab=diary&char=char_1'),
    '/schedule?tab=diary&char=char_1',
  );
  assert.equal(parseDeepLinkPath('/schedule?tab=invalid&other=secret'), '/schedule');
  assert.equal(parseDeepLinkPath('/schedule?tab=diary&char=..'), '/schedule?tab=diary');
  assert.equal(parseDeepLinkPath('/phone/char_1'), '/phone/char_1');
  assert.equal(parseDeepLinkPath('/phone/group'), '/phone/group');
  assert.equal(parseDeepLinkPath('/room/room_1'), '/room/room_1');
  assert.equal(parseDeepLinkPath('/keep-alive'), '/keep-alive');
});
