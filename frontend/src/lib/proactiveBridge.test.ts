import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import type { Character, TownPlace } from './types.ts';
import type { WsMessage } from './ws.ts';

// Allow Node's native --experimental-strip-types loader to resolve bundler-style extensionless
// relative TypeScript imports (e.g. `./ws`, `../stores/appStore`) inside real app modules.
registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (err) {
      if (
        (specifier.startsWith('./') || specifier.startsWith('../')) &&
        !specifier.endsWith('.ts') &&
        !specifier.endsWith('.tsx') &&
        !specifier.endsWith('.js') &&
        context.parentURL?.startsWith('file:')
      ) {
        const base = path.resolve(path.dirname(fileURLToPath(context.parentURL)), specifier);
        if (existsSync(`${base}.ts`)) {
          return nextResolve(`${specifier}.ts`, context);
        }
      }
      throw err;
    }
  },
});

const bridge = await import('./proactiveBridge.ts');
const { townWs } = await import('./ws.ts');
const { useAppStore } = await import('../stores/appStore.ts');

const {
  buildInPersonProactiveToast,
  extractInPersonProactiveMessage,
  extractProactivePushPayload,
  installGlobalProactivePushBridge,
  isTestOnlyProactivePush,
  isViewingInPersonRoom,
  registerActiveInPersonRoom,
  registerActivePhoneRoom,
  resolveInPersonRoomName,
} = bridge;

function makeCharacter(overrides: Partial<Character> & { id: string; name: string }): Character {
  return {
    aliases: [],
    avatar_url: null,
    short_bio: '',
    persona_text: '',
    room_id: 'home_living',
    room_name: '客厅',
    place_id: 'home',
    place_name: '主角的家',
    activity_text: '在看电视',
    same_room_as_user: false,
    enabled: true,
    ...overrides,
  };
}

function makePlace(id: string, name: string, rooms: Array<{ id: string; name: string }>): TownPlace {
  return {
    id,
    name,
    description: '',
    category: 'residential',
    rooms: rooms.map((r) => ({
      id: r.id,
      place_id: id,
      name: r.name,
      description: '',
      enabled: true,
    })),
  };
}

function withFakeWindowPathname<T>(pathname: string, fn: () => T): T {
  const g = globalThis as Record<string, unknown>;
  const hadWindow = 'window' in g;
  const prevWindow = g.window;
  g.window = {
    location: { pathname },
  };
  try {
    return fn();
  } finally {
    if (hadWindow) {
      g.window = prevWindow;
    } else {
      delete g.window;
    }
  }
}

function clearStoreToasts(): void {
  const state = useAppStore.getState();
  for (const toast of state.toasts) {
    state.dismissToast(toast.id);
  }
}

test('extractProactivePushPayload parses top-level and nested payloads and canonicalizes room_key', () => {
  assert.deepEqual(
    extractProactivePushPayload({
      character_id: 'char_linxi',
      character_name: '林汐',
      message_id: '42',
      record_id: 7,
      msg_id: 'push-42',
      intent: 'greeting',
      body: '  晚饭吃什么呀？  ',
    }),
    {
      character_id: 'char_linxi',
      character_name: '林汐',
      message_id: 42,
      record_id: 7,
      msg_id: 'push-42',
      room_key: 'phone:dm:char_linxi',
      intent: 'greeting',
      preview: '晚饭吃什么呀？',
    },
  );

  assert.deepEqual(
    extractProactivePushPayload({
      payload: {
        character_id: 'char_baitao',
        room_key: 'phone:group',
        message_id: 0,
        record_id: -1,
        content: '大家晚上见',
      },
    }),
    {
      character_id: 'char_baitao',
      character_name: undefined,
      message_id: null,
      record_id: null,
      msg_id: undefined,
      room_key: 'phone:group',
      intent: undefined,
      preview: '大家晚上见',
    },
  );

  assert.equal(extractProactivePushPayload({}), null);
});

test('isTestOnlyProactivePush matches only synthetic test_push without message_id', () => {
  assert.equal(
    isTestOnlyProactivePush({
      character_id: 'char_linxi',
      message_id: null,
      record_id: null,
      room_key: 'phone:dm:char_linxi',
      intent: 'test_push',
      preview: '测试通知',
    }),
    true,
  );
  assert.equal(
    isTestOnlyProactivePush({
      character_id: 'char_linxi',
      message_id: 12,
      record_id: null,
      room_key: 'phone:dm:char_linxi',
      intent: 'test_push',
      preview: '真实消息',
    }),
    false,
  );
  assert.equal(
    isTestOnlyProactivePush({
      character_id: 'char_linxi',
      message_id: null,
      record_id: null,
      room_key: 'phone:dm:char_linxi',
      intent: 'greeting',
      preview: '普通主动消息',
    }),
    false,
  );
});

test('extractInPersonProactiveMessage extracts greeting and tv_share payloads while rejecting phone, user, non-proactive, and recalled events', () => {
  // Valid in-person room encounter greeting (nested message shape)
  assert.deepEqual(
    extractInPersonProactiveMessage({
      type: 'message.new',
      payload: {
        room_key: 'room:home_living',
        message: {
          id: 108,
          channel: 'in_person',
          room_id: 'home_living',
          room_name: '客厅',
          sender_type: 'character',
          sender_id: 'char_linxi',
          sender_name: '林汐',
          is_proactive: true,
          content: '  刚好我也来客厅啦，坐下歇会儿？  ',
        },
      },
    }),
    {
      room_id: 'home_living',
      room_key: 'room:home_living',
      room_name: '客厅',
      character_id: 'char_linxi',
      character_name: '林汐',
      message_id: 108,
      content: '刚好我也来客厅啦，坐下歇会儿？',
      tv_share_title: undefined,
      tv_share_room_name: undefined,
      has_tv_share: false,
    },
  );

  // Valid in-person TV autonomous share (JSON string metadata_json + room_id fallback from tv_share)
  assert.deepEqual(
    extractInPersonProactiveMessage({
      type: 'message.new',
      channel: 'in_person',
      sender_type: 'character',
      character_id: 'char_baitao',
      character_name: '白桃',
      is_proactive: 1,
      message_id: '205',
      content: '刷到一个超治愈的猫猫视频！',
      message: {
        metadata_json: JSON.stringify({
          tv_share: {
            platform: 'bilibili',
            bvid: 'BV1xx411c7mD',
            source_url: 'https://www.bilibili.com/video/BV1xx411c7mD',
            title: '海边橘猫午睡合集',
            tv_room_id: 'home_living',
            tv_room_name: '主角的家 · 客厅',
          },
        }),
      },
    }),
    {
      room_id: 'home_living',
      room_key: 'room:home_living',
      room_name: undefined,
      character_id: 'char_baitao',
      character_name: '白桃',
      message_id: 205,
      content: '刷到一个超治愈的猫猫视频！',
      tv_share_title: '海边橘猫午睡合集',
      tv_share_room_name: '主角的家 · 客厅',
      has_tv_share: true,
    },
  );

  // Rejects phone DM, phone group, backstage, non-proactive, user messages, recalled messages, and missing room_id
  const rejectedCases: Array<Record<string, unknown>> = [
    { channel: 'phone', room_key: 'phone:dm:char_linxi', sender_type: 'character', is_proactive: true },
    { channel: 'in_person', room_key: 'phone:group', sender_type: 'character', is_proactive: true },
    { channel: 'backstage', room_key: 'backstage:1', sender_type: 'character', is_proactive: true },
    { channel: 'in_person', room_key: 'room:home_living', sender_type: 'character', is_proactive: false },
    { channel: 'in_person', room_key: 'room:home_living', sender_type: 'character' },
    { channel: 'in_person', room_key: 'room:home_living', sender_type: 'user', is_proactive: true },
    {
      channel: 'in_person',
      room_key: 'room:home_living',
      sender_type: 'character',
      is_proactive: true,
      recalled_at: '2026-12-20T06:00:00Z',
    },
    { channel: 'in_person', sender_type: 'character', is_proactive: true },
  ];

  for (const raw of rejectedCases) {
    assert.equal(extractInPersonProactiveMessage(raw), null);
  }
});

test('resolveInPersonRoomName resolves from places, characters, fallback, and default in priority order', () => {
  const places = [
    makePlace('home', '主角的家', [
      { id: 'home_living', name: '客厅' },
      { id: 'home_kitchen', name: '厨房' },
    ]),
  ];
  const characters = [
    makeCharacter({ id: 'c1', name: '林汐', room_id: 'cafe_patio', room_name: '露台' }),
  ];

  assert.equal(resolveInPersonRoomName('home_living', places, characters, '备用名'), '客厅');
  assert.equal(resolveInPersonRoomName('room:home_kitchen', places, characters), '厨房');
  assert.equal(resolveInPersonRoomName('cafe_patio', places, characters, '备用名'), '露台');
  assert.equal(resolveInPersonRoomName('unknown_room', places, characters, '海边长椅'), '海边长椅');
  assert.equal(resolveInPersonRoomName('unknown_room', places, characters, '   '), '房间里');
  assert.equal(resolveInPersonRoomName('', places, characters), '房间里');
});

test('buildInPersonProactiveToast formats encounter greetings and TV shares with truncation and encoded routes', () => {
  const greetingToast = buildInPersonProactiveToast(
    {
      room_id: 'home/living room',
      room_key: 'room:home/living room',
      character_id: 'char_linxi',
      message_id: 1,
      content: '  刚回来就看到你在客厅，一起喝杯热可可吧！  ',
      has_tv_share: false,
    },
    '林汐',
    '客厅',
  );
  assert.deepEqual(greetingToast, {
    type: 'info',
    message: '林汐在客厅跟你打招呼：刚回来就看到你在客厅，一起喝杯热可可吧！',
    actionLabel: '去聊天',
    actionTo: '/room/home%2Fliving%20room',
  });

  const tvShareToast = buildInPersonProactiveToast(
    {
      room_id: 'home_living',
      room_key: 'room:home_living',
      character_id: 'char_baitao',
      message_id: 2,
      content: '快来看这个',
      tv_share_title: '这是一个特别长特别长特别长特别长特别长特别长特别长特别长的海边散步纪录片合集',
      has_tv_share: true,
    },
    '白桃',
    '客厅',
  );
  assert.equal(tvShareToast.type, 'info');
  assert.equal(tvShareToast.actionLabel, '去一起看');
  assert.equal(tvShareToast.actionTo, '/room/home_living');
  assert.ok(tvShareToast.message.startsWith('白桃在客厅给你分享了视频：'));
  assert.ok(tvShareToast.message.endsWith('…'));

  const fallbackToast = buildInPersonProactiveToast(
    {
      room_id: 'home_living',
      room_key: 'room:home_living',
      character_id: '',
      message_id: null,
      content: '',
      has_tv_share: true,
    },
    '   ',
    '',
  );
  assert.deepEqual(fallbackToast, {
    type: 'info',
    message: '她在房间里给你分享了一个视频',
    actionLabel: '去一起看',
    actionTo: '/room/home_living',
  });
});

test('registerActiveInPersonRoom supports ref-counted suppression, room: normalization, and pathname fallback', () => {
  assert.equal(isViewingInPersonRoom('home_living'), false);

  const noopUnreg = registerActiveInPersonRoom('   ');
  noopUnreg();
  assert.equal(isViewingInPersonRoom('home_living'), false);

  const unreg1 = registerActiveInPersonRoom('home_living');
  const unreg2 = registerActiveInPersonRoom('room:home_living');
  assert.equal(isViewingInPersonRoom('home_living'), true);
  assert.equal(isViewingInPersonRoom('room:home_living'), true);
  assert.equal(isViewingInPersonRoom('home_kitchen'), false);

  // Removing one registration keeps room active until the second also unmounts
  unreg1();
  assert.equal(isViewingInPersonRoom('home_living'), true);
  unreg2();
  assert.equal(isViewingInPersonRoom('home_living'), false);

  // Window pathname fallback (including trailing slash & URI encoding)
  withFakeWindowPathname('/room/home_living/', () => {
    assert.equal(isViewingInPersonRoom('home_living'), true);
    assert.equal(isViewingInPersonRoom('home_kitchen'), false);
  });
  withFakeWindowPathname('/room/room%20alpha', () => {
    assert.equal(isViewingInPersonRoom('room alpha'), true);
  });
});

test('installGlobalProactivePushBridge suppresses in-room toasts, fires away toasts without phone unread, and deduplicates by message_id', () => {
  const prevState = useAppStore.getState();
  const origSubscribeTypes = townWs.subscribeTypes.bind(townWs);
  const origOnReconnect = townWs.onReconnect.bind(townWs);

  const wsHandlers = new Set<(msg: WsMessage) => void>();
  let unsubCount = 0;

  const townWsMutable = townWs as unknown as {
    subscribeTypes: (types: string[], listener: (msg: WsMessage) => void) => () => void;
    onReconnect: (listener: () => void) => () => void;
  };
  townWsMutable.subscribeTypes = (_types, listener) => {
    wsHandlers.add(listener);
    return () => {
      wsHandlers.delete(listener);
      unsubCount += 1;
    };
  };
  townWsMutable.onReconnect = () => () => {};

  const emitWs = (msg: WsMessage) => {
    for (const handler of wsHandlers) {
      handler(msg);
    }
  };

  const cleanups: Array<() => void> = [];
  let unregRoom: (() => void) | null = null;

  try {
    withFakeWindowPathname('/town', () => {
      useAppStore.setState({
        authStatus: 'authenticated',
        places: [makePlace('home', '主角的家', [{ id: 'home_living', name: '客厅' }])],
        characters: [makeCharacter({ id: 'char_linxi', name: '林汐', room_id: 'home_living', room_name: '客厅' })],
        unreadPhoneCount: 0,
        unreadPhoneByRoom: {},
        unreadPhoneByChar: {},
      });
      clearStoreToasts();

      // Installing twice must clean up the first instance (idempotent global hook)
      const firstCleanup = installGlobalProactivePushBridge();
      const secondCleanup = installGlobalProactivePushBridge();
      cleanups.push(secondCleanup);
      assert.equal(unsubCount, 1);
      assert.equal(wsHandlers.size, 1);
      assert.equal(typeof firstCleanup, 'function');

      // 1) Away from room: in-person proactive greeting pushes toast & never touches phone unread
      emitWs({
        type: 'message.new',
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 501,
        is_proactive: true,
        content: '我到客厅啦，要不要聊会儿天？',
      });
      assert.equal(useAppStore.getState().toasts.length, 1);
      assert.equal(
        useAppStore.getState().toasts[0]?.message,
        '林汐在客厅跟你打招呼：我到客厅啦，要不要聊会儿天？',
      );
      assert.equal(useAppStore.getState().toasts[0]?.actionLabel, '去聊天');
      assert.equal(useAppStore.getState().toasts[0]?.actionTo, '/room/home_living');
      assert.equal(useAppStore.getState().unreadPhoneCount, 0);

      // 2) Duplicate message_id is ignored
      emitWs({
        type: 'message.new',
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 501,
        is_proactive: true,
        content: '我到客厅啦，要不要聊会儿天？',
      });
      assert.equal(useAppStore.getState().toasts.length, 1);

      // 3) Away from room: in-person TV share pushes "去一起看" toast without phone unread
      emitWs({
        type: 'message.new',
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 502,
        is_proactive: true,
        content: '给你看这个',
        metadata: {
          tv_share: {
            platform: 'bilibili',
            bvid: 'BV1Ab411c7mD',
            source_url: 'https://www.bilibili.com/video/BV1Ab411c7mD',
            title: '海岛慢生活vlog',
            tv_room_id: 'home_living',
          },
        },
      });
      assert.equal(useAppStore.getState().toasts.length, 2);
      assert.equal(useAppStore.getState().toasts[1]?.actionLabel, '去一起看');
      assert.equal(useAppStore.getState().toasts[1]?.message, '林汐在客厅给你分享了视频：海岛慢生活vlog');
      assert.equal(useAppStore.getState().unreadPhoneCount, 0);

      // 4) Currently viewing home_living -> proactive toast for home_living is suppressed
      unregRoom = registerActiveInPersonRoom('home_living');
      cleanups.push(() => {
        unregRoom?.();
        unregRoom = null;
      });
      emitWs({
        type: 'message.new',
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 503,
        is_proactive: true,
        content: '这条应该被避让掉',
      });
      assert.equal(useAppStore.getState().toasts.length, 2);

      // Leaving room re-enables toast for subsequent messages
      unregRoom();
      unregRoom = null;
      emitWs({
        type: 'message.new',
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 504,
        is_proactive: true,
        content: '离开房间后应重新弹窗',
      });
      assert.equal(useAppStore.getState().toasts.length, 3);

      // 5) Phone channel increments phone unread when away and suppresses when viewing that phone DM
      emitWs({
        type: 'message.new',
        channel: 'phone',
        room_key: 'phone:dm:char_linxi',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 601,
        content: '手机消息',
      });
      assert.equal(useAppStore.getState().unreadPhoneCount, 1);

      cleanups.push(registerActivePhoneRoom('phone:dm:char_linxi'));
      emitWs({
        type: 'message.new',
        channel: 'phone',
        room_key: 'phone:dm:char_linxi',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 602,
        content: '正在看的手机消息',
      });
      assert.equal(useAppStore.getState().unreadPhoneCount, 1);

      // 6) Unauthenticated state drops incoming events
      useAppStore.setState({ authStatus: 'unauthenticated' });
      emitWs({
        type: 'message.new',
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        character_id: 'char_linxi',
        message_id: 505,
        is_proactive: true,
        content: '未登录不应弹窗',
      });
      assert.equal(useAppStore.getState().toasts.length, 3);
    });
  } finally {
    while (cleanups.length > 0) {
      cleanups.pop()?.();
    }
    clearStoreToasts();
    townWsMutable.subscribeTypes = origSubscribeTypes;
    townWsMutable.onReconnect = origOnReconnect;
    useAppStore.setState({
      authStatus: prevState.authStatus,
      places: prevState.places,
      characters: prevState.characters,
      unreadPhoneCount: prevState.unreadPhoneCount,
      unreadPhoneByRoom: prevState.unreadPhoneByRoom,
      unreadPhoneByChar: prevState.unreadPhoneByChar,
    });
  }
});

interface BridgeTestHarness {
  emitWs: (msg: WsMessage) => void;
  triggerReconnect: () => void;
  getRefreshPhoneUnreadCalls: () => number;
  addCleanup: (fn: () => void) => void;
}

function withProactiveBridgeHarness(
  pathname: string,
  fn: (harness: BridgeTestHarness) => void,
): void {
  const prevState = useAppStore.getState();
  const origSubscribeTypes = townWs.subscribeTypes.bind(townWs);
  const origOnReconnect = townWs.onReconnect.bind(townWs);
  const origRefreshPhoneUnread = prevState.refreshPhoneUnread;

  const wsHandlers = new Set<(msg: WsMessage) => void>();
  const reconnectHandlers = new Set<() => void>();
  let refreshPhoneUnreadCalls = 0;

  const townWsMutable = townWs as unknown as {
    subscribeTypes: (types: string[], listener: (msg: WsMessage) => void) => () => void;
    onReconnect: (listener: () => void) => () => void;
  };
  townWsMutable.subscribeTypes = (_types, listener) => {
    wsHandlers.add(listener);
    return () => {
      wsHandlers.delete(listener);
    };
  };
  townWsMutable.onReconnect = (listener) => {
    reconnectHandlers.add(listener);
    return () => {
      reconnectHandlers.delete(listener);
    };
  };

  const cleanups: Array<() => void> = [];

  try {
    withFakeWindowPathname(pathname, () => {
      useAppStore.setState({
        authStatus: 'authenticated',
        places: [makePlace('home', '主角的家', [{ id: 'home_living', name: '客厅' }])],
        characters: [
          makeCharacter({ id: 'char_linxi', name: '林汐', room_id: 'home_living', room_name: '客厅' }),
        ],
        unreadPhoneCount: 0,
        unreadPhoneByRoom: {},
        unreadPhoneByChar: {},
        refreshPhoneUnread: async () => {
          refreshPhoneUnreadCalls += 1;
        },
      });
      clearStoreToasts();

      const uninstallBridge = installGlobalProactivePushBridge();
      cleanups.push(uninstallBridge);

      fn({
        emitWs(msg) {
          for (const handler of wsHandlers) {
            handler(msg);
          }
        },
        triggerReconnect() {
          for (const handler of reconnectHandlers) {
            handler();
          }
        },
        getRefreshPhoneUnreadCalls() {
          return refreshPhoneUnreadCalls;
        },
        addCleanup(cleanupFn) {
          cleanups.push(cleanupFn);
        },
      });
    });
  } finally {
    while (cleanups.length > 0) {
      cleanups.pop()?.();
    }
    clearStoreToasts();
    townWsMutable.subscribeTypes = origSubscribeTypes;
    townWsMutable.onReconnect = origOnReconnect;
    useAppStore.setState({
      authStatus: prevState.authStatus,
      places: prevState.places,
      characters: prevState.characters,
      unreadPhoneCount: prevState.unreadPhoneCount,
      unreadPhoneByRoom: prevState.unreadPhoneByRoom,
      unreadPhoneByChar: prevState.unreadPhoneByChar,
      refreshPhoneUnread: origRefreshPhoneUnread,
    });
  }
}

test('P2-10(1): observing in-room encounter message.new then leaving room suppresses replayed same message_id toast', () => {
  withProactiveBridgeHarness('/town', ({ emitWs, triggerReconnect, addCleanup }) => {
    let unregRoom: (() => void) | null = registerActiveInPersonRoom('home_living');
    addCleanup(() => {
      unregRoom?.();
      unregRoom = null;
    });

    const encounterEvent: WsMessage = {
      type: 'message.new',
      channel: 'in_person',
      room_key: 'room:home_living',
      room_id: 'home_living',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 701,
      is_proactive: true,
      content: '刚好也在客厅碰到你啦！',
    };

    // User sees the encounter while actively viewing home_living -> 0 toast, marked observed
    emitWs(encounterEvent);
    assert.equal(useAppStore.getState().toasts.length, 0);
    assert.equal(useAppStore.getState().unreadPhoneCount, 0);

    // User leaves the room; WS reconnects and replays the exact same message_id
    unregRoom();
    unregRoom = null;
    triggerReconnect();
    emitWs(encounterEvent);
    assert.equal(useAppStore.getState().toasts.length, 0);
    assert.equal(useAppStore.getState().unreadPhoneCount, 0);

    // A brand-new message_id after leaving still triggers a toast as expected
    emitWs({
      ...encounterEvent,
      message_id: 702,
      content: '刚泡了壶新茶，要不要来喝一杯？',
    });
    assert.equal(useAppStore.getState().toasts.length, 1);
    assert.equal(useAppStore.getState().toasts[0]?.actionTo, '/room/home_living');
  });
});

test('P2-10(2): observing phone DM message.new then leaving suppresses late paired proactive.push toast and unread', () => {
  withProactiveBridgeHarness('/town', ({ emitWs, addCleanup }) => {
    let unregPhone: (() => void) | null = registerActivePhoneRoom('phone:dm:char_linxi');
    addCleanup(() => {
      unregPhone?.();
      unregPhone = null;
    });

    // User sees message.new live inside phone DM -> marked observed, 0 toast, 0 unread
    emitWs({
      type: 'message.new',
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 801,
      content: '今晚一起去海边走走吗？',
    });
    assert.equal(useAppStore.getState().toasts.length, 0);
    assert.equal(useAppStore.getState().unreadPhoneCount, 0);

    // User leaves the phone DM before the paired proactive.push arrives
    unregPhone();
    unregPhone = null;

    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 801,
      record_id: 81,
      body: '今晚一起去海边走走吗？',
    });
    assert.equal(useAppStore.getState().toasts.length, 0);
    assert.equal(useAppStore.getState().unreadPhoneCount, 0);
    assert.equal(useAppStore.getState().unreadPhoneByRoom['phone:dm:char_linxi'] ?? 0, 0);

    // Replayed phone message.new after leaving is also suppressed
    emitWs({
      type: 'message.new',
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 801,
      content: '今晚一起去海边走走吗？',
    });
    assert.equal(useAppStore.getState().toasts.length, 0);
    assert.equal(useAppStore.getState().unreadPhoneCount, 0);

    // Reverse live-observed order: proactive.push arrives while viewing DM, then user leaves before late message.new
    unregPhone = registerActivePhoneRoom('phone:dm:char_linxi');
    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 802,
      body: '顺便带件外套哦',
    });
    unregPhone();
    unregPhone = null;

    emitWs({
      type: 'message.new',
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 802,
      content: '顺便带件外套哦',
    });
    assert.equal(useAppStore.getState().toasts.length, 0);
    assert.equal(useAppStore.getState().unreadPhoneCount, 0);
  });
});

test('P2-10(3): away from phone DM, message.new first increments unread once and paired proactive.push shows one toast without double-counting unread', () => {
  withProactiveBridgeHarness('/town', ({ emitWs }) => {
    // 1) message.new arrives first while away -> unread = 1, 0 toast
    emitWs({
      type: 'message.new',
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 901,
      content: '我刚在港口买了现烤蛋挞！',
    });
    assert.equal(useAppStore.getState().unreadPhoneCount, 1);
    assert.equal(useAppStore.getState().unreadPhoneByRoom['phone:dm:char_linxi'], 1);
    assert.equal(useAppStore.getState().toasts.length, 0);

    // 2) Paired proactive.push arrives next -> shows 1 toast, unread stays 1 (no double increment)
    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 901,
      record_id: 91,
      body: '我刚在港口买了现烤蛋挞！',
    });
    assert.equal(useAppStore.getState().toasts.length, 1);
    assert.equal(useAppStore.getState().toasts[0]?.message, '林汐发来了新消息：我刚在港口买了现烤蛋挞！');
    assert.equal(useAppStore.getState().toasts[0]?.actionTo, '/phone/char_linxi');
    assert.equal(useAppStore.getState().unreadPhoneCount, 1);
    assert.equal(useAppStore.getState().unreadPhoneByRoom['phone:dm:char_linxi'], 1);

    // 3) Even after another message intervenes, replaying 901 never double-toasts or double-increments unread
    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 902,
      body: '趁热吃才最好吃',
    });
    assert.equal(useAppStore.getState().toasts.length, 2);
    assert.equal(useAppStore.getState().unreadPhoneCount, 2);

    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 901,
      body: '我刚在港口买了现烤蛋挞！',
    });
    assert.equal(useAppStore.getState().toasts.length, 2);
    assert.equal(useAppStore.getState().unreadPhoneCount, 2);
  });
});

test('P2-10(4): away from phone DM, proactive.push first increments unread and shows one toast, then paired message.new does not duplicate unread or toast', () => {
  withProactiveBridgeHarness('/town', ({ emitWs, triggerReconnect, getRefreshPhoneUnreadCalls }) => {
    // 1) proactive.push arrives first while away -> unread = 1, 1 toast
    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 1001,
      record_id: 101,
      body: '窗外起海风了，记得关窗呀',
    });
    assert.equal(useAppStore.getState().unreadPhoneCount, 1);
    assert.equal(useAppStore.getState().unreadPhoneByRoom['phone:dm:char_linxi'], 1);
    assert.equal(useAppStore.getState().toasts.length, 1);
    assert.equal(useAppStore.getState().toasts[0]?.message, '林汐发来了新消息：窗外起海风了，记得关窗呀');

    // 2) Paired message.new arrives second -> unread remains 1, toast remains 1
    emitWs({
      type: 'message.new',
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 1001,
      content: '窗外起海风了，记得关窗呀',
    });
    assert.equal(useAppStore.getState().unreadPhoneCount, 1);
    assert.equal(useAppStore.getState().unreadPhoneByRoom['phone:dm:char_linxi'], 1);
    assert.equal(useAppStore.getState().toasts.length, 1);

    // 3) WS reconnect refreshes authoritative unread and replaying both events stays idempotent
    triggerReconnect();
    assert.equal(getRefreshPhoneUnreadCalls(), 1);
    emitWs({
      type: 'proactive.push',
      character_id: 'char_linxi',
      character_name: '林汐',
      room_key: 'phone:dm:char_linxi',
      message_id: 1001,
      body: '窗外起海风了，记得关窗呀',
    });
    emitWs({
      type: 'message.new',
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      character_id: 'char_linxi',
      message_id: 1001,
      content: '窗外起海风了，记得关窗呀',
    });
    assert.equal(useAppStore.getState().unreadPhoneCount, 1);
    assert.equal(useAppStore.getState().toasts.length, 1);
  });
});
