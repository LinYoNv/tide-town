import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

// Allow Node's native --experimental-strip-types loader to resolve bundler-style extensionless
// relative TypeScript imports inside app modules (mirrors other lib tests).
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

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const TOWN_MAP_PAGE_PATH = path.join(FRONTEND_ROOT, 'src', 'pages', 'TownMapPage.tsx');
const WORLD_SETTINGS_PANEL_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'components',
  'settings',
  'WorldSettingsPanel.tsx',
);
const TYPES_PATH = path.join(FRONTEND_ROOT, 'src', 'lib', 'types.ts');

const { api } = await import('../../lib/api.ts').then((m) => ({
  api: (m as { api: Record<string, unknown> }).api,
}));

interface ApiModule {
  api: {
    clearTownBg: (worldId?: string, opts?: { deleteCustom?: boolean }) => Promise<{
      has_custom_bg?: boolean;
      map_config: Record<string, unknown>;
    }>;
    restorePresetTownBg: (worldId?: string, opts?: { deleteCustom?: boolean }) => Promise<{
      has_custom_bg?: boolean;
      map_config: Record<string, unknown>;
    }>;
    clearFloorplanAsset: (
      placeId: string,
      floorId: string,
      opts?: { deleteCustom?: boolean },
    ) => Promise<{ has_custom?: boolean; floor?: { has_custom?: boolean } }>;
    restorePresetFloorplan: (
      placeId: string,
      floorId: string,
      opts?: { deleteCustom?: boolean },
    ) => Promise<{ has_custom?: boolean; floor?: { has_custom?: boolean } }>;
  };
}

const apiMod = { api } as unknown as ApiModule;

interface CapturedRequest {
  url: string;
  method: string;
}

/** Records every request URL/method and answers with a canned JSON payload. */
async function withCapturedFetch<T>(
  payload: Record<string, unknown>,
  fn: (requests: CapturedRequest[]) => Promise<T>,
): Promise<T> {
  const requests: CapturedRequest[] = [];
  const prevFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url =
      typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    requests.push({ url, method: init?.method ?? 'GET' });
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  }) as typeof fetch;
  try {
    return await fn(requests);
  } finally {
    globalThis.fetch = prevFetch;
  }
}

test('map asset APIs omit delete_custom by default and attach it only on opt-in', async () => {
  // --- Town background ---
  const townPayload = {
    map_config: {
      bg_mode: 'svg',
      bg_cleared: true,
      has_preset_bg: true,
      has_custom_bg: true,
    },
  };

  const townDefault = await withCapturedFetch(townPayload, async (requests) => {
    const res = await apiMod.api.clearTownBg();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].method, 'DELETE');
    assert.equal(
      requests[0].url.includes('delete_custom'),
      false,
      'clearTownBg must not attach delete_custom unless explicitly requested',
    );
    return res;
  });
  assert.equal(
    townDefault.has_custom_bg,
    true,
    'clearTownBg must surface has_custom_bg from map_config',
  );
  assert.equal(townDefault.map_config.has_custom_bg, true);

  const townDelete = await withCapturedFetch(townPayload, async (requests) => {
    await apiMod.api.clearTownBg('tide_town', { deleteCustom: true });
    assert.equal(requests.length, 1);
    assert.match(requests[0].url, /\?world_id=tide_town&delete_custom=true$/);
  });
  assert.equal(townDelete, undefined);

  const restoreDefault = await withCapturedFetch(townPayload, async (requests) => {
    const res = await apiMod.api.restorePresetTownBg();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].method, 'POST');
    assert.equal(requests[0].url.includes('delete_custom'), false);
    return res;
  });
  assert.equal(restoreDefault.has_custom_bg, true);

  await withCapturedFetch(townPayload, async (requests) => {
    await apiMod.api.restorePresetTownBg('tide_town', { deleteCustom: true });
    assert.equal(requests.length, 1);
    assert.match(requests[0].url, /\?world_id=tide_town&delete_custom=true$/);
  });

  // --- Floorplan ---
  const floorPayload = {
    cleared: true,
    bg_mode: 'svg',
    bg_cleared: true,
    has_preset: true,
    has_custom: true,
    floor: { id: '1f', name: '一楼', sort_order: 1, has_preset: true, has_custom: true },
  };

  const floorDefault = await withCapturedFetch(floorPayload, async (requests) => {
    const res = await apiMod.api.clearFloorplanAsset('home', '1f');
    assert.equal(requests.length, 1);
    assert.equal(requests[0].method, 'DELETE');
    assert.equal(requests[0].url.includes('delete_custom'), false);
    return res;
  });
  assert.equal(floorDefault.has_custom, true, 'clearFloorplanAsset must surface has_custom');
  assert.equal(floorDefault.floor?.has_custom, true);

  await withCapturedFetch(floorPayload, async (requests) => {
    await apiMod.api.clearFloorplanAsset('home', '1f', { deleteCustom: true });
    assert.equal(requests.length, 1);
    assert.match(requests[0].url, /\/api\/map\/assets\/floorplan\/home\/1f\?delete_custom=true$/);
  });

  const restoreFloorDefault = await withCapturedFetch(floorPayload, async (requests) => {
    const res = await apiMod.api.restorePresetFloorplan('home', '1f');
    assert.equal(requests.length, 1);
    assert.equal(requests[0].method, 'POST');
    assert.equal(requests[0].url.includes('delete_custom'), false);
    return res;
  });
  assert.equal(restoreFloorDefault.has_custom, true);

  await withCapturedFetch(floorPayload, async (requests) => {
    await apiMod.api.restorePresetFloorplan('home', '1f', { deleteCustom: true });
    assert.equal(requests.length, 1);
    assert.match(
      requests[0].url,
      /\/api\/map\/assets\/floorplan\/home\/1f\/restore-preset\?delete_custom=true$/,
    );
  });
});

test('api.ts normalizes has_custom_bg / has_custom from map asset responses', () => {
  const src = readFileSync(path.join(FRONTEND_ROOT, 'src', 'lib', 'api.ts'), 'utf8');

  for (const token of [
    "typeof obj.has_custom_bg === 'boolean' ? obj.has_custom_bg : undefined",
    "typeof raw.has_custom === 'boolean' ? raw.has_custom : undefined",
    "typeof raw.has_custom_bg === 'boolean' ? raw.has_custom_bg : mapConfig?.has_custom_bg",
    'has_preset_bg: hasPresetBg,',
    'has_custom_bg: hasCustomBg,',
    'has_custom: hasCustom,',
    "return opts?.deleteCustom === true ? '?delete_custom=true' : '';",
    "qs.set('delete_custom', 'true')",
  ]) {
    assert.ok(src.includes(token), `api.ts must contain: ${token}`);
  }

  // Defaults: only an explicit `deleteCustom === true` may produce delete_custom=true.
  assert.equal(
    /delete_custom=true[^']*\s*[^,].*deleteCustom\s*!==?\s*false/.test(src),
    false,
    'delete_custom must never be attached by default',
  );
});

test('TownMapPage.tsx switches bg modes losslessly and gates deletions behind map-bg-destructive-confirm-dialog', () => {
  const src = readFileSync(TOWN_MAP_PAGE_PATH, 'utf8');

  for (const token of [
    // Lossless switching: default api calls carry no deleteCustom flag and pin the target world.
    'const res = await api.clearTownBg(wid ?? undefined, { deleteCustom });',
    'const res = await api.restorePresetTownBg(wid ?? undefined, { deleteCustom });',
    'const res = await api.clearFloorplanAsset(pid, fid);',
    'const res = await api.restorePresetFloorplan(pid, fid, { deleteCustom });',
    // Honest toasts (custom file retained is stated explicitly).
    '已切换为扁平矢量底图（自定义底图已保留，可随时点「恢复自定义底图」切回）',
    '已切换为扁平矢量底图（可随时点「恢复水彩底图」切回）',
    '已将「${floorLabel || fid}」切换为建筑简图（原自定义平面图已保留，可随时切回）',
    // Restore-button state matrix.
    'const hasCustomBg = Boolean(mapConfig.has_custom_bg || bgMode === \'custom\');',
    "'恢复自定义底图'",
    "'恢复水彩底图'",
    "'恢复默认水彩'",
    "'恢复自定义平面图'",
    "'恢复水彩平面图'",
    "has_custom",
    // Destructive path is always confirmed.
    'data-testid="map-bg-destructive-confirm-dialog"',
    'data-testid="map-bg-confirm-proceed-btn"',
    'data-testid="map-bg-confirm-cancel-btn"',
    'role="alertdialog"',
    'aria-modal="true"',
    '将永久删除',
    'deleteCustom: true,',
    'api.clearFloorplanAsset(pending.placeId, pending.floorId, {',
    'deleteCustom: true,',
  ]) {
    assert.ok(src.includes(token), `TownMapPage.tsx must contain: ${token}`);
  }

  // Every destructive confirmation must state that files are permanently deleted and unrecoverable.
  assert.ok(
    /恢复内置水彩底图将永久删除当前自定义\/AI 生成的全景底图文件（日间与夜间），此操作无法撤销。/.test(
      src,
    ),
    'Town bg restore confirmation must spell out permanent deletion',
  );
  assert.ok(
    /恢复内置水彩平面图将永久删除该楼层当前自定义\/AI 生成的平面图文件，此操作无法撤销。/.test(
      src,
    ),
    'Floorplan restore confirmation must spell out permanent deletion',
  );

  // Never use native window.confirm / confirm() for these decisions.
  assert.equal(
    /window\.confirm\s*\(/.test(src),
    false,
    'TownMapPage.tsx must not use window.confirm',
  );
  assert.equal(
    /\bconfirm\s*\(/.test(src.replace(/\/\/[^\n]*/g, '')),
    false,
    'TownMapPage.tsx must not call the native confirm()',
  );

  // The destructive dialog must be opened as a real modal (ESC + backdrop close).
  assert.ok(src.includes('dialog.showModal();'), 'Dialog must open via showModal()');
  assert.ok(
    src.includes('onCancel={(e) => {') && src.includes('e.preventDefault();'),
    'Dialog must handle the ESC cancel event',
  );

  // Space-assets dialog must expose a safe delete entry for hidden custom backgrounds.
  for (const token of [
    'data-testid="space-restore-custom-town-bg"',
    'data-testid="space-delete-custom-town-bg"',
    '已保留（扁平隐藏）',
  ]) {
    assert.ok(src.includes(token), `Space manage dialog must contain: ${token}`);
  }
});

test('restore-preset buttons only render "恢复默认水彩" when a preset actually exists', () => {
  const src = readFileSync(TOWN_MAP_PAGE_PATH, 'utf8').replace(/\s+/g, ' ');

  // L1 topbar: `bgMode === 'custom'` alone (e.g. a custom world without a preset floorplan/background)
  // must not surface the restore-preset button, otherwise it 404s.
  assert.ok(
    src.includes(
      "{((bgMode === 'svg' && (hasCustomBg || hasPresetBg)) || (bgMode === 'custom' && hasPresetBg)) && (",
    ),
    'L1 restore-preset button must require hasPresetBg when bgMode === custom',
  );
  assert.ok(
    src.includes(
      "{((activeFloor.bg_mode === 'svg' && (activeFloor.has_custom || activeFloor.has_preset)) || (activeFloor.bg_mode === 'custom' && activeFloor.has_preset)) && (",
    ),
    'L2 restore-floorplan button must require has_preset when bg_mode === custom',
  );
  assert.ok(
    src.includes(
      "{((floor.bg_mode === 'svg' && (floor.has_custom || floor.has_preset)) || (floor.bg_mode === 'custom' && floor.has_preset)) && (",
    ),
    'Space-dialog floor row restore button must require has_preset when bg_mode === custom',
  );

  // The old predicate showed the button for any non-preset mode, preset or not.
  assert.equal(
    src.includes("(hasCustomBg || hasPresetBg) && bgMode !== 'preset'"),
    false,
    'L1 restore button must no longer be gated on bgMode !== preset alone',
  );
  assert.equal(
    src.includes("(activeFloor.has_custom || activeFloor.has_preset) && activeFloor.bg_mode !== 'preset'"),
    false,
    'L2 restore button must no longer be gated on bg_mode !== preset alone',
  );
  assert.equal(
    src.includes("(floor.has_custom || floor.has_preset) && floor.bg_mode !== 'preset'"),
    false,
    'Space-dialog floor row restore button must no longer be gated on bg_mode !== preset alone',
  );
});

test('space dialog wires the custom floorplan delete entry into floorplan-delete-custom', () => {
  const src = readFileSync(TOWN_MAP_PAGE_PATH, 'utf8').replace(/\s+/g, ' ');

  assert.ok(
    src.includes('data-testid={`space-delete-custom-floorplan-${place.id}-${floor.id}`}'),
    'Space dialog must expose space-delete-custom-floorplan-<place>-<floor>',
  );

  // The delete button must open the floorplan-delete-custom confirmation branch (no dead code),
  // wrapping the frozen world context into the pending action.
  assert.match(
    src,
    /space-delete-custom-floorplan-\$\{place\.id\}-\$\{floor\.id\}`[\s\S]{0,900}?openBgDestructiveConfirm\(\{ kind: 'floorplan-delete-custom', placeId: place\.id, floorId: floor\.id, floorLabel,? \}\)/,
    'space-delete-custom-floorplan must open the floorplan-delete-custom confirmation',
  );
  assert.ok(
    src.includes("} else if (pending.kind === 'floorplan-restore-preset') {"),
    'The floorplan-restore-preset branch must be handled',
  );
  assert.match(
    src,
    /else \{ const busyKey = `\$\{pending\.placeId\}:\$\{pending\.floorId\}:delete-custom`; setFloorplanBusyKey\(busyKey\); try \{ const res = await api\.clearFloorplanAsset\(pending\.placeId, pending\.floorId, \{ deleteCustom: true, \}\); /,
    'floorplan-delete-custom must set the delete-custom busy key and permanently delete the custom file',
  );
  assert.ok(
    src.includes("'floorplan-delete-custom': {"),
    'floorplan-delete-custom must have confirm-dialog copy',
  );

  // Day/night town background: delete entry visible whenever a custom file exists;
  // the restore-custom entry stays restricted to the flattened (svg) state.
  assert.match(
    src,
    /\{hasCustomBg && \( <button type="button" data-testid="space-delete-custom-town-bg"/,
    'space-delete-custom-town-bg must render on hasCustomBg regardless of bgMode',
  );
  assert.match(
    src,
    /\{bgMode === 'svg' && hasCustomBg && \( <button type="button" data-testid="space-restore-custom-town-bg"/,
    'space-restore-custom-town-bg must stay restricted to bgMode === svg && hasCustomBg',
  );
});

test('WorldSettingsPanel.tsx confirms destructive custom-bg cleanup and passes deleteCustom', () => {
  const src = readFileSync(WORLD_SETTINGS_PANEL_PATH, 'utf8');

  for (const token of [
    'data-testid="world-bg-destructive-confirm-dialog"',
    'data-testid="world-bg-confirm-proceed-btn"',
    'data-testid="world-bg-confirm-cancel-btn"',
    'role="alertdialog"',
    'aria-modal="true"',
    'interface DestroyAssetConfirm {',
    'const DESTROY_ASSET_CONFIRM_COPY',
    'const worldHasCustomTownBg = Boolean(',
    'const placeHasCustomFloorplan = (placeId: string, floorId: string): boolean => {',
    'const requestClearAsset = (',
    'const requestRestorePresetAsset = (',
    'const runDestroyAssetConfirm = async () => {',
    // The confirmed path must carry deleteCustom: true to the API.
    'deleteCustom: true,',
    'await api.clearTownBg(targetWorldId, { deleteCustom: opts?.deleteCustom });',
    'deleteCustom: opts?.deleteCustom,',
    'await api.restorePresetTownBg(targetWorldId, { deleteCustom: opts?.deleteCustom });',
    // Buttons must route through the guarded helpers.
    'requestClearAsset(card.role, \'总览昼夜底图\')',
    'requestRestorePresetAsset(\'town_bg\', \'潮汐小镇总览\')',
    "requestClearAsset(\n                                        'place_floorplan',",
    "requestRestorePresetAsset(\n                                          'place_floorplan',",
  ]) {
    assert.ok(src.includes(token), `WorldSettingsPanel.tsx must contain: ${token}`);
  }

  // Confirmation copy must spell out permanent deletion + irreversibility.
  assert.ok(
    /将永久删除当前自定义\/AI 生成的全景底图文件（日间与夜间），此操作无法撤销/.test(src),
    'World town-bg confirm must spell out permanent deletion',
  );
  assert.ok(
    /\u5c06\u6c38\u4e45\u5220\u9664\u8be5\u697c\u5c42\u5f53\u524d\u81ea\u5b9a\u4e49\/AI \u751f\u6210\u7684\u5e73\u9762\u56fe\u6587\u4ef6/.test(
      src,
    ),
    'World floorplan confirm must spell out permanent deletion',
  );

  // Non-destructive path: no custom file -> straight through without a dialog.
  assert.ok(
    src.includes('void handleClearAsset(role, label, opts);'),
    'Clearing a non-custom asset must proceed without a confirmation dialog',
  );
  assert.ok(
    src.includes('void handleRestorePresetAsset(role, label, opts);'),
    'Restoring a non-custom asset must proceed without a confirmation dialog',
  );

  assert.equal(
    /window\.confirm\s*\(/.test(src),
    false,
    'WorldSettingsPanel.tsx must not use window.confirm',
  );
  assert.ok(src.includes('dialog.showModal();'), 'Dialog must open via showModal()');
});

test('types.ts drops the unused client-derived bg_custom_hidden / bg_preset_hidden fields', () => {
  const src = readFileSync(TYPES_PATH, 'utf8');

  assert.equal(
    src.includes('bg_custom_hidden'),
    false,
    'types.ts must not declare the unused client-derived bg_custom_hidden field',
  );
  assert.equal(
    src.includes('bg_preset_hidden'),
    false,
    'types.ts must not declare the unused client-derived bg_preset_hidden field',
  );
});

test('TownMapPage.tsx freezes the target world for every destructive map-bg confirmation', () => {
  const src = readFileSync(TOWN_MAP_PAGE_PATH, 'utf8');
  const flat = src.replace(/\s+/g, ' ');

  // Every variant of the pending action carries the frozen world id + display name.
  for (const variant of [
    "{ kind: 'town-bg-restore-preset'; worldId: string; worldName: string }",
    "{ kind: 'town-bg-delete-custom'; worldId: string; worldName: string }",
    "kind: 'floorplan-restore-preset'; worldId: string; worldName: string; placeId: string; floorId: string; floorLabel: string;",
    "kind: 'floorplan-delete-custom'; worldId: string; worldName: string; placeId: string; floorId: string; floorLabel: string;",
  ]) {
    assert.ok(
      flat.includes(variant),
      `MapBgDestructiveConfirm must freeze worldId/worldName on: ${variant}`,
    );
  }

  for (const token of [
    // Current world id + drift-tracking ref.
    'const currentWorldId = activeWorld?.id ?? null;',
    'const currentWorldIdRef = useRef<string | null>(currentWorldId);',
    'currentWorldIdRef.current = currentWorldId;',
    // Opening the dialog freezes the world at click time and refuses when it is unknown.
    "if (!currentWorldId) { pushToast({ type: 'error', message: '当前世界尚未就绪，已阻止破坏性底图操作' }); return; }",
    'setBgConfirm({ ...pending, worldId: currentWorldId, worldName });',
    // Switching the active world drops the pending confirmation instead of firing cross-world.
    'pending && pending.worldId !== (currentWorldId ?? pending.worldId) ? null : pending,',
    // Destructive handlers take the frozen world id explicitly.
    'const handleRestorePresetBg = async (deleteCustom = false, targetWorldId?: string) => {',
    'const handleClearBg = async (deleteCustom = false, targetWorldId?: string) => {',
    'const wid = targetWorldId || currentWorldId;',
    "if (deleteCustom && !wid) { pushToast({ type: 'error', message: '当前世界标识缺失，已阻止破坏性恢复预设' }); return; }",
    "if (deleteCustom && !wid) { pushToast({ type: 'error', message: '当前世界标识缺失，已阻止破坏性删除底图' }); return; }",
    'await handleRestorePresetBg(true, pending.worldId);',
    'await handleClearBg(true, pending.worldId);',
    // Async responses must not clobber a world the user already moved away from.
    'if (currentWorldIdRef.current === (wid ?? currentWorldId)) {',
    // The confirm dialog states which world is targeted.
    '所属世界：{bgConfirm.worldName}',
  ]) {
    assert.ok(flat.includes(token), `TownMapPage.tsx must contain: ${token}`);
  }

  // No destructive map-bg request may be sent without an explicit world id.
  assert.equal(
    src.includes('api.clearTownBg(undefined'),
    false,
    'TownMapPage.tsx must never clear a bg without pinning the world id',
  );
  assert.equal(
    src.includes('api.restorePresetTownBg(undefined'),
    false,
    'TownMapPage.tsx must never restore a preset bg without pinning the world id',
  );

  // floorplan-delete-custom must reuse the permanent-delete button's own busy key, not the
  // lossless "切简图" (handleClearFloorplan) key.
  assert.ok(
    flat.includes('const busyKey = `${pending.placeId}:${pending.floorId}:delete-custom`;'),
    'floorplan-delete-custom must set the delete-custom busy key for the pending floor',
  );
  assert.equal(
    flat.includes('const busyKey = `${pending.placeId}:${pending.floorId}:clear`;'),
    false,
    'floorplan-delete-custom must not hijack the :clear busy key owned by 切简图',
  );
  assert.ok(
    flat.includes('floorplanBusyKey === `${place.id}:${floor.id}:delete-custom` ?'),
    'the delete-custom button must render its spinner on the same :delete-custom busy key',
  );
  assert.ok(
    flat.includes(
      "setFloorplanBusyKey(busyKey); try { const res = await api.clearFloorplanAsset(pending.placeId, pending.floorId, { deleteCustom: true, });",
    ),
    'floorplan-delete-custom must set the busy key before the request',
  );
  assert.match(
    flat,
    /setFloorplanBusyKey\(busyKey\); try \{[\s\S]{0,900}?\} finally \{ setFloorplanBusyKey\(null\); \}/,
    'floorplan-delete-custom must clear the busy key in a finally block',
  );
});

test('WorldSettingsPanel.tsx freezes the target world and guards against stale world detail', () => {
  const src = readFileSync(WORLD_SETTINGS_PANEL_PATH, 'utf8');
  const flat = src.replace(/\s+/g, ' ');

  for (const token of [
    // Frozen world context on the pending destructive action.
    'interface DestroyAssetConfirm {',
    'worldId: string;',
    'worldName: string;',
    // Only act on a world whose detail is actually loaded for the selected id.
    'const worldDetailReady = Boolean(!loadingDetail && selectedWorld && selectedWorld.id === selectedWorldId);',
    'if (!worldDetailReady || !selectedWorld) return;',
    'disabled={isBusy || !worldDetailReady}',
    // Freeze worldId / worldName when opening the dialog.
    'worldId: selectedWorld.id,',
    'worldName: selectedWorld.name,',
    // Switching the selected world must drop an un-executed confirmation.
    'useEffect(() => { setDestroyAssetConfirm(null); }, [selectedWorldId]);',
    // Asset handlers accept an explicit world id and prefer it over the current selection.
    "const handleClearAsset = async ( role: MapAssetRole, label: string, opts?: { targetId?: string; floorId?: string; deleteCustom?: boolean; worldId?: string },",
    "const handleRestorePresetAsset = async ( role: 'town_bg' | 'place_floorplan', label: string, opts?: { targetId?: string; floorId?: string; deleteCustom?: boolean; worldId?: string },",
    'const targetWorldId = opts?.worldId ?? selectedWorld.id;',
    'await api.clearTownBg(targetWorldId, { deleteCustom: opts?.deleteCustom });',
    'await api.restorePresetTownBg(targetWorldId, { deleteCustom: opts?.deleteCustom });',
    'worldId: pending.worldId,',
    // Refresh the panel only when the user is still looking at the same world.
    'if (selectedWorldIdRef.current === targetWorldId) { await fetchWorldDetail(targetWorldId); }',
    'await syncIfActiveWorld(targetWorldId);',
    // The confirm dialog states which world is targeted.
    '所属世界：{destroyAssetConfirm.worldName}',
    '目标：{destroyAssetConfirm.label}',
  ]) {
    assert.ok(flat.includes(token), `WorldSettingsPanel.tsx must contain: ${token}`);
  }

  // The pending action is always executed with its frozen world id, never the live selection.
  assert.equal(
    src.includes('await api.clearTownBg(selectedWorld.id,'),
    false,
    'handleClearAsset must not resolve the world from the live selection',
  );
  assert.equal(
    src.includes('await api.restorePresetTownBg(selectedWorld.id,'),
    false,
    'handleRestorePresetAsset must not resolve the world from the live selection',
  );
});
