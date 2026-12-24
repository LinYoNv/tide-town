/**
 * Pure helpers for QQ mobile bridge (OneBot v11) configuration validation,
 * whitelist parsing, reverse WebSocket URL assembly, NapCat Docker Compose
 * template rendering, and accessible clipboard copying.
 */
import type {
  QqBridgeConfig,
  QqBridgeMode,
  QqBridgeRuntime,
  QqMultiBotAccount,
} from './qqBridgeTypes';

export const DEFAULT_QQ_WS_ENDPOINT_PATH = '/api/qq-bridge/onebot/ws';
export const DEFAULT_QQ_LOCAL_PORT = 8410;
export const DEFAULT_LOCAL_QQ_WS_URL = `ws://127.0.0.1:${DEFAULT_QQ_LOCAL_PORT}${DEFAULT_QQ_WS_ENDPOINT_PATH}`;

/** QQ number / group ID format matching backend `^[1-9]\d{4,14}$` (5–15 digits, no leading 0). */
export const QQ_ID_RE = /^[1-9]\d{4,14}$/;

export const DEFAULT_QQ_BRIDGE_CONFIG: QqBridgeConfig = {
  enabled: false,
  mode: 'single_bot',
  owner_qq_ids: [],
  has_access_token: false,
  access_token_hint: null,
  single_bot_qq: '',
  single_dm_group_map: {},
  single_group_id: '',
  single_default_char_id: '',
  single_allow_private_switch: true,
  multi_bot_accounts: [],
  multi_group_id: '',
  multi_fallback_bot_qq: '',
  receive_images: true,
  send_images: true,
  send_voice: true,
  suppress_ntfy_on_delivered: true,
  bypass_same_room_guard: true,
  require_at_in_group: false,
  prefix_in_group: true,
  prefix_in_dm: false,
};

export const DEFAULT_QQ_BRIDGE_RUNTIME: QqBridgeRuntime = {
  connected_bots: [],
  active_single_dm_char_id: '',
  stats: {
    inbound_messages: 0,
    outbound_messages: 0,
    outbound_images: 0,
    outbound_voices: 0,
    last_error: null,
    last_error_at: null,
  },
};

export function isValidQqId(raw: string): boolean {
  const trimmed = raw.trim();
  return QQ_ID_RE.test(trimmed);
}

export function validateOptionalQqId(raw: string, fieldLabel: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (!QQ_ID_RE.test(trimmed)) {
    return `${fieldLabel}格式有误：须为 5–15 位纯数字且不能以 0 开头`;
  }
  return null;
}

export function validateRequiredQqId(raw: string, fieldLabel: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) {
    return `请填写${fieldLabel}`;
  }
  return validateOptionalQqId(trimmed, fieldLabel);
}

export interface ParsedOwnerQqWhitelist {
  validIds: string[];
  invalidTokens: string[];
  duplicatesRemoved: number;
}

/**
 * Parse owner QQ whitelist from multiline / comma / semicolon / whitespace text.
 * Deduplicates valid IDs in insertion order and surfaces any invalid tokens.
 */
export function parseOwnerQqWhitelist(raw: string): ParsedOwnerQqWhitelist {
  const validIds: string[] = [];
  const invalidTokens: string[] = [];
  const seenValid = new Set<string>();
  const seenInvalid = new Set<string>();
  let duplicatesRemoved = 0;

  for (const part of raw.split(/[\r\n,，;；\s]+/)) {
    const token = part.trim();
    if (!token) continue;
    if (QQ_ID_RE.test(token)) {
      if (seenValid.has(token)) {
        duplicatesRemoved += 1;
      } else {
        seenValid.add(token);
        validIds.push(token);
      }
    } else if (!seenInvalid.has(token)) {
      seenInvalid.add(token);
      invalidTokens.push(token);
    }
  }

  return { validIds, invalidTokens, duplicatesRemoved };
}

export function validateOwnerQqWhitelist(
  raw: string,
  opts?: { required?: boolean },
): string | null {
  const { validIds, invalidTokens } = parseOwnerQqWhitelist(raw);
  if (invalidTokens.length > 0) {
    const preview = invalidTokens.slice(0, 3).join('、');
    const suffix = invalidTokens.length > 3 ? ` 等 ${invalidTokens.length} 项` : '';
    return `主人 QQ 白名单包含无效号码（${preview}${suffix}）：每个 QQ 号须为 5–15 位纯数字且不能以 0 开头`;
  }
  if (opts?.required && validIds.length === 0) {
    return '启用 QQ 桥接前，请至少填写 1 个主人 QQ 号（陌生人消息会被直接忽略）';
  }
  return null;
}

export interface ValidateQqBridgeDraftInput {
  enabled: boolean;
  mode: QqBridgeMode;
  ownerWhitelistText: string;
  single_bot_qq: string;
  single_group_id: string;
  single_dm_group_map: Record<string, string>;
  multi_group_id: string;
  multi_fallback_bot_qq: string;
  multi_bot_accounts: QqMultiBotAccount[];
  characterNameById?: ReadonlyMap<string, string> | Record<string, string>;
}

export interface QqBridgeDraftValidationResult {
  fieldErrors: Record<string, string>;
  firstErrorField: string | null;
  /** If the first error belongs specifically to one mode panel, indicates which mode to reveal. */
  firstErrorMode: QqBridgeMode | null;
}

function lookupCharName(
  charId: string,
  map?: ReadonlyMap<string, string> | Record<string, string>,
): string {
  if (!map) return charId;
  if (map instanceof Map) {
    return map.get(charId) || charId;
  }
  const rec = map as Record<string, string>;
  return rec[charId] || charId;
}

export function classifyQqBridgeFieldMode(fieldKey: string): QqBridgeMode | null {
  if (
    fieldKey === 'single_bot_qq' ||
    fieldKey === 'single_group_id' ||
    fieldKey.startsWith('single_dm_group:')
  ) {
    return 'single_bot';
  }
  if (
    fieldKey === 'multi_group_id' ||
    fieldKey === 'multi_fallback_bot_qq' ||
    fieldKey.startsWith('multi_bot:')
  ) {
    return 'multi_bot';
  }
  return null;
}

/**
 * Pick the canonical multi-bot account row for a character, preferring an enabled entry
 * if legacy data contains both disabled and enabled rows for the same character_id.
 */
export function pickMultiBotAccountForCharacter(
  accounts: readonly QqMultiBotAccount[],
  characterId: string,
): QqMultiBotAccount {
  const cleanId = characterId.trim();
  const matches = accounts.filter((a) => a.character_id.trim() === cleanId);
  const preferred = matches.find((a) => a.enabled) ?? matches[0];
  if (preferred) {
    return {
      character_id: cleanId,
      bot_qq: preferred.bot_qq,
      enabled: Boolean(preferred.enabled),
    };
  }
  return { character_id: cleanId, bot_qq: '', enabled: false };
}

/**
 * Update a character's multi-bot account row and collapse any duplicate rows for the same
 * character_id into a single deduplicated entry.
 */
export function upsertMultiBotAccountList(
  accounts: readonly QqMultiBotAccount[],
  characterId: string,
  patch: Partial<Pick<QqMultiBotAccount, 'bot_qq' | 'enabled'>>,
): QqMultiBotAccount[] {
  const cleanId = characterId.trim();
  const current = pickMultiBotAccountForCharacter(accounts, cleanId);
  const nextQq = patch.bot_qq !== undefined ? patch.bot_qq : current.bot_qq;
  let nextEnabled = patch.enabled !== undefined ? patch.enabled : current.enabled;
  if (patch.bot_qq !== undefined && patch.enabled === undefined) {
    if (!current.bot_qq.trim() && nextQq.trim()) {
      nextEnabled = true;
    } else if (!nextQq.trim()) {
      nextEnabled = false;
    }
  }
  const updatedRow: QqMultiBotAccount = {
    character_id: cleanId,
    bot_qq: nextQq,
    enabled: nextEnabled,
  };

  const result: QqMultiBotAccount[] = [];
  let inserted = false;
  for (const acc of accounts) {
    if (acc.character_id.trim() === cleanId) {
      if (!inserted) {
        result.push(updatedRow);
        inserted = true;
      }
      continue;
    }
    result.push(acc);
  }
  if (!inserted) {
    result.push(updatedRow);
  }
  return result;
}

/**
 * Full client-side preflight validation mirroring backend `config.py` rules:
 * - Owner whitelist format & required-when-enabled check
 * - Single-bot QQ / family group / per-character DM group format & collision checks
 * - Multi-bot account QQ format, enabled-requires-QQ, and duplicate enabled bot checks
 */
export function validateQqBridgeDraft(
  input: ValidateQqBridgeDraftInput,
): QqBridgeDraftValidationResult {
  const fieldErrors: Record<string, string> = {};
  const setError = (key: string, msg: string | null) => {
    if (msg && !fieldErrors[key]) {
      fieldErrors[key] = msg;
    }
  };

  setError('owner_qq_ids', validateOwnerQqWhitelist(input.ownerWhitelistText, { required: input.enabled }));

  // Single-bot fields
  setError('single_bot_qq', validateOptionalQqId(input.single_bot_qq, '主小号 QQ 号'));

  const cleanSingleGroupId = input.single_group_id.trim();
  setError('single_group_id', validateOptionalQqId(cleanSingleGroupId, '小镇全员家庭群号'));

  const dmGroupOwner = new Map<string, string>();
  for (const [charId, rawGroupId] of Object.entries(input.single_dm_group_map)) {
    const cleanGroup = rawGroupId.trim();
    if (!cleanGroup) continue;
    const fieldKey = `single_dm_group:${charId}`;
    const charName = lookupCharName(charId, input.characterNameById);
    const fmtErr = validateOptionalQqId(cleanGroup, `「${charName}」专属小群号`);
    if (fmtErr) {
      setError(fieldKey, fmtErr);
      continue;
    }
    if (cleanSingleGroupId && cleanGroup === cleanSingleGroupId) {
      setError(fieldKey, '专属小群号不能与「小镇全员家庭群号」相同');
      setError('single_group_id', `不能与「${charName}」的专属小群号相同`);
      continue;
    }
    const existingCharId = dmGroupOwner.get(cleanGroup);
    if (existingCharId && existingCharId !== charId) {
      const existingName = lookupCharName(existingCharId, input.characterNameById);
      setError(
        fieldKey,
        `群号 ${cleanGroup} 已分配给「${existingName}」，每位角色须绑定独立的 2 人小群`,
      );
      setError(
        `single_dm_group:${existingCharId}`,
        `群号 ${cleanGroup} 与「${charName}」冲突，每位角色须绑定独立的 2 人小群`,
      );
    } else {
      dmGroupOwner.set(cleanGroup, charId);
    }
  }

  // Multi-bot fields
  setError('multi_group_id', validateOptionalQqId(input.multi_group_id, '小镇全员家庭群号'));
  setError(
    'multi_fallback_bot_qq',
    validateOptionalQqId(input.multi_fallback_bot_qq, '兜底小号 QQ 号'),
  );

  const enabledCharIds = new Set<string>();
  const enabledBotOwner = new Map<string, string>();
  for (const acc of input.multi_bot_accounts) {
    const charId = acc.character_id.trim();
    if (!charId) continue;
    const fieldKey = `multi_bot:${charId}`;
    const charName = lookupCharName(charId, input.characterNameById);
    const cleanBotQq = acc.bot_qq.trim();

    if (acc.enabled && !cleanBotQq) {
      setError(fieldKey, `已启用「${charName}」的独立小号，请填写对应的 QQ 号`);
      continue;
    }
    if (!cleanBotQq) continue;

    const fmtErr = validateOptionalQqId(cleanBotQq, `「${charName}」小号 QQ 号`);
    if (fmtErr) {
      setError(fieldKey, fmtErr);
      continue;
    }

    if (acc.enabled) {
      if (enabledCharIds.has(charId)) {
        setError(fieldKey, `角色「${charName}」存在重复启用的小号配置`);
        continue;
      }
      enabledCharIds.add(charId);

      const prevCharId = enabledBotOwner.get(cleanBotQq);
      if (prevCharId && prevCharId !== charId) {
        const prevName = lookupCharName(prevCharId, input.characterNameById);
        setError(
          fieldKey,
          `小号 QQ ${cleanBotQq} 已分配给「${prevName}」，多小号模式下不能重复启用同一小号`,
        );
        setError(
          `multi_bot:${prevCharId}`,
          `小号 QQ ${cleanBotQq} 与「${charName}」冲突，不能重复启用同一小号`,
        );
      } else {
        enabledBotOwner.set(cleanBotQq, charId);
      }
    }
  }

  // Prefer surfacing errors in common fields or the currently active mode first
  const keys = Object.keys(fieldErrors);
  if (keys.length === 0) {
    return { fieldErrors, firstErrorField: null, firstErrorMode: null };
  }
  const commonOrActive = keys.find((k) => {
    const m = classifyQqBridgeFieldMode(k);
    return m === null || m === input.mode;
  });
  const firstErrorField = commonOrActive ?? keys[0];
  return {
    fieldErrors,
    firstErrorField,
    firstErrorMode: classifyQqBridgeFieldMode(firstErrorField),
  };
}

/**
 * Detect QQ IDs that appear in both the owner whitelist and configured bot accounts.
 * Backend ignores self-messages (`user_id == bot_qq`), so alerting the user avoids silent drops.
 */
export function detectOwnerBotOverlap(
  ownerIds: readonly string[],
  botQqs: readonly string[],
): string[] {
  const ownerSet = new Set(ownerIds.map((id) => id.trim()).filter(Boolean));
  const overlaps: string[] = [];
  const seen = new Set<string>();
  for (const raw of botQqs) {
    const clean = raw.trim();
    if (clean && ownerSet.has(clean) && !seen.has(clean)) {
      seen.add(clean);
      overlaps.push(clean);
    }
  }
  return overlaps;
}

export interface ReverseWsUrlOptions {
  endpointPath?: string | null;
  apiBaseUrl?: string | null;
  locationOrigin?: string | null;
  localPort?: number;
}

export interface ReverseWsUrls {
  endpointPath: string;
  localUrl: string;
  remoteUrl: string | null;
}

function normalizeEndpointPath(raw?: string | null): string {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return DEFAULT_QQ_WS_ENDPOINT_PATH;
  return trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
}

function convertHttpBaseToWsBase(rawBase: string): string | null {
  const trimmed = rawBase.trim().replace(/\/+$/, '');
  if (!trimmed) return null;
  if (/^https:\/\//i.test(trimmed)) {
    return `wss://${trimmed.slice('https://'.length)}`;
  }
  if (/^http:\/\//i.test(trimmed)) {
    return `ws://${trimmed.slice('http://'.length)}`;
  }
  if (/^wss?:\/\//i.test(trimmed)) {
    return trimmed;
  }
  return null;
}

/**
 * Build both same-host reverse WebSocket URL (`ws://127.0.0.1:8410/...`) and
 * externally-derived `ws(s)://...` URL from `apiBaseUrl` or `locationOrigin`.
 */
export function buildReverseWsUrls(opts: ReverseWsUrlOptions = {}): ReverseWsUrls {
  const endpointPath = normalizeEndpointPath(opts.endpointPath);
  const localPort =
    typeof opts.localPort === 'number' && Number.isInteger(opts.localPort) && opts.localPort > 0
      ? opts.localPort
      : DEFAULT_QQ_LOCAL_PORT;
  const localUrl = `ws://127.0.0.1:${localPort}${endpointPath}`;

  const rawCandidate =
    opts.apiBaseUrl?.trim() ||
    opts.locationOrigin?.trim() ||
    (opts.apiBaseUrl === undefined &&
    opts.locationOrigin === undefined &&
    typeof window !== 'undefined' &&
    window.location?.origin
      ? window.location.origin
      : '');

  let remoteUrl: string | null = null;
  const wsBase = convertHttpBaseToWsBase(rawCandidate);
  if (wsBase) {
    try {
      const parsed = new URL(wsBase);
      if (parsed.hostname) {
        const cleanBase = wsBase.replace(/\/+$/, '');
        remoteUrl = cleanBase.endsWith(endpointPath) ? cleanBase : `${cleanBase}${endpointPath}`;
      }
    } catch {
      remoteUrl = null;
    }
  }

  return { endpointPath, localUrl, remoteUrl };
}

export interface NapcatComposeExampleOptions {
  wsUrl?: string | null;
  mode?: QqBridgeMode;
}

/**
 * Generate a sanitized NapCatQQ Docker Compose example with placeholders only.
 * Never embeds real tokens, real IPs, or real QQ numbers, and binds WebUI strictly to 127.0.0.1.
 */
export function buildNapcatDockerComposeExample(opts: NapcatComposeExampleOptions = {}): string {
  const safeWsUrl =
    opts.wsUrl && /^wss?:\/\/\S+$/i.test(opts.wsUrl.trim())
      ? opts.wsUrl.trim()
      : DEFAULT_LOCAL_QQ_WS_URL;
  const modeNote =
    opts.mode === 'multi_bot'
      ? '# 多小号模式：可复制下方 napcat-char2 段落，为每位角色分配独立端口与数据目录'
      : '# 单小号模式：仅需启动 napcat-main 1 个容器即可服务全部居民';

  const lines = [
    '# NapCatQQ（OneBot v11 协议端）脱敏部署示例',
    modeNote,
    '# 1. 启动后访问 http://127.0.0.1:6099/webui 扫码登录专门准备的 QQ 小号',
    `# 2. 在 WebUI -> 网络配置 -> 新建「Websocket 客户端」：`,
    `#    - URL: ${safeWsUrl}`,
    '#    - Token: <在潮汐小镇本页生成的随机AccessToken>',
    'services:',
    '  napcat-main:',
    '    image: mlikiowa/napcat-docker:latest',
    '    container_name: rp-town-napcat-main',
    '    restart: unless-stopped',
    '    environment:',
    '      - TZ=Asia/Shanghai',
    '      - NAPCAT_UID=1000',
    '      - NAPCAT_GID=1000',
    '    # 安全原则：WebUI 仅绑定本机回环地址，绝不暴露到 0.0.0.0 公网',
    '    ports:',
    '      - "127.0.0.1:6099:6099"',
    '    # 若小镇跑在宿主机 127.0.0.1:8410，Linux 可直接使用 network_mode: host',
    '    # Windows/macOS Docker Desktop 可保留 ports 并把 WS 地址主机改为 host.docker.internal',
    '    extra_hosts:',
    '      - "host.docker.internal:host-gateway"',
    '    volumes:',
    '      - ./napcat-data/main/config:/app/napcat/config',
    '      - ./napcat-data/main/qq:/app/.config/QQ',
  ];

  if (opts.mode === 'multi_bot') {
    lines.push(
      '',
      '  # 第 2 个角色小号示例（按需取消注释并更换本机 WebUI 端口与持久化目录）',
      '  # napcat-char2:',
      '  #   image: mlikiowa/napcat-docker:latest',
      '  #   container_name: rp-town-napcat-char2',
      '  #   restart: unless-stopped',
      '  #   environment:',
      '  #     - TZ=Asia/Shanghai',
      '  #   ports:',
      '  #     - "127.0.0.1:6100:6099"',
      '  #   extra_hosts:',
      '  #     - "host.docker.internal:host-gateway"',
      '  #   volumes:',
      '  #     - ./napcat-data/char2/config:/app/napcat/config',
      '  #     - ./napcat-data/char2/qq:/app/.config/QQ',
    );
  }

  return lines.join('\n');
}

/**
 * Copy text to clipboard using async Clipboard API with a safe execCommand('copy')
 * fallback for non-HTTPS LAN/IP origins.
 */
export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text) return false;

  if (
    typeof navigator !== 'undefined' &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback (e.g. non-HTTPS HTTP LAN origin)
    }
  }

  if (typeof document === 'undefined' || !document.body) {
    return false;
  }

  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.setAttribute('aria-hidden', 'true');
  textarea.style.position = 'fixed';
  textarea.style.top = '-9999px';
  textarea.style.left = '-9999px';
  textarea.style.opacity = '0';

  const prevActive = document.activeElement as HTMLElement | null;
  document.body.appendChild(textarea);
  try {
    textarea.focus({ preventScroll: true });
    textarea.select();
    textarea.setSelectionRange(0, text.length);
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    document.body.removeChild(textarea);
    if (prevActive && typeof prevActive.focus === 'function') {
      try {
        prevActive.focus({ preventScroll: true });
      } catch {
        // ignore focus restore failure
      }
    }
  }
}

export function formatQqBridgeRelativeTime(
  isoString: string | null | undefined,
  nowMs = Date.now(),
): string {
  if (!isoString || !isoString.trim()) return '—';
  const parsedMs = Date.parse(isoString);
  if (!Number.isFinite(parsedMs)) return isoString;
  const diffSec = Math.floor((nowMs - parsedMs) / 1000);
  if (diffSec < 0) return '刚刚';
  if (diffSec < 15) return '刚刚';
  if (diffSec < 60) return `${diffSec} 秒前`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin} 分钟前`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour} 小时前`;
  const dt = new Date(parsedMs);
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  const hh = String(dt.getHours()).padStart(2, '0');
  const mi = String(dt.getMinutes()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${mi}`;
}

export interface CanonicalQqBridgeSnapshotInput {
  config: QqBridgeConfig;
  ownerWhitelistText: string;
  manualAccessToken: string;
  clearAccessToken: boolean;
}

/**
 * Deterministic canonical snapshot for dirty-state detection in QqBridgeSettingsPanel.
 */
export function buildCanonicalQqBridgeSnapshot(input: CanonicalQqBridgeSnapshotInput): string {
  const { config, ownerWhitelistText, manualAccessToken, clearAccessToken } = input;
  const parsedOwners = parseOwnerQqWhitelist(ownerWhitelistText);
  const normalizedDmMap = Object.entries(config.single_dm_group_map)
    .map(([cid, gid]) => [cid.trim(), gid.trim()] as const)
    .filter(([cid, gid]) => cid !== '' && gid !== '')
    .sort(([a], [b]) => a.localeCompare(b));

  const normalizedMultiAccounts = config.multi_bot_accounts
    .map((acc) => ({
      character_id: acc.character_id.trim(),
      bot_qq: acc.bot_qq.trim(),
      enabled: Boolean(acc.enabled),
    }))
    .filter((acc) => acc.character_id !== '' && (acc.bot_qq !== '' || acc.enabled))
    .sort((a, b) => a.character_id.localeCompare(b.character_id));

  return JSON.stringify({
    enabled: Boolean(config.enabled),
    mode: config.mode,
    owner_qq_ids: parsedOwners.validIds,
    owner_invalid_tokens: parsedOwners.invalidTokens,
    manual_access_token: manualAccessToken.trim(),
    clear_access_token: Boolean(clearAccessToken),
    single_bot_qq: config.single_bot_qq.trim(),
    single_dm_group_map: normalizedDmMap,
    single_group_id: config.single_group_id.trim(),
    single_default_char_id: config.single_default_char_id.trim(),
    single_allow_private_switch: Boolean(config.single_allow_private_switch),
    multi_bot_accounts: normalizedMultiAccounts,
    multi_group_id: config.multi_group_id.trim(),
    multi_fallback_bot_qq: config.multi_fallback_bot_qq.trim(),
    receive_images: Boolean(config.receive_images),
    send_images: Boolean(config.send_images),
    send_voice: Boolean(config.send_voice),
    suppress_ntfy_on_delivered: Boolean(config.suppress_ntfy_on_delivered),
    bypass_same_room_guard: Boolean(config.bypass_same_room_guard),
    require_at_in_group: Boolean(config.require_at_in_group),
    prefix_in_group: Boolean(config.prefix_in_group),
    prefix_in_dm: Boolean(config.prefix_in_dm),
  });
}
