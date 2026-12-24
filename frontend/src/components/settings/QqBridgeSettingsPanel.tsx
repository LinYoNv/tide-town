import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  Eye,
  EyeOff,
  KeyRound,
  Link2,
  Loader2,
  MessageSquare,
  RefreshCw,
  RotateCcw,
  Save,
  Send,
  ShieldCheck,
  Sliders,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import {
  getQqBridgeConfig,
  getQqBridgeGroups,
  getQqBridgeStatus,
  rotateQqBridgeToken,
  sendQqBridgeTestMessage,
  updateQqBridgeConfig,
} from '../../api/qqBridge';
import { api, getApiBase } from '../../lib/api';
import {
  DEFAULT_QQ_BRIDGE_CONFIG,
  DEFAULT_QQ_BRIDGE_RUNTIME,
  DEFAULT_QQ_WS_ENDPOINT_PATH,
  buildCanonicalQqBridgeSnapshot,
  buildNapcatDockerComposeExample,
  buildReverseWsUrls,
  classifyQqBridgeFieldMode,
  copyTextToClipboard,
  detectOwnerBotOverlap,
  formatQqBridgeRelativeTime,
  parseOwnerQqWhitelist,
  pickMultiBotAccountForCharacter,
  upsertMultiBotAccountList,
  validateQqBridgeDraft,
  validateRequiredQqId,
} from '../../lib/qqBridgeHelpers';
import type {
  QqBridgeConfig,
  QqBridgeConfigResponse,
  QqBridgeConfigUpdatePayload,
  QqBridgeGroupItem,
  QqBridgeMode,
  QqBridgeRuntime,
  QqBridgeTestSendTargetType,
  QqMultiBotAccount,
} from '../../lib/qqBridgeTypes';
import type { Character } from '../../lib/types';
import { useAppStore } from '../../stores/appStore';
import { DisclosureSection } from '../ui/DisclosureSection';

const CARD_CLS =
  'rounded-3xl border border-[#E8E0D5] bg-white p-4 sm:p-6 shadow-[0_2px_14px_rgba(44,37,32,0.04)] space-y-4 min-w-0';
const INSET_CLS =
  'rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2]/80 p-3.5 sm:p-4 space-y-3 min-w-0';
const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-w-0 min-h-[44px] rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-sm text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] disabled:bg-[#F3EFE9] disabled:text-[#9C8F84]';
const INPUT_ERR_CLS =
  'border-[#D96B66] bg-[#FFFBFB] focus:border-[#B53D37]';

const NUMERIC_INPUT_PROPS = {
  type: 'text' as const,
  inputMode: 'numeric' as const,
  autoCorrect: 'off',
  autoCapitalize: 'none',
  spellCheck: false,
};

interface CapabilityToggleOption {
  key:
    | 'receive_images'
    | 'send_images'
    | 'send_voice'
    | 'suppress_ntfy_on_delivered'
    | 'bypass_same_room_guard'
    | 'require_at_in_group'
    | 'prefix_in_group'
    | 'prefix_in_dm';
  label: string;
  description: string;
  badge?: string;
}

const CAPABILITY_OPTIONS: readonly CapabilityToggleOption[] = [
  {
    key: 'receive_images',
    label: '接收 QQ 图片',
    description: '你在 QQ 发送的照片或截图会自动下载并转交居民查看（内网地址已做 SSRF 拦截）。',
  },
  {
    key: 'send_images',
    label: '发送小镇生图 / 自拍到 QQ',
    description: '居民在手机频道生成图片或自拍后，自动同步发图到对应 QQ 窗口。',
  },
  {
    key: 'send_voice',
    label: '发送 QQ 语音条（TTS）',
    description: '开启角色 TTS 语音后，同步以 QQ 语音条发送（需 NapCat 容器具备 ffmpeg）。',
  },
  {
    key: 'suppress_ntfy_on_delivered',
    label: 'QQ 送达主动消息后静默 ntfy',
    description: '主动消息成功送达 QQ 后跳过 ntfy 推送，避免手机响两遍；QQ 未连通时仍会自动回退 ntfy。',
    badge: '防双重响铃',
  },
  {
    key: 'bypass_same_room_guard',
    label: 'QQ 聊天跳过同屋拦截',
    description: '出门在外时即使小镇里主角与居民同处一室，也允许通过 QQ 手机频道直接对话。',
  },
  {
    key: 'require_at_in_group',
    label: '群聊需 @ 小号才触发回复',
    description: '大群防刷屏选项；如果只建了「2 人专属小群」或纯小镇家庭群，建议保持关闭。',
  },
  {
    key: 'prefix_in_group',
    label: '群聊消息显示角色名前缀',
    description: '单小号在全员家庭群替多位居民发言时，在开头标注【角色名】方便一眼区分。',
  },
  {
    key: 'prefix_in_dm',
    label: '专属小群 / 私聊显示角色名前缀',
    description: '专属 2 人小群或多小号一对一私聊通常无需前缀；仅在希望每条都标名字时开启。',
  },
];

function ToggleSwitch({
  id,
  checked,
  onChange,
  label,
  testId,
  disabled = false,
}: {
  id: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  testId?: string;
  disabled?: boolean;
}) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      data-testid={testId}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`min-h-[44px] min-w-[48px] inline-flex items-center justify-center shrink-0 rounded-xl cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${FOCUS_RING_CLS}`}
    >
      <span
        aria-hidden="true"
        className={`relative inline-flex h-7 w-12 items-center rounded-full border p-0.5 motion-safe:transition-colors ${
          checked
            ? 'border-[#B35B3D] bg-[#C86D4E]'
            : 'border-[#D5C9B9] bg-[#E8E0D5]'
        }`}
      >
        <span
          className={`inline-block h-5 w-5 rounded-full bg-white shadow-xs motion-safe:transition-transform ${
            checked ? 'translate-x-5' : 'translate-x-0'
          }`}
        />
      </span>
    </button>
  );
}

function CopyButton({
  text,
  label,
  copiedLabel = '已复制',
  announceSubject,
  onAnnounce,
  testId,
  variant = 'secondary',
}: {
  text: string;
  label: string;
  copiedLabel?: string;
  announceSubject: string;
  onAnnounce: (msg: string) => void;
  testId?: string;
  variant?: 'secondary' | 'accent';
}) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle');
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) clearTimeout(timerRef.current);
    };
  }, []);

  const handleCopy = async () => {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    const ok = await copyTextToClipboard(text);
    if (ok) {
      setStatus('copied');
      onAnnounce(`已复制${announceSubject}`);
    } else {
      setStatus('failed');
      onAnnounce(`复制${announceSubject}失败，请手动选中复制`);
    }
    timerRef.current = setTimeout(() => {
      setStatus('idle');
      timerRef.current = null;
    }, 2200);
  };

  const baseCls =
    variant === 'accent'
      ? 'border-[#C86D4E] bg-[#C86D4E] text-white hover:bg-[#B35B3D]'
      : status === 'copied'
        ? 'border-[#BBD6C4] bg-[#EEF5F0] text-[#355A44]'
        : status === 'failed'
          ? 'border-[#E8B8B5] bg-[#FDF0EF] text-[#9E2F2A]'
          : 'border-[#DDD3C5] bg-white text-[#4A4038] hover:border-[#D9A791] hover:bg-[#FCF7F2]';

  return (
    <button
      type="button"
      data-testid={testId}
      onClick={() => void handleCopy()}
      className={`min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-medium shrink-0 whitespace-nowrap motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${baseCls}`}
    >
      {status === 'copied' ? (
        <Check className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      ) : status === 'failed' ? (
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      ) : (
        <Copy className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      )}
      <span>
        {status === 'copied' ? copiedLabel : status === 'failed' ? '复制失败' : label}
      </span>
    </button>
  );
}

export function QqBridgeSettingsPanel() {
  const storeCharacters = useAppStore((s) => s.characters);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const idPrefix = useId();
  const formId = `${idPrefix}-qq-bridge-form`;

  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [copyAnnouncement, setCopyAnnouncement] = useState('');
  const announceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const announceCopy = useCallback((msg: string) => {
    if (announceTimerRef.current !== null) {
      clearTimeout(announceTimerRef.current);
      announceTimerRef.current = null;
    }
    setCopyAnnouncement('');
    requestAnimationFrame(() => {
      setCopyAnnouncement(msg);
      announceTimerRef.current = setTimeout(() => {
        setCopyAnnouncement('');
        announceTimerRef.current = null;
      }, 2600);
    });
  }, []);

  useEffect(() => {
    return () => {
      if (announceTimerRef.current !== null) {
        clearTimeout(announceTimerRef.current);
      }
    };
  }, []);

  const [serverMeta, setServerMeta] = useState<QqBridgeConfigResponse | null>(null);
  const [wsEndpointPath, setWsEndpointPath] = useState<string>(DEFAULT_QQ_WS_ENDPOINT_PATH);
  const [runtime, setRuntime] = useState<QqBridgeRuntime>(DEFAULT_QQ_BRIDGE_RUNTIME);
  const [draft, setDraft] = useState<QqBridgeConfig>(DEFAULT_QQ_BRIDGE_CONFIG);
  const [ownerWhitelistText, setOwnerWhitelistText] = useState<string>('');

  // Access Token management state
  const [rotatingToken, setRotatingToken] = useState(false);
  const [confirmRotateOpen, setConfirmRotateOpen] = useState(false);
  const [rotatedTokenPlaintext, setRotatedTokenPlaintext] = useState<string | null>(null);
  const [showRotatedToken, setShowRotatedToken] = useState(true);
  const [manualAccessToken, setManualAccessToken] = useState('');
  const [showManualToken, setShowManualToken] = useState(false);
  const [clearAccessToken, setClearAccessToken] = useState(false);

  // Runtime refresh & group fetch state
  const [refreshingStatus, setRefreshingStatus] = useState(false);
  const [fetchingGroups, setFetchingGroups] = useState(false);
  const [fetchedGroups, setFetchedGroups] = useState<QqBridgeGroupItem[]>([]);
  const [fetchedGroupsBotQq, setFetchedGroupsBotQq] = useState<string>('');
  const [groupsFetchNotice, setGroupsFetchNotice] = useState<string | null>(null);

  // Characters
  const [characters, setCharacters] = useState<Character[]>(storeCharacters);

  // Field validation errors (shown only on blur or submit; cleared immediately on input fix)
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const fieldRefs = useRef<Record<string, HTMLElement | null>>({});
  const crossModeSwitchBtnRef = useRef<HTMLButtonElement | null>(null);

  // Online test send state
  const [testOpen, setTestOpen] = useState(false);
  const [testBotQq, setTestBotQq] = useState('');
  const [testTargetType, setTestTargetType] = useState<QqBridgeTestSendTargetType>('private');
  const [testTargetId, setTestTargetId] = useState('');
  const [testTargetEdited, setTestTargetEdited] = useState(false);
  const [testMessage, setTestMessage] = useState('');
  const [testTargetError, setTestTargetError] = useState<string | null>(null);
  const [sendingTest, setSendingTest] = useState(false);
  const [testResult, setTestResult] = useState<{
    ok: boolean;
    message: string;
  } | null>(null);
  const testTargetInputRef = useRef<HTMLInputElement | null>(null);

  const registerFieldRef = useCallback((key: string) => {
    return (el: HTMLElement | null) => {
      if (el) {
        fieldRefs.current[key] = el;
      } else {
        delete fieldRefs.current[key];
      }
    };
  }, []);

  const hydrateFromResponse = useCallback((res: QqBridgeConfigResponse) => {
    setServerMeta(res);
    setWsEndpointPath(res.ws_endpoint_path || DEFAULT_QQ_WS_ENDPOINT_PATH);
    setRuntime(res.runtime);
    setDraft(res.config);
    setOwnerWhitelistText(res.config.owner_qq_ids.join('\n'));
    setManualAccessToken('');
    setShowManualToken(false);
    setClearAccessToken(false);
    setConfirmRotateOpen(false);
    setFieldErrors({});
  }, []);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const [cfgRes, charsList] = await Promise.all([
        getQqBridgeConfig(),
        api.getCharacters().catch(() => [] as Character[]),
      ]);
      hydrateFromResponse(cfgRes);
      if (charsList.length > 0) {
        setCharacters(charsList);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : '加载 QQ 手机桥接配置失败';
      setLoadError(message);
      pushApiError(err, '加载 QQ 手机桥接配置失败');
    } finally {
      setLoading(false);
    }
  }, [hydrateFromResponse, pushApiError]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const effectiveCharacters = characters.length > 0 ? characters : storeCharacters;

  const enabledCharacters = useMemo(() => {
    return [...effectiveCharacters]
      .filter((c) => c.enabled !== false)
      .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0));
  }, [effectiveCharacters]);

  const characterNameById = useMemo(() => {
    const map = new Map<string, string>();
    for (const c of effectiveCharacters) {
      map.set(c.id, c.name);
    }
    return map;
  }, [effectiveCharacters]);

  // Include disabled/removed characters that have stored or edited bindings (deduplicated,
  // retained from serverMeta so clearing an input never unmounts the row mid-edit).
  const singleModeCharacters = useMemo(() => {
    const seen = new Set(enabledCharacters.map((c) => c.id));
    const extras: Array<{ id: string; name: string; isInactive: boolean }> = [];
    const addInactive = (cid: string) => {
      const cleanId = cid.trim();
      if (!cleanId || seen.has(cleanId)) return;
      seen.add(cleanId);
      extras.push({ id: cleanId, name: characterNameById.get(cleanId) ?? cleanId, isInactive: true });
    };
    if (serverMeta?.config.single_dm_group_map) {
      for (const [cid, gid] of Object.entries(serverMeta.config.single_dm_group_map)) {
        if (gid.trim() !== '') addInactive(cid);
      }
    }
    for (const [cid, gid] of Object.entries(draft.single_dm_group_map)) {
      if (gid.trim() !== '') addInactive(cid);
    }
    return [
      ...enabledCharacters.map((c) => ({ id: c.id, name: c.name, isInactive: false })),
      ...extras,
    ];
  }, [enabledCharacters, serverMeta, draft.single_dm_group_map, characterNameById]);

  const multiModeCharacters = useMemo(() => {
    const seen = new Set(enabledCharacters.map((c) => c.id));
    const extras: Array<{ id: string; name: string; isInactive: boolean }> = [];
    const addInactive = (cid: string) => {
      const cleanId = cid.trim();
      if (!cleanId || seen.has(cleanId)) return;
      seen.add(cleanId);
      extras.push({ id: cleanId, name: characterNameById.get(cleanId) ?? cleanId, isInactive: true });
    };
    if (serverMeta?.config.multi_bot_accounts) {
      for (const acc of serverMeta.config.multi_bot_accounts) {
        if (acc.bot_qq.trim() !== '' || acc.enabled) addInactive(acc.character_id);
      }
    }
    for (const acc of draft.multi_bot_accounts) {
      if (acc.bot_qq.trim() !== '' || acc.enabled) addInactive(acc.character_id);
    }
    return [
      ...enabledCharacters.map((c) => ({ id: c.id, name: c.name, isInactive: false })),
      ...extras,
    ];
  }, [enabledCharacters, serverMeta, draft.multi_bot_accounts, characterNameById]);

  const parsedOwners = useMemo(
    () => parseOwnerQqWhitelist(ownerWhitelistText),
    [ownerWhitelistText],
  );

  // Auto-prefill test target ID from owner whitelist / group ID while user hasn't manually edited it
  useEffect(() => {
    if (testTargetEdited) return;
    if (testTargetType === 'private') {
      const firstOwner = parsedOwners.validIds[0] ?? '';
      setTestTargetId(firstOwner);
    } else {
      const defaultGroup =
        (draft.mode === 'single_bot' ? draft.single_group_id : draft.multi_group_id).trim() ||
        Object.values(draft.single_dm_group_map).find((g) => g.trim())?.trim() ||
        '';
      setTestTargetId(defaultGroup);
    }
  }, [
    testTargetEdited,
    testTargetType,
    parsedOwners.validIds,
    draft.mode,
    draft.single_group_id,
    draft.multi_group_id,
    draft.single_dm_group_map,
  ]);

  const onlineBotMap = useMemo(() => {
    const map = new Map(runtime.connected_bots.map((b) => [b.bot_qq, b]));
    return map;
  }, [runtime.connected_bots]);

  // Reset stale testBotQq if that bot goes offline or disconnects after token rotation
  useEffect(() => {
    if (testBotQq && !onlineBotMap.has(testBotQq)) {
      setTestBotQq('');
    }
  }, [testBotQq, onlineBotMap]);

  const groupNameById = useMemo(() => {
    const map = new Map(fetchedGroups.map((g) => [g.group_id, g]));
    return map;
  }, [fetchedGroups]);

  const wsUrls = useMemo(() => {
    const apiBase = getApiBase();
    const locationOrigin = typeof window !== 'undefined' ? window.location.origin : '';
    return buildReverseWsUrls({
      endpointPath: wsEndpointPath,
      apiBaseUrl: apiBase || undefined,
      locationOrigin: locationOrigin || undefined,
    });
  }, [wsEndpointPath]);

  const dockerComposeExample = useMemo(
    () =>
      buildNapcatDockerComposeExample({
        wsUrl: wsUrls.localUrl,
        mode: draft.mode,
      }),
    [wsUrls.localUrl, draft.mode],
  );

  const configuredBotQqs = useMemo(() => {
    if (draft.mode === 'single_bot') {
      return draft.single_bot_qq.trim() ? [draft.single_bot_qq.trim()] : [];
    }
    const list: string[] = [];
    for (const acc of draft.multi_bot_accounts) {
      if (acc.enabled && acc.bot_qq.trim()) list.push(acc.bot_qq.trim());
    }
    if (draft.multi_fallback_bot_qq.trim()) {
      list.push(draft.multi_fallback_bot_qq.trim());
    }
    return list;
  }, [draft.mode, draft.single_bot_qq, draft.multi_bot_accounts, draft.multi_fallback_bot_qq]);

  const ownerBotOverlaps = useMemo(
    () => detectOwnerBotOverlap(parsedOwners.validIds, configuredBotQqs),
    [parsedOwners.validIds, configuredBotQqs],
  );

  const savedSnapshot = useMemo(() => {
    if (!serverMeta) return '';
    return buildCanonicalQqBridgeSnapshot({
      config: serverMeta.config,
      ownerWhitelistText: serverMeta.config.owner_qq_ids.join('\n'),
      manualAccessToken: '',
      clearAccessToken: false,
    });
  }, [serverMeta]);

  const currentSnapshot = useMemo(() => {
    if (!serverMeta) return '';
    return buildCanonicalQqBridgeSnapshot({
      config: draft,
      ownerWhitelistText,
      manualAccessToken,
      clearAccessToken,
    });
  }, [serverMeta, draft, ownerWhitelistText, manualAccessToken, clearAccessToken]);

  const isDirty = Boolean(serverMeta) && currentSnapshot !== savedSnapshot;

  useEffect(() => {
    if (isDirty) {
      setSavedNotice(null);
    }
  }, [isDirty]);

  const runDraftValidation = useCallback(
    (overrides?: {
      enabled?: boolean;
      mode?: QqBridgeMode;
      ownerWhitelistText?: string;
      single_bot_qq?: string;
      single_group_id?: string;
      single_dm_group_map?: Record<string, string>;
      multi_group_id?: string;
      multi_fallback_bot_qq?: string;
      multi_bot_accounts?: QqMultiBotAccount[];
    }) => {
      return validateQqBridgeDraft({
        enabled: overrides?.enabled ?? draft.enabled,
        mode: overrides?.mode ?? draft.mode,
        ownerWhitelistText: overrides?.ownerWhitelistText ?? ownerWhitelistText,
        single_bot_qq: overrides?.single_bot_qq ?? draft.single_bot_qq,
        single_group_id: overrides?.single_group_id ?? draft.single_group_id,
        single_dm_group_map: overrides?.single_dm_group_map ?? draft.single_dm_group_map,
        multi_group_id: overrides?.multi_group_id ?? draft.multi_group_id,
        multi_fallback_bot_qq: overrides?.multi_fallback_bot_qq ?? draft.multi_fallback_bot_qq,
        multi_bot_accounts: overrides?.multi_bot_accounts ?? draft.multi_bot_accounts,
        characterNameById,
      });
    },
    [draft, ownerWhitelistText, characterNameById],
  );

  /** Clear any currently visible field errors that have now been fixed during input. */
  const reconcileExistingErrors = useCallback(
    (overrides?: Parameters<typeof runDraftValidation>[0]) => {
      setFieldErrors((prev) => {
        const existingKeys = Object.keys(prev);
        if (existingKeys.length === 0) return prev;
        const fresh = runDraftValidation(overrides).fieldErrors;
        let changed = false;
        const next: Record<string, string> = {};
        for (const key of existingKeys) {
          if (fresh[key]) {
            next[key] = fresh[key];
            if (fresh[key] !== prev[key]) changed = true;
          } else {
            changed = true;
          }
        }
        return changed ? next : prev;
      });
    },
    [runDraftValidation],
  );

  /** Validate a single field on blur (and also refresh any already-shown sibling conflict errors). */
  const validateFieldOnBlur = useCallback(
    (fieldKey: string) => {
      const fresh = runDraftValidation().fieldErrors;
      setFieldErrors((prev) => {
        const next = { ...prev };
        if (fresh[fieldKey]) {
          next[fieldKey] = fresh[fieldKey];
        } else {
          delete next[fieldKey];
        }
        // Clear any previously shown error that is now resolved
        for (const key of Object.keys(next)) {
          if (!fresh[key]) {
            delete next[key];
          }
        }
        return next;
      });
    },
    [runDraftValidation],
  );

  const handleRefreshStatus = async () => {
    if (refreshingStatus) return;
    setRefreshingStatus(true);
    try {
      const status = await getQqBridgeStatus();
      setRuntime(status.runtime);
      if (status.ws_endpoint_path) {
        setWsEndpointPath(status.ws_endpoint_path);
      }
      pushToast({
        type: 'info',
        message:
          status.runtime.connected_bots.length > 0
            ? `已刷新：当前在线 ${status.runtime.connected_bots.length} 个小号`
            : '已刷新：暂无协议端连入',
      });
    } catch (err) {
      pushApiError(err, '刷新 QQ 桥接状态失败');
    } finally {
      setRefreshingStatus(false);
    }
  };

  const handleRotateToken = async () => {
    if (rotatingToken) return;
    setRotatingToken(true);
    setConfirmRotateOpen(false);
    try {
      const res = await rotateQqBridgeToken();
      setRotatedTokenPlaintext(res.access_token);
      setShowRotatedToken(true);
      setManualAccessToken('');
      setShowManualToken(false);
      setClearAccessToken(false);
      setTestBotQq('');
      // Backend immediately disconnects existing OneBot WS sessions (close 4403) on rotate
      setRuntime((prev) => ({ ...prev, connected_bots: [] }));
      setDraft((prev) => ({
        ...prev,
        has_access_token: res.has_access_token,
        access_token_hint: res.access_token_hint,
      }));
      setServerMeta((prev) =>
        prev
          ? {
              ...prev,
              config: {
                ...prev.config,
                has_access_token: res.has_access_token,
                access_token_hint: res.access_token_hint,
              },
            }
          : prev,
      );
      void getQqBridgeStatus()
        .then((status) => {
          setRuntime(status.runtime);
        })
        .catch(() => {
          // Best-effort refresh; connected_bots already cleared above
        });
      pushToast({
        type: 'success',
        message: '已生成新的随机 Access Token，旧连接已断开，请立即复制到 NapCat 配置中',
      });
    } catch (err) {
      pushApiError(err, '生成随机 Access Token 失败');
    } finally {
      setRotatingToken(false);
    }
  };

  const handleFetchGroups = async (preferredBotQq?: string) => {
    if (fetchingGroups) return;
    setFetchingGroups(true);
    setGroupsFetchNotice(null);
    try {
      const targetBot = preferredBotQq?.trim() || undefined;
      const res = await getQqBridgeGroups(targetBot);
      setFetchedGroups(res.groups);
      setFetchedGroupsBotQq(res.bot_qq);
      setGroupsFetchNotice(
        res.groups.length > 0
          ? `已从小号 ${res.bot_qq} 拉取 ${res.groups.length} 个群，下方可直接下拉快选`
          : `小号 ${res.bot_qq} 暂未加入任何 QQ 群`,
      );
    } catch (err) {
      pushApiError(err, '拉取小号群列表失败（请确认协议端已连入）');
    } finally {
      setFetchingGroups(false);
    }
  };

  const updateSingleDmGroup = (charId: string, value: string) => {
    const nextMap = { ...draft.single_dm_group_map, [charId]: value };
    setDraft((prev) => ({ ...prev, single_dm_group_map: nextMap }));
    reconcileExistingErrors({ single_dm_group_map: nextMap });
  };

  const getMultiBotAccount = useCallback(
    (charId: string): QqMultiBotAccount =>
      pickMultiBotAccountForCharacter(draft.multi_bot_accounts, charId),
    [draft.multi_bot_accounts],
  );

  const upsertMultiBotAccount = (
    charId: string,
    patch: Partial<Pick<QqMultiBotAccount, 'bot_qq' | 'enabled'>>,
  ) => {
    const nextAccounts = upsertMultiBotAccountList(draft.multi_bot_accounts, charId, patch);
    setDraft((prev) => ({ ...prev, multi_bot_accounts: nextAccounts }));
    reconcileExistingErrors({ multi_bot_accounts: nextAccounts });
  };

  const handleResetDraft = () => {
    if (!serverMeta) return;
    hydrateFromResponse(serverMeta);
    setSavedNotice(null);
  };

  const handleSave = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();
    if (!serverMeta || !isDirty || saving) return;

    const validation = runDraftValidation();
    if (validation.firstErrorField) {
      setFieldErrors(validation.fieldErrors);
      const firstKey = validation.firstErrorField;
      const firstMsg = validation.fieldErrors[firstKey];

      if (validation.firstErrorMode && validation.firstErrorMode !== draft.mode) {
        const otherLabel =
          validation.firstErrorMode === 'single_bot' ? '单小号多人模式' : '多小号独立模式';
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: `另一模式（${otherLabel}）存在未修正的配置错误：${firstMsg}`,
        });
        // Never silently overwrite draft.mode; move focus to the explicit "switch to fix" button
        requestAnimationFrame(() => {
          const btn = crossModeSwitchBtnRef.current;
          btn?.focus();
          btn?.scrollIntoView({ behavior: 'smooth', block: 'center' });
        });
      } else {
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: firstMsg || '请检查 QQ 桥接配置中的格式或冲突项',
        });
        const el = fieldRefs.current[firstKey];
        el?.focus();
        el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
      return;
    }

    const cleanDmMap: Record<string, string> = {};
    for (const [cid, gid] of Object.entries(draft.single_dm_group_map)) {
      const cleanCid = cid.trim();
      const cleanGid = gid.trim();
      if (cleanCid && cleanGid) {
        cleanDmMap[cleanCid] = cleanGid;
      }
    }

    // Deduplicate and order multi_bot_accounts deterministically by UI character display order
    const orderByCharId = new Map(multiModeCharacters.map((c, idx) => [c.id, idx]));
    const dedupMultiByChar = new Map<string, QqMultiBotAccount>();
    for (const acc of draft.multi_bot_accounts) {
      const cleanCid = acc.character_id.trim();
      const cleanQq = acc.bot_qq.trim();
      if (!cleanCid || !cleanQq) continue;
      const prev = dedupMultiByChar.get(cleanCid);
      if (!prev || (!prev.enabled && acc.enabled)) {
        dedupMultiByChar.set(cleanCid, {
          character_id: cleanCid,
          bot_qq: cleanQq,
          enabled: Boolean(acc.enabled),
        });
      }
    }
    const cleanMultiAccounts: QqMultiBotAccount[] = Array.from(dedupMultiByChar.values()).sort(
      (a, b) => {
        const rankA = orderByCharId.get(a.character_id) ?? Number.MAX_SAFE_INTEGER;
        const rankB = orderByCharId.get(b.character_id) ?? Number.MAX_SAFE_INTEGER;
        if (rankA !== rankB) return rankA - rankB;
        return a.character_id.localeCompare(b.character_id);
      },
    );

    const payload: QqBridgeConfigUpdatePayload = {
      enabled: draft.enabled,
      mode: draft.mode,
      owner_qq_ids: parsedOwners.validIds,
      single_bot_qq: draft.single_bot_qq.trim(),
      single_dm_group_map: cleanDmMap,
      single_group_id: draft.single_group_id.trim(),
      single_default_char_id: draft.single_default_char_id.trim(),
      single_allow_private_switch: draft.single_allow_private_switch,
      multi_bot_accounts: cleanMultiAccounts,
      multi_group_id: draft.multi_group_id.trim(),
      multi_fallback_bot_qq: draft.multi_fallback_bot_qq.trim(),
      receive_images: draft.receive_images,
      send_images: draft.send_images,
      send_voice: draft.send_voice,
      suppress_ntfy_on_delivered: draft.suppress_ntfy_on_delivered,
      bypass_same_room_guard: draft.bypass_same_room_guard,
      require_at_in_group: draft.require_at_in_group,
      prefix_in_group: draft.prefix_in_group,
      prefix_in_dm: draft.prefix_in_dm,
    };

    const trimmedManualToken = manualAccessToken.trim();
    const tokenMutated = Boolean(trimmedManualToken) || clearAccessToken;
    if (trimmedManualToken) {
      payload.access_token = trimmedManualToken;
    } else if (clearAccessToken) {
      payload.clear_access_token = true;
    }

    setSaving(true);
    try {
      const updated = await updateQqBridgeConfig(payload);
      hydrateFromResponse(updated);
      if (tokenMutated) {
        setRotatedTokenPlaintext(null);
      }
      const timeLabel = new Date().toLocaleTimeString('zh-CN', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      });
      setSavedNotice(`已保存并同步状态（${timeLabel}）`);
      pushToast({ type: 'success', message: 'QQ 手机桥接配置已保存生效' });
    } catch (err) {
      pushApiError(err, '保存 QQ 手机桥接配置失败');
    } finally {
      setSaving(false);
    }
  };

  const handleTestSend = async () => {
    if (sendingTest) return;
    const label = testTargetType === 'private' ? '目标 QQ 号' : '目标群号';
    const err = validateRequiredQqId(testTargetId, label);
    if (err) {
      setTestTargetError(err);
      testTargetInputRef.current?.focus();
      return;
    }
    setTestTargetError(null);
    setTestResult(null);
    setSendingTest(true);
    try {
      const res = await sendQqBridgeTestMessage({
        target_type: testTargetType,
        target_id: testTargetId.trim(),
        bot_qq: testBotQq.trim() || null,
        message: testMessage.trim() || undefined,
      });
      if (res.ok) {
        const msgIdHint = res.qq_message_id ? `（消息 ID：${res.qq_message_id}）` : '';
        setTestResult({
          ok: true,
          message: `发送成功！已通过小号 ${res.bot_qq} 发往${testTargetType === 'private' ? '私聊' : '群聊'} ${testTargetId.trim()}${msgIdHint}`,
        });
      } else {
        setTestResult({
          ok: false,
          message: '协议端返回未成功状态，请检查目标 QQ/群号以及协议端日志。',
        });
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : '发送测试消息失败';
      setTestResult({ ok: false, message: msg });
      pushApiError(e, '发送 QQ 测试消息失败');
    } finally {
      setSendingTest(false);
    }
  };

  const connectedCount = runtime.connected_bots.length;
  const activeDmCharName = runtime.active_single_dm_char_id
    ? characterNameById.get(runtime.active_single_dm_char_id) ?? runtime.active_single_dm_char_id
    : null;
  const hasRemoteDistinctUrl = Boolean(wsUrls.remoteUrl && wsUrls.remoteUrl !== wsUrls.localUrl);

  const isSingleDefaultCharInactive = Boolean(
    draft.single_default_char_id &&
      !enabledCharacters.some((c) => c.id === draft.single_default_char_id),
  );

  const otherMode: QqBridgeMode = draft.mode === 'single_bot' ? 'multi_bot' : 'single_bot';
  const hiddenModeErrorEntries = useMemo(
    () =>
      Object.entries(fieldErrors).filter(([key]) => classifyQqBridgeFieldMode(key) === otherMode),
    [fieldErrors, otherMode],
  );

  if (loading) {
    return (
      <div
        data-testid="qq-bridge-settings-loading"
        className={`${CARD_CLS} flex items-center justify-center py-12 text-sm text-[#7D7066]`}
      >
        <Loader2 className="w-4 h-4 mr-2 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
        <span>正在加载 QQ 手机桥接配置…</span>
      </div>
    );
  }

  if (loadError && !serverMeta) {
    return (
      <div
        data-testid="qq-bridge-settings-load-error"
        role="alert"
        className={`${CARD_CLS} flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-[#F3C4C1] bg-[#FDF0EF] text-[#9E2F2A]`}
      >
        <div className="flex items-start gap-2.5 min-w-0">
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-[#C2453F]" aria-hidden="true" />
          <div className="min-w-0 space-y-1">
            <p className="text-sm font-semibold">无法加载 QQ 手机桥接配置</p>
            <p className="text-xs break-words leading-relaxed">{loadError}</p>
          </div>
        </div>
        <button
          type="button"
          data-testid="qq-bridge-retry-load-btn"
          onClick={() => void loadAll()}
          className={`min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#EBC4B5] bg-white px-4 py-2 text-xs font-semibold text-[#9E2F2A] hover:bg-[#FDF5F4] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
        >
          <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
          <span>重试加载</span>
        </button>
      </div>
    );
  }

  return (
    <div data-testid="qq-bridge-settings-panel" className="space-y-4 min-w-0">
      {/* Screen-reader live region outside copy buttons for clipboard feedback */}
      <div role="status" aria-live="polite" className="sr-only">
        {copyAnnouncement}
      </div>

      {loadError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-3 text-xs text-[#9E2F2A]"
        >
          <span className="min-w-0 flex-1 break-words">配置刷新失败：{loadError}</span>
          <button
            type="button"
            onClick={() => void loadAll()}
            className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl border border-[#EBC4B5] bg-white px-3.5 py-2 font-medium hover:bg-[#FDF5F4] cursor-pointer ${FOCUS_RING_CLS}`}
          >
            <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>重试</span>
          </button>
        </div>
      )}

      <form id={formId} onSubmit={(e) => void handleSave(e)} noValidate className="space-y-4 min-w-0">
        {/* ① 顶部状态与总开关卡片 */}
        <section className={CARD_CLS} data-testid="qq-bridge-header-card">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
            <div className="flex items-start gap-3 min-w-0">
              <div
                className={`w-10 h-10 rounded-2xl border flex items-center justify-center shrink-0 ${
                  draft.enabled
                    ? 'bg-[#FCEEE8] border-[#E8BFA9] text-[#B35B3D]'
                    : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#8C7F74]'
                }`}
              >
                <MessageSquare className="w-5 h-5" aria-hidden="true" />
              </div>
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <label
                    htmlFor={`${idPrefix}-qq-enabled`}
                    className="text-base font-semibold text-[#2C2520] cursor-pointer"
                  >
                    启用「QQ 手机桥接」扩展
                  </label>
                  <span
                    className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                      draft.enabled
                        ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                        : 'border-[#E2D9CE] bg-[#F3EFE9] text-[#6E6259]'
                    }`}
                  >
                    {draft.enabled ? '已开启' : '已关闭'}
                  </span>
                  <span
                    data-testid="qq-bridge-connection-badge"
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                      connectedCount > 0
                        ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                        : 'border-[#F0CFA3] bg-[#FEF6EB] text-[#8F4F14]'
                    }`}
                  >
                    <span
                      aria-hidden="true"
                      className={`w-2 h-2 rounded-full ${
                        connectedCount > 0 ? 'bg-[#4D8B64]' : 'bg-[#D38D39]'
                      }`}
                    />
                    <span>
                      {connectedCount > 0
                        ? `已连接 ${connectedCount} 个小号`
                        : '等待协议端连接'}
                    </span>
                  </span>
                </div>
                <p className="text-xs text-[#6E6259] leading-relaxed">
                  通过 OneBot v11 反向 WebSocket（如 NapCatQQ）把小镇的「手机私聊与家庭群」无缝接到真实 QQ，支持图文、语音与主动消息直达，关闭时零后台开销。
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 shrink-0">
              <button
                type="button"
                data-testid="qq-bridge-refresh-status-btn"
                onClick={() => void handleRefreshStatus()}
                disabled={refreshingStatus}
                className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-[#FAF7F2] hover:bg-[#F2ECE3] px-3 py-2 text-xs font-medium text-[#5A4F47] motion-safe:transition-colors cursor-pointer disabled:opacity-60 ${FOCUS_RING_CLS}`}
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${refreshingStatus ? 'motion-safe:animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span>刷新状态</span>
              </button>
              <ToggleSwitch
                id={`${idPrefix}-qq-enabled`}
                testId="qq-bridge-enabled-toggle"
                checked={draft.enabled}
                onChange={(next) => {
                  setDraft((prev) => ({ ...prev, enabled: next }));
                  reconcileExistingErrors({ enabled: next });
                }}
                label="启用 QQ 手机桥接扩展"
              />
            </div>
          </div>

          {/* 实时连接与收发统计条 */}
          <div className={`${INSET_CLS} space-y-2.5`}>
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 text-xs text-[#5A4F47]">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span>
                  收消息 <strong className="font-semibold text-[#2C2520]">{runtime.stats.inbound_messages}</strong>
                </span>
                <span className="text-[#CFC5B8]" aria-hidden="true">·</span>
                <span>
                  发消息 <strong className="font-semibold text-[#2C2520]">{runtime.stats.outbound_messages}</strong>
                </span>
                <span className="text-[#CFC5B8]" aria-hidden="true">·</span>
                <span>
                  发图片 <strong className="font-semibold text-[#2C2520]">{runtime.stats.outbound_images}</strong>
                </span>
                <span className="text-[#CFC5B8]" aria-hidden="true">·</span>
                <span>
                  发语音 <strong className="font-semibold text-[#2C2520]">{runtime.stats.outbound_voices}</strong>
                </span>
              </div>
              {draft.mode === 'single_bot' && activeDmCharName && (
                <span className="text-[11px] text-[#7D7066]">
                  当前私聊活跃角色：<strong className="font-semibold text-[#B35B3D]">{activeDmCharName}</strong>
                </span>
              )}
            </div>

            {connectedCount > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-0.5">
                {runtime.connected_bots.map((bot) => (
                  <span
                    key={bot.bot_qq}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[#CFE3D6] bg-white px-2.5 py-1 text-[11px] text-[#355A44] max-w-full"
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-[#4D8B64] shrink-0" aria-hidden="true" />
                    <span className="font-medium truncate">
                      {bot.nickname ? `${bot.nickname} (${bot.bot_qq})` : bot.bot_qq}
                    </span>
                    <span className="text-[10px] text-[#7D7066] shrink-0">
                      心跳 {formatQqBridgeRelativeTime(bot.last_heartbeat_at || bot.connected_at)}
                    </span>
                  </span>
                ))}
              </div>
            )}

            {runtime.stats.last_error && (
              <div
                role="status"
                className="rounded-xl border border-[#F0CFA3] bg-[#FEF6EB] px-3 py-2 flex items-start gap-2 text-[11px] text-[#8F4F14]"
              >
                <AlertTriangle className="w-3.5 h-3.5 text-[#C97A2B] shrink-0 mt-0.5" aria-hidden="true" />
                <p className="min-w-0 break-words leading-relaxed">
                  最近异常
                  {runtime.stats.last_error_at
                    ? `（${formatQqBridgeRelativeTime(runtime.stats.last_error_at)}）`
                    : ''}
                  ：{runtime.stats.last_error}
                </p>
              </div>
            )}
          </div>

          {draft.enabled && !draft.has_access_token && !manualAccessToken.trim() && (
            <div
              role="status"
              className="rounded-2xl border border-[#F0CFA3] bg-[#FEF6EB] px-3.5 py-2.5 flex items-start gap-2 text-xs text-[#8F4F14]"
            >
              <AlertTriangle className="w-4 h-4 text-[#C97A2B] shrink-0 mt-0.5" aria-hidden="true" />
              <p className="leading-relaxed">
                尚未配置 Access Token：为防止未授权连接，小镇反向 WebSocket 端口默认拒绝空 Token 接入。请先在下方点击「生成随机 Token」。
              </p>
            </div>
          )}
        </section>

        {/* ② 接入与安全卡片（OneBot v11 反向 WebSocket） */}
        <section className={CARD_CLS} data-testid="qq-bridge-connection-card">
          <div>
            <h2 className="flex items-center gap-2 text-sm sm:text-base font-semibold text-[#2C2520]">
              <Link2 className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>接入与安全（OneBot v11 反向 WebSocket）</span>
            </h2>
            <p className="mt-0.5 text-xs text-[#6E6259]">
              把下方反向 WS 地址与 Access Token 填进 NapCatQQ 的「Websocket 客户端」配置，即可自动反连小镇。
            </p>
          </div>

          {/* 反向 WS 地址列表 */}
          <div className={INSET_CLS}>
            <div className="space-y-2.5">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-[#2C2520]">
                    同机部署地址（推荐 · 小镇与 NapCat 在同一台机器）
                  </span>
                  <span className="text-[11px] text-[#7D7066]">低延迟免走公网</span>
                </div>
                <div className="flex flex-col sm:flex-row sm:items-center gap-2">
                  <code
                    data-testid="qq-bridge-local-ws-url"
                    className="flex-1 min-w-0 rounded-xl border border-[#E2D9CE] bg-white px-3 py-2.5 font-mono text-xs text-[#2C2520] break-all select-all"
                  >
                    {wsUrls.localUrl}
                  </code>
                  <CopyButton
                    text={wsUrls.localUrl}
                    label="复制同机地址"
                    announceSubject="同机反向 WS 地址"
                    onAnnounce={announceCopy}
                    testId="qq-bridge-copy-local-ws-btn"
                  />
                </div>
              </div>

              {hasRemoteDistinctUrl && wsUrls.remoteUrl && (
                <div className="space-y-1 pt-2 border-t border-[#EAE2D7]/80">
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <span className="text-xs font-semibold text-[#2C2520]">
                      跨机 / 当前访问入口地址
                    </span>
                    <span className="text-[11px] text-[#7D7066]">
                      若 NapCat 跑在另一台电脑或本机连云服务器时使用
                    </span>
                  </div>
                  <div className="flex flex-col sm:flex-row sm:items-center gap-2">
                    <code
                      data-testid="qq-bridge-remote-ws-url"
                      className="flex-1 min-w-0 rounded-xl border border-[#E2D9CE] bg-white px-3 py-2.5 font-mono text-xs text-[#2C2520] break-all select-all"
                    >
                      {wsUrls.remoteUrl}
                    </code>
                    <CopyButton
                      text={wsUrls.remoteUrl}
                      label="复制当前入口地址"
                      announceSubject="当前访问入口反向 WS 地址"
                      onAnnounce={announceCopy}
                      testId="qq-bridge-copy-remote-ws-btn"
                    />
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Access Token 管理 */}
          <div className={INSET_CLS}>
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-semibold text-[#2C2520]">
                    <KeyRound className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                    <span>Access Token（鉴权密钥）</span>
                  </span>
                  {draft.has_access_token && !clearAccessToken ? (
                    <span
                      data-testid="qq-bridge-token-status"
                      className="inline-flex items-center rounded-full border border-[#C9E0CF] bg-[#ECF4EE] px-2 py-0.5 text-[11px] font-medium text-[#355A44]"
                    >
                      已配置{draft.access_token_hint ? `（${draft.access_token_hint}）` : ''}
                    </span>
                  ) : clearAccessToken ? (
                    <span
                      data-testid="qq-bridge-token-status"
                      className="inline-flex items-center rounded-full border border-[#F0CFA3] bg-[#FEF6EB] px-2 py-0.5 text-[11px] font-medium text-[#8F4F14]"
                    >
                      保存后将清空 Token
                    </span>
                  ) : (
                    <span
                      data-testid="qq-bridge-token-status"
                      className="inline-flex items-center rounded-full border border-[#F0CFA3] bg-[#FEF6EB] px-2 py-0.5 text-[11px] font-medium text-[#8F4F14]"
                    >
                      未配置
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-[#7D7066] leading-relaxed">
                  服务端加密存储并采用常量时间比对校验；NapCat 需携带完全一致的 Token 才能建立连接。
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {confirmRotateOpen ? (
                  <>
                    <button
                      type="button"
                      data-testid="qq-bridge-confirm-rotate-btn"
                      disabled={rotatingToken}
                      onClick={() => void handleRotateToken()}
                      className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white px-3.5 py-2 text-xs font-semibold cursor-pointer disabled:opacity-60 ${FOCUS_RING_CLS}`}
                    >
                      {rotatingToken ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>确认重置并生成</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmRotateOpen(false)}
                      className={`min-h-[44px] inline-flex items-center rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-3 py-2 text-xs font-medium text-[#5A4F47] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      取消
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    data-testid="qq-bridge-rotate-token-btn"
                    disabled={rotatingToken}
                    onClick={() => {
                      if (draft.has_access_token) {
                        setConfirmRotateOpen(true);
                      } else {
                        void handleRotateToken();
                      }
                    }}
                    className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3.5 py-2 text-xs font-semibold text-[#9E4528] motion-safe:transition-colors cursor-pointer disabled:opacity-60 ${FOCUS_RING_CLS}`}
                  >
                    {rotatingToken ? (
                      <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>{draft.has_access_token ? '重置随机 Token' : '生成随机 Token'}</span>
                  </button>
                )}
              </div>
            </div>

            {confirmRotateOpen && (
              <p className="text-[11px] text-[#8F4F14] bg-[#FEF6EB] border border-[#F0CFA3] rounded-xl px-3 py-2">
                重置后旧 Token 会立即失效，已连接的 NapCat 协议端需要同步填入新 Token 后重连。
              </p>
            )}

            {/* 新生成的明文 Token 一次性展示盒 */}
            {rotatedTokenPlaintext && (
              <div
                role="status"
                data-testid="qq-bridge-rotated-token-box"
                className="rounded-2xl border border-[#E2A98C] bg-[#FFF6F0] p-3.5 space-y-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-start gap-2 min-w-0">
                    <ShieldCheck className="w-4 h-4 text-[#B35B3D] shrink-0 mt-0.5" aria-hidden="true" />
                    <div className="min-w-0">
                      <p className="text-xs font-semibold text-[#7C391E]">
                        新 Access Token 已立即生效（仅此一次明文显示）
                      </p>
                      <p className="text-[11px] text-[#9A4E31] leading-relaxed">
                        刷新或离开本页面后无法再次查看明文，请立即复制并填入 NapCat「Websocket 客户端」Token 栏。
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    aria-label="关闭一次性 Token 提示"
                    onClick={() => setRotatedTokenPlaintext(null)}
                    className={`min-h-[44px] min-w-[44px] inline-flex items-center justify-center rounded-xl text-[#8C6454] hover:bg-[#FCE6DA] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    <X className="w-4 h-4" aria-hidden="true" />
                  </button>
                </div>

                <div className="flex flex-col sm:flex-row sm:items-center gap-2">
                  <code className="flex-1 min-w-0 rounded-xl border border-[#E8BFA9] bg-white px-3 py-2.5 font-mono text-xs text-[#2C2520] break-all select-all">
                    {showRotatedToken ? rotatedTokenPlaintext : '•'.repeat(Math.min(28, rotatedTokenPlaintext.length))}
                  </code>
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      aria-pressed={showRotatedToken}
                      aria-label={showRotatedToken ? '隐藏明文 Token' : '显示明文 Token'}
                      onClick={() => setShowRotatedToken((v) => !v)}
                      className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-white hover:bg-[#FCF5F0] px-3 py-2 text-xs font-medium text-[#5A4F47] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {showRotatedToken ? (
                        <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>{showRotatedToken ? '隐藏' : '显示'}</span>
                    </button>
                    <CopyButton
                      text={rotatedTokenPlaintext}
                      label="复制 Token"
                      announceSubject="新生成的 Access Token"
                      onAnnounce={announceCopy}
                      variant="accent"
                      testId="qq-bridge-copy-rotated-token-btn"
                    />
                  </div>
                </div>
              </div>
            )}

            {/* 手动覆盖 / 清空 Token */}
            <div className="pt-2 border-t border-[#EAE2D7]/80 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label
                  htmlFor={`${idPrefix}-manual-token`}
                  className="text-xs font-medium text-[#5A4F47]"
                >
                  手动输入 / 覆盖 Access Token（可选，留空保持当前配置不变）
                </label>
                {draft.has_access_token && (
                  <button
                    type="button"
                    data-testid="qq-bridge-clear-token-toggle"
                    aria-pressed={clearAccessToken}
                    onClick={() => {
                      const next = !clearAccessToken;
                      setClearAccessToken(next);
                      if (next) setManualAccessToken('');
                    }}
                    className={`min-h-[44px] inline-flex items-center gap-1 rounded-xl border px-3 py-1.5 text-[11px] font-medium cursor-pointer ${FOCUS_RING_CLS} ${
                      clearAccessToken
                        ? 'border-[#E8B8B5] bg-[#FDF0EF] text-[#9E2F2A]'
                        : 'border-[#DDD3C5] bg-white text-[#6E6259] hover:bg-[#FAF7F2]'
                    }`}
                  >
                    <span>{clearAccessToken ? '已标记清空（点击撤销）' : '保存时清空已有 Token'}</span>
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2">
                <input
                  id={`${idPrefix}-manual-token`}
                  data-testid="qq-bridge-manual-token-input"
                  type={showManualToken ? 'text' : 'password'}
                  autoComplete="new-password"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  disabled={clearAccessToken}
                  value={manualAccessToken}
                  onChange={(e) => {
                    setManualAccessToken(e.target.value);
                    if (e.target.value.trim()) setClearAccessToken(false);
                  }}
                  placeholder={
                    clearAccessToken
                      ? '已标记清空，点击底部保存生效'
                      : '输入自定义高强度密钥（点击底部保存后生效）'
                  }
                  className={`${INPUT_CLS} font-mono text-xs`}
                />
                <button
                  type="button"
                  data-testid="qq-bridge-toggle-manual-token-btn"
                  aria-pressed={showManualToken}
                  aria-label={showManualToken ? '隐藏手动输入的 Token' : '显示手动输入的 Token'}
                  disabled={clearAccessToken}
                  onClick={() => setShowManualToken((v) => !v)}
                  className={`min-h-[44px] min-w-[44px] inline-flex items-center justify-center rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] text-[#5A4F47] shrink-0 cursor-pointer disabled:opacity-50 ${FOCUS_RING_CLS}`}
                >
                  {showManualToken ? (
                    <EyeOff className="w-4 h-4" aria-hidden="true" />
                  ) : (
                    <Eye className="w-4 h-4" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>
          </div>

          {/* 主人 QQ 白名单 */}
          <div className={INSET_CLS}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor={`${idPrefix}-owner-qq-ids`}
                className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-semibold text-[#2C2520]"
              >
                <ShieldCheck className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
                <span>主人 QQ 白名单</span>
                <span className="inline-flex items-center rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2 py-0.5 text-[10px] font-medium text-[#B35B3D]">
                  启用时必填
                </span>
              </label>
              {parsedOwners.validIds.length > 0 && (
                <span className="text-[11px] font-medium text-[#355A44]">
                  已识别 {parsedOwners.validIds.length} 个主人 QQ
                </span>
              )}
            </div>
            <p className="text-[11px] text-[#6E6259] leading-relaxed">
              只有白名单里的 QQ 号能跟居民对话，陌生人消息会被直接忽略。支持每行一个或用逗号分隔。
            </p>
            <textarea
              ref={registerFieldRef('owner_qq_ids')}
              id={`${idPrefix}-owner-qq-ids`}
              data-testid="qq-bridge-owner-whitelist"
              rows={2}
              inputMode="numeric"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              value={ownerWhitelistText}
              onChange={(e) => {
                const nextText = e.target.value;
                setOwnerWhitelistText(nextText);
                reconcileExistingErrors({ ownerWhitelistText: nextText });
              }}
              onBlur={() => validateFieldOnBlur('owner_qq_ids')}
              aria-invalid={Boolean(fieldErrors.owner_qq_ids)}
              aria-describedby={fieldErrors.owner_qq_ids ? `${idPrefix}-err-owner-qq` : undefined}
              placeholder="例如：&#10;10001&#10;10002"
              className={`${INPUT_CLS} font-mono text-xs leading-relaxed resize-y ${
                fieldErrors.owner_qq_ids ? INPUT_ERR_CLS : ''
              }`}
            />
            {fieldErrors.owner_qq_ids && (
              <p
                id={`${idPrefix}-err-owner-qq`}
                role="alert"
                className="text-[11px] text-[#A63530] leading-relaxed"
              >
                {fieldErrors.owner_qq_ids}
              </p>
            )}
            {parsedOwners.validIds.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {parsedOwners.validIds.map((qq) => (
                  <span
                    key={qq}
                    className="inline-flex items-center rounded-full border border-[#E5DBC9] bg-white px-2.5 py-0.5 font-mono text-[11px] text-[#4A4038]"
                  >
                    {qq}
                  </span>
                ))}
              </div>
            )}
            {ownerBotOverlaps.length > 0 && (
              <div
                role="status"
                className="rounded-xl border border-[#F0CFA3] bg-[#FEF6EB] px-3 py-2 flex items-start gap-2 text-[11px] text-[#8F4F14]"
              >
                <AlertTriangle className="w-3.5 h-3.5 text-[#C97A2B] shrink-0 mt-0.5" aria-hidden="true" />
                <span className="min-w-0 flex-1 break-words leading-relaxed">
                  提醒：QQ 号 <code className="font-mono font-semibold break-all">{ownerBotOverlaps.join('、')}</code> 同时出现在主人白名单和机器人小号中。小号自己发出的消息会被自动忽略，建议主人用大号、协议端用专门小号。
                </span>
              </div>
            )}
          </div>
        </section>

        {/* ③ 运行模式切换卡片 */}
        <section className={CARD_CLS} data-testid="qq-bridge-mode-card">
          <fieldset className="space-y-3 min-w-0">
            <legend className="flex items-center gap-2 text-sm sm:text-base font-semibold text-[#2C2520]">
              <Users className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>运行模式与角色路由</span>
            </legend>
            <p className="text-xs text-[#6E6259]">
              根据你准备的 QQ 小号数量二选一，两种模式的配置会分别保留、随时可切。
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {(
                [
                  {
                    value: 'single_bot' as const,
                    title: '单小号多人模式',
                    badge: '推荐 · 1 个小号',
                    desc: '只养 1 个 QQ 小号，用「2 人专属小群」为每位居民建独立聊天窗，也可私聊用 /切 切换角色。',
                  },
                  {
                    value: 'multi_bot' as const,
                    title: '多小号独立模式',
                    badge: '一人一小号',
                    desc: '每位居民绑定独立的 QQ 小号，直接私聊对应小号或在全员家庭群中由本人小号发言。',
                  },
                ] as const
              ).map((opt) => {
                const checked = draft.mode === opt.value;
                return (
                  <label
                    key={opt.value}
                    data-testid={`qq-bridge-mode-${opt.value}`}
                    className={`relative flex items-start gap-3 rounded-2xl border p-3.5 sm:p-4 cursor-pointer motion-safe:transition-colors min-w-0 min-h-[44px] focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[#B35B3D] ${
                      checked
                        ? 'border-[#C86D4E] bg-[#FFF8F4] shadow-xs'
                        : 'border-[#E5DBC9] bg-[#FAF7F2]/60 hover:border-[#D9A791] hover:bg-[#FCF9F5]'
                    }`}
                  >
                    <input
                      type="radio"
                      name={`${idPrefix}-qq-mode`}
                      value={opt.value}
                      checked={checked}
                      onChange={() => {
                        setDraft((prev) => ({ ...prev, mode: opt.value }));
                        reconcileExistingErrors({ mode: opt.value });
                      }}
                      className="sr-only"
                    />
                    <span
                      aria-hidden="true"
                      className={`mt-0.5 w-4 h-4 rounded-full border flex items-center justify-center shrink-0 ${
                        checked
                          ? 'border-[#C86D4E] bg-[#C86D4E] text-white'
                          : 'border-[#CFC5B8] bg-white'
                      }`}
                    >
                      {checked && <Check className="w-2.5 h-2.5" />}
                    </span>
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-xs sm:text-sm font-semibold text-[#2C2520]">
                          {opt.title}
                        </span>
                        <span
                          className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                            checked
                              ? 'border-[#E8BFA9] bg-[#FCEEE8] text-[#B35B3D]'
                              : 'border-[#E2D9CE] bg-white text-[#6E6259]'
                          }`}
                        >
                          {opt.badge}
                        </span>
                      </div>
                      <p className="text-[11px] text-[#6E6259] leading-relaxed">{opt.desc}</p>
                    </div>
                  </label>
                );
              })}
            </div>
          </fieldset>

          {hiddenModeErrorEntries.length > 0 && (
            <div
              role="alert"
              data-testid="qq-bridge-cross-mode-error"
              className="rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-3.5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 text-xs text-[#9E2F2A]"
            >
              <div className="flex items-start gap-2 min-w-0">
                <AlertTriangle className="w-4 h-4 text-[#C2453F] shrink-0 mt-0.5" aria-hidden="true" />
                <div className="min-w-0 space-y-0.5">
                  <p className="font-semibold">
                    {otherMode === 'single_bot' ? '单小号多人模式' : '多小号独立模式'}中有{' '}
                    {hiddenModeErrorEntries.length} 项未修正错误（为防误改未自动切换模式）
                  </p>
                  <p className="text-[11px] break-words leading-relaxed">
                    {hiddenModeErrorEntries[0][1]}。修正后如仍需使用当前模式，请记得切回后再保存。
                  </p>
                </div>
              </div>
              <button
                ref={crossModeSwitchBtnRef}
                type="button"
                data-testid="qq-bridge-switch-to-fix-btn"
                onClick={() => {
                  const targetKey = hiddenModeErrorEntries[0][0];
                  setDraft((prev) => ({ ...prev, mode: otherMode }));
                  requestAnimationFrame(() => {
                    const el = fieldRefs.current[targetKey];
                    el?.focus();
                    el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
                  });
                }}
                className={`min-h-[44px] inline-flex items-center justify-center rounded-xl border border-[#EBC4B5] bg-white hover:bg-[#FDF5F4] px-3.5 py-2 text-xs font-semibold text-[#9E2F2A] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
              >
                切到{otherMode === 'single_bot' ? '单小号模式' : '多小号模式'}修正
              </button>
            </div>
          )}

          {/* 模式一：单小号多人模式 */}
          {draft.mode === 'single_bot' && (
            <div className="space-y-3.5 pt-1 min-w-0" data-testid="qq-bridge-single-bot-section">
              {/* 主小号 + 拉取群列表 */}
              <div className={INSET_CLS}>
                <div className="grid grid-cols-1 sm:grid-cols-[1fr_auto] gap-3 items-end">
                  <div className="min-w-0">
                    <label
                      htmlFor={`${idPrefix}-single-bot-qq`}
                      className="block text-xs font-semibold text-[#2C2520] mb-1"
                    >
                      主小号 QQ 号（可选）
                    </label>
                    <input
                      ref={registerFieldRef('single_bot_qq')}
                      id={`${idPrefix}-single-bot-qq`}
                      data-testid="qq-bridge-single-bot-qq"
                      {...NUMERIC_INPUT_PROPS}
                      value={draft.single_bot_qq}
                      onChange={(e) => {
                        const val = e.target.value;
                        setDraft((prev) => ({ ...prev, single_bot_qq: val }));
                        reconcileExistingErrors({ single_bot_qq: val });
                      }}
                      onBlur={() => validateFieldOnBlur('single_bot_qq')}
                      aria-invalid={Boolean(fieldErrors.single_bot_qq)}
                      aria-describedby={
                        fieldErrors.single_bot_qq ? `${idPrefix}-err-single-bot-qq` : undefined
                      }
                      placeholder="留空自动使用首个在线小号"
                      className={`${INPUT_CLS} font-mono ${
                        fieldErrors.single_bot_qq ? INPUT_ERR_CLS : ''
                      }`}
                    />
                  </div>
                  <button
                    type="button"
                    data-testid="qq-bridge-fetch-groups-btn"
                    disabled={fetchingGroups}
                    onClick={() => void handleFetchGroups(draft.single_bot_qq)}
                    className={`min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-4 py-2 text-xs font-semibold text-[#9E4528] motion-safe:transition-colors cursor-pointer disabled:opacity-60 ${FOCUS_RING_CLS}`}
                  >
                    {fetchingGroups ? (
                      <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>拉取小号群列表</span>
                  </button>
                </div>

                {fieldErrors.single_bot_qq && (
                  <p
                    id={`${idPrefix}-err-single-bot-qq`}
                    role="alert"
                    className="text-[11px] text-[#A63530]"
                  >
                    {fieldErrors.single_bot_qq}
                  </p>
                )}

                {groupsFetchNotice ? (
                  <p
                    role="status"
                    data-testid="qq-bridge-groups-notice"
                    className="text-[11px] text-[#355A44] bg-[#EEF5F0] border border-[#CFE3D6] rounded-xl px-3 py-2"
                  >
                    {groupsFetchNotice}
                  </p>
                ) : (
                  <p className="text-[11px] text-[#7D7066]">
                    小号在线时点「拉取小号群列表」，即可把小号加入的所有群名与群号一键载入下方快捷下拉框（也可随时手动填群号）。
                  </p>
                )}
              </div>

              {/* 角色专属 2 人小群映射表 */}
              <div className={INSET_CLS}>
                <div className="space-y-0.5">
                  <h3 className="text-xs sm:text-sm font-semibold text-[#2C2520]">
                    角色专属小群映射（推荐：每角色建 1 个「只有你 + 小号」的 2 人小群）
                  </h3>
                  <p className="text-[11px] text-[#7D7066] leading-relaxed">
                    把每个 2 人小群绑给对应居民后，在 QQ 里就像独立的私聊窗口一样聊天，绝不串台；留空的角色仍可通过私聊窗口对话。
                  </p>
                </div>

                {singleModeCharacters.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-[#DFD5C7] bg-white px-4 py-5 text-center text-xs text-[#7D7066]">
                    当前世界暂无已启用的居民角色。
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {singleModeCharacters.map((char) => {
                      const fieldKey = `single_dm_group:${char.id}`;
                      const groupVal = draft.single_dm_group_map[char.id] ?? '';
                      const err = fieldErrors[fieldKey];
                      const matchedGroup = groupVal.trim()
                        ? groupNameById.get(groupVal.trim())
                        : undefined;
                      const inputId = `${idPrefix}-dm-group-${char.id}`;
                      const errId = `${idPrefix}-err-dm-group-${char.id}`;
                      const selectId = `${idPrefix}-dm-group-pick-${char.id}`;

                      return (
                        <div
                          key={char.id}
                          className="rounded-xl border border-[#E5DBC9] bg-white p-3 space-y-2 min-w-0"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <label
                              htmlFor={inputId}
                              className="inline-flex items-center gap-2 text-xs sm:text-sm font-semibold text-[#2C2520] min-w-0"
                            >
                              <span
                                aria-hidden="true"
                                className="w-6 h-6 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[#B35B3D] text-[11px] font-bold inline-flex items-center justify-center shrink-0"
                              >
                                {char.name.slice(0, 1)}
                              </span>
                              <span className="truncate">{char.name}</span>
                              {char.isInactive && (
                                <span className="inline-flex items-center rounded-full border border-[#E2D9CE] bg-[#F3EFE9] px-1.5 py-0.5 text-[10px] font-medium text-[#7D7066] shrink-0">
                                  已停用
                                </span>
                              )}
                            </label>
                            {matchedGroup && (
                              <span className="inline-flex items-center rounded-full border border-[#CFE3D6] bg-[#EEF5F0] px-2 py-0.5 text-[10px] font-medium text-[#355A44] max-w-full truncate">
                                {matchedGroup.group_name} ({matchedGroup.member_count}人)
                              </span>
                            )}
                          </div>

                          <div
                            className={`grid grid-cols-1 ${
                              fetchedGroups.length > 0 ? 'sm:grid-cols-2' : ''
                            } gap-2`}
                          >
                            {fetchedGroups.length > 0 && (
                              <div className="min-w-0">
                                <label htmlFor={selectId} className="sr-only">
                                  为「{char.name}」从已拉取群列表快捷选择
                                </label>
                                <select
                                  id={selectId}
                                  data-testid={`qq-bridge-dm-group-select-${char.id}`}
                                  value={matchedGroup ? groupVal.trim() : ''}
                                  onChange={(e) => {
                                    if (e.target.value) {
                                      updateSingleDmGroup(char.id, e.target.value);
                                    }
                                  }}
                                  onBlur={() => validateFieldOnBlur(fieldKey)}
                                  className={`${INPUT_CLS} text-xs cursor-pointer`}
                                >
                                  <option value="">
                                    从已拉取群选择（{fetchedGroupsBotQq || '小号'}）…
                                  </option>
                                  {fetchedGroups.map((g) => (
                                    <option key={g.group_id} value={g.group_id}>
                                      {g.group_name} ({g.member_count}人) · {g.group_id}
                                    </option>
                                  ))}
                                </select>
                              </div>
                            )}

                            <input
                              ref={registerFieldRef(fieldKey)}
                              id={inputId}
                              data-testid={`qq-bridge-dm-group-input-${char.id}`}
                              {...NUMERIC_INPUT_PROPS}
                              value={groupVal}
                              onChange={(e) => updateSingleDmGroup(char.id, e.target.value)}
                              onBlur={() => validateFieldOnBlur(fieldKey)}
                              aria-invalid={Boolean(err)}
                              aria-describedby={err ? errId : undefined}
                              placeholder={`手动填「${char.name}」的 2 人专属小群号`}
                              className={`${INPUT_CLS} font-mono text-xs ${err ? INPUT_ERR_CLS : ''}`}
                            />
                          </div>

                          {err && (
                            <p id={errId} role="alert" className="text-[11px] text-[#A63530]">
                              {err}
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* 小镇全员家庭群 */}
              <div className={INSET_CLS}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor={`${idPrefix}-single-group-id`}
                    className="text-xs sm:text-sm font-semibold text-[#2C2520]"
                  >
                    小镇全员家庭群号（映射 <code className="font-mono text-[11px]">phone:group</code>）
                  </label>
                  {draft.single_group_id.trim() &&
                    groupNameById.get(draft.single_group_id.trim()) && (
                      <span className="inline-flex items-center rounded-full border border-[#CFE3D6] bg-[#EEF5F0] px-2 py-0.5 text-[10px] font-medium text-[#355A44] max-w-full min-w-0">
                        <span className="truncate">
                          {groupNameById.get(draft.single_group_id.trim())?.group_name}
                        </span>
                      </span>
                    )}
                </div>
                <div
                  className={`grid grid-cols-1 ${
                    fetchedGroups.length > 0 ? 'sm:grid-cols-2' : ''
                  } gap-2`}
                >
                  {fetchedGroups.length > 0 && (
                    <div className="min-w-0">
                      <label htmlFor={`${idPrefix}-single-group-pick`} className="sr-only">
                        从已拉取群列表选择小镇全员家庭群
                      </label>
                      <select
                        id={`${idPrefix}-single-group-pick`}
                        value={
                          groupNameById.has(draft.single_group_id.trim())
                            ? draft.single_group_id.trim()
                            : ''
                        }
                        onChange={(e) => {
                          if (e.target.value) {
                            setDraft((prev) => ({ ...prev, single_group_id: e.target.value }));
                            reconcileExistingErrors({ single_group_id: e.target.value });
                          }
                        }}
                        onBlur={() => validateFieldOnBlur('single_group_id')}
                        className={`${INPUT_CLS} text-xs cursor-pointer`}
                      >
                        <option value="">从已拉取群快捷选择家庭群…</option>
                        {fetchedGroups.map((g) => (
                          <option key={g.group_id} value={g.group_id}>
                            {g.group_name} ({g.member_count}人) · {g.group_id}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  <input
                    ref={registerFieldRef('single_group_id')}
                    id={`${idPrefix}-single-group-id`}
                    data-testid="qq-bridge-single-group-id"
                    {...NUMERIC_INPUT_PROPS}
                    value={draft.single_group_id}
                    onChange={(e) => {
                      const val = e.target.value;
                      setDraft((prev) => ({ ...prev, single_group_id: val }));
                      reconcileExistingErrors({ single_group_id: val });
                    }}
                    onBlur={() => validateFieldOnBlur('single_group_id')}
                    aria-invalid={Boolean(fieldErrors.single_group_id)}
                    aria-describedby={
                      fieldErrors.single_group_id ? `${idPrefix}-err-single-group-id` : undefined
                    }
                    placeholder="填写用于小镇全员群聊的 QQ 群号（可选）"
                    className={`${INPUT_CLS} font-mono text-xs ${
                      fieldErrors.single_group_id ? INPUT_ERR_CLS : ''
                    }`}
                  />
                </div>
                {fieldErrors.single_group_id && (
                  <p
                    id={`${idPrefix}-err-single-group-id`}
                    role="alert"
                    className="text-[11px] text-[#A63530]"
                  >
                    {fieldErrors.single_group_id}
                  </p>
                )}
              </div>

              {/* 私聊默认角色 + 私聊指令切换 */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className={INSET_CLS}>
                  <label
                    htmlFor={`${idPrefix}-single-default-char`}
                    className="block text-xs font-semibold text-[#2C2520]"
                  >
                    直接私聊小号时的默认角色
                  </label>
                  <select
                    id={`${idPrefix}-single-default-char`}
                    data-testid="qq-bridge-single-default-char"
                    value={draft.single_default_char_id}
                    onChange={(e) =>
                      setDraft((prev) => ({ ...prev, single_default_char_id: e.target.value }))
                    }
                    className={`${INPUT_CLS} text-xs cursor-pointer`}
                  >
                    <option value="">自动（使用首位启用居民）</option>
                    {isSingleDefaultCharInactive && (
                      <option value={draft.single_default_char_id}>
                        {characterNameById.get(draft.single_default_char_id) ??
                          draft.single_default_char_id}
                        （已停用）
                      </option>
                    )}
                    {enabledCharacters.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                  <p className="text-[11px] text-[#7D7066]">
                    当你直接给小号发私聊（非 2 人小群）且尚未切换对象时，默认由此居民回复。
                  </p>
                </div>

                <div className={`${INSET_CLS} flex items-start justify-between gap-3`}>
                  <div className="min-w-0 space-y-1">
                    <label
                      htmlFor={`${idPrefix}-single-allow-switch`}
                      className="text-xs font-semibold text-[#2C2520] cursor-pointer"
                    >
                      允许私聊用指令切换角色
                    </label>
                    <p className="text-[11px] text-[#7D7066] leading-relaxed">
                      开启后可在小号私聊发送 <code className="font-mono">/切 角色名</code>、
                      <code className="font-mono">/列表</code>、<code className="font-mono">/状态</code> 随时切换当前对话居民。
                    </p>
                  </div>
                  <ToggleSwitch
                    id={`${idPrefix}-single-allow-switch`}
                    testId="qq-bridge-single-allow-switch"
                    checked={draft.single_allow_private_switch}
                    onChange={(next) =>
                      setDraft((prev) => ({ ...prev, single_allow_private_switch: next }))
                    }
                    label="允许私聊用指令切换角色"
                  />
                </div>
              </div>
            </div>
          )}

          {/* 模式二：多小号独立模式 */}
          {draft.mode === 'multi_bot' && (
            <div className="space-y-3.5 pt-1 min-w-0" data-testid="qq-bridge-multi-bot-section">
              <div className={INSET_CLS}>
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="space-y-0.5 min-w-0">
                    <h3 className="text-xs sm:text-sm font-semibold text-[#2C2520]">
                      角色独立小号映射表（一人一个小号）
                    </h3>
                    <p className="text-[11px] text-[#7D7066]">
                      为每位居民填写对应的小号 QQ 并保持启用；右侧状态点实时反映协议端是否在线。
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="qq-bridge-multi-fetch-groups-btn"
                    disabled={fetchingGroups}
                    onClick={() => void handleFetchGroups()}
                    className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-3 py-2 text-xs font-medium text-[#5A4F47] cursor-pointer disabled:opacity-60 ${FOCUS_RING_CLS}`}
                  >
                    {fetchingGroups ? (
                      <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>拉取群列表</span>
                  </button>
                </div>

                {groupsFetchNotice && (
                  <p
                    role="status"
                    data-testid="qq-bridge-multi-groups-notice"
                    className="text-[11px] text-[#355A44] bg-[#EEF5F0] border border-[#CFE3D6] rounded-xl px-3 py-2 break-words"
                  >
                    {groupsFetchNotice}
                  </p>
                )}

                {multiModeCharacters.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-[#DFD5C7] bg-white px-4 py-5 text-center text-xs text-[#7D7066]">
                    当前世界暂无已启用的居民角色。
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {multiModeCharacters.map((char) => {
                      const acc = getMultiBotAccount(char.id);
                      const fieldKey = `multi_bot:${char.id}`;
                      const err = fieldErrors[fieldKey];
                      const cleanQq = acc.bot_qq.trim();
                      const onlineBot = cleanQq ? onlineBotMap.get(cleanQq) : undefined;
                      const inputId = `${idPrefix}-multi-bot-${char.id}`;
                      const errId = `${idPrefix}-err-multi-bot-${char.id}`;
                      const toggleId = `${idPrefix}-multi-bot-enabled-${char.id}`;

                      return (
                        <div
                          key={char.id}
                          className="rounded-xl border border-[#E5DBC9] bg-white p-3 space-y-2 min-w-0"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <label
                              htmlFor={inputId}
                              className="inline-flex items-center gap-2 text-xs sm:text-sm font-semibold text-[#2C2520] min-w-0"
                            >
                              <span
                                aria-hidden="true"
                                className="w-6 h-6 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[#B35B3D] text-[11px] font-bold inline-flex items-center justify-center shrink-0"
                              >
                                {char.name.slice(0, 1)}
                              </span>
                              <span className="truncate">{char.name}</span>
                              {char.isInactive && (
                                <span className="inline-flex items-center rounded-full border border-[#E2D9CE] bg-[#F3EFE9] px-1.5 py-0.5 text-[10px] font-medium text-[#7D7066] shrink-0">
                                  已停用
                                </span>
                              )}
                            </label>

                            <span
                              className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium max-w-full min-w-0 ${
                                onlineBot
                                  ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                                  : cleanQq
                                    ? 'border-[#E2D9CE] bg-[#F3EFE9] text-[#6E6259]'
                                    : 'border-[#EAE2D7] bg-[#FAF7F2] text-[#8C7F74]'
                              }`}
                            >
                              <span
                                aria-hidden="true"
                                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                                  onlineBot ? 'bg-[#4D8B64]' : 'bg-[#B5A99D]'
                                }`}
                              />
                              <span className="truncate">
                                {onlineBot
                                  ? `在线${onlineBot.nickname ? ` · ${onlineBot.nickname}` : ''}`
                                  : cleanQq
                                    ? '离线'
                                    : '未绑定'}
                              </span>
                            </span>
                          </div>

                          <div className="flex items-center gap-2.5">
                            <input
                              ref={registerFieldRef(fieldKey)}
                              id={inputId}
                              data-testid={`qq-bridge-multi-bot-input-${char.id}`}
                              {...NUMERIC_INPUT_PROPS}
                              value={acc.bot_qq}
                              onChange={(e) =>
                                upsertMultiBotAccount(char.id, { bot_qq: e.target.value })
                              }
                              onBlur={() => validateFieldOnBlur(fieldKey)}
                              aria-invalid={Boolean(err)}
                              aria-describedby={err ? errId : undefined}
                              placeholder={`输入「${char.name}」专属小号 QQ 号`}
                              className={`${INPUT_CLS} font-mono text-xs flex-1 ${
                                err ? INPUT_ERR_CLS : ''
                              }`}
                            />
                            <ToggleSwitch
                              id={toggleId}
                              testId={`qq-bridge-multi-bot-toggle-${char.id}`}
                              checked={acc.enabled}
                              onChange={(next) =>
                                upsertMultiBotAccount(char.id, { enabled: next })
                              }
                              label={`启用${char.name}的独立小号`}
                            />
                          </div>

                          {err && (
                            <p id={errId} role="alert" className="text-[11px] text-[#A63530]">
                              {err}
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {/* 多小号全员家庭群 */}
                <div className={INSET_CLS}>
                  <label
                    htmlFor={`${idPrefix}-multi-group-id`}
                    className="block text-xs font-semibold text-[#2C2520]"
                  >
                    小镇全员家庭群号（映射 <code className="font-mono text-[11px]">phone:group</code>）
                  </label>
                  {fetchedGroups.length > 0 && (
                    <select
                      aria-label="从已拉取群列表选择多小号家庭群"
                      value={
                        groupNameById.has(draft.multi_group_id.trim())
                          ? draft.multi_group_id.trim()
                          : ''
                      }
                      onChange={(e) => {
                        if (e.target.value) {
                          setDraft((prev) => ({ ...prev, multi_group_id: e.target.value }));
                          reconcileExistingErrors({ multi_group_id: e.target.value });
                        }
                      }}
                      onBlur={() => validateFieldOnBlur('multi_group_id')}
                      className={`${INPUT_CLS} text-xs cursor-pointer`}
                    >
                      <option value="">从已拉取群快捷选择家庭群…</option>
                      {fetchedGroups.map((g) => (
                        <option key={g.group_id} value={g.group_id}>
                          {g.group_name} ({g.member_count}人) · {g.group_id}
                        </option>
                      ))}
                    </select>
                  )}
                  <input
                    ref={registerFieldRef('multi_group_id')}
                    id={`${idPrefix}-multi-group-id`}
                    data-testid="qq-bridge-multi-group-id"
                    {...NUMERIC_INPUT_PROPS}
                    value={draft.multi_group_id}
                    onChange={(e) => {
                      const val = e.target.value;
                      setDraft((prev) => ({ ...prev, multi_group_id: val }));
                      reconcileExistingErrors({ multi_group_id: val });
                    }}
                    onBlur={() => validateFieldOnBlur('multi_group_id')}
                    aria-invalid={Boolean(fieldErrors.multi_group_id)}
                    aria-describedby={
                      fieldErrors.multi_group_id ? `${idPrefix}-err-multi-group-id` : undefined
                    }
                    placeholder="填写所有小号共同加入的家庭群号（可选）"
                    className={`${INPUT_CLS} font-mono text-xs ${
                      fieldErrors.multi_group_id ? INPUT_ERR_CLS : ''
                    }`}
                  />
                  {fieldErrors.multi_group_id && (
                    <p
                      id={`${idPrefix}-err-multi-group-id`}
                      role="alert"
                      className="text-[11px] text-[#A63530]"
                    >
                      {fieldErrors.multi_group_id}
                    </p>
                  )}
                </div>

                {/* 兜底小号 */}
                <div className={INSET_CLS}>
                  <label
                    htmlFor={`${idPrefix}-multi-fallback-bot`}
                    className="block text-xs font-semibold text-[#2C2520]"
                  >
                    兜底小号 QQ 号（可选）
                  </label>
                  <input
                    ref={registerFieldRef('multi_fallback_bot_qq')}
                    id={`${idPrefix}-multi-fallback-bot`}
                    data-testid="qq-bridge-multi-fallback-bot"
                    {...NUMERIC_INPUT_PROPS}
                    value={draft.multi_fallback_bot_qq}
                    onChange={(e) => {
                      const val = e.target.value;
                      setDraft((prev) => ({ ...prev, multi_fallback_bot_qq: val }));
                      reconcileExistingErrors({ multi_fallback_bot_qq: val });
                    }}
                    onBlur={() => validateFieldOnBlur('multi_fallback_bot_qq')}
                    aria-invalid={Boolean(fieldErrors.multi_fallback_bot_qq)}
                    aria-describedby={
                      fieldErrors.multi_fallback_bot_qq
                        ? `${idPrefix}-err-multi-fallback-bot`
                        : undefined
                    }
                    placeholder="未配小号或小号离线时由其代发"
                    className={`${INPUT_CLS} font-mono text-xs ${
                      fieldErrors.multi_fallback_bot_qq ? INPUT_ERR_CLS : ''
                    }`}
                  />
                  {fieldErrors.multi_fallback_bot_qq ? (
                    <p
                      id={`${idPrefix}-err-multi-fallback-bot`}
                      role="alert"
                      className="text-[11px] text-[#A63530]"
                    >
                      {fieldErrors.multi_fallback_bot_qq}
                    </p>
                  ) : (
                    <p className="text-[11px] text-[#7D7066]">
                      当某位居民未配独立小号或对应小号离线时，由兜底小号自动带【角色名】前缀代发。
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* ④ 消息能力与防打扰设置卡片 */}
        <section className={CARD_CLS} data-testid="qq-bridge-capabilities-card">
          <div>
            <h2 className="flex items-center gap-2 text-sm sm:text-base font-semibold text-[#2C2520]">
              <Sliders className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>消息能力与防打扰设置</span>
            </h2>
            <p className="mt-0.5 text-xs text-[#6E6259]">
              按需控制图文语音互通、主动消息防双重响铃、群聊触发门槛与角色名前缀展示。
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {CAPABILITY_OPTIONS.map((opt) => {
              const toggleId = `${idPrefix}-cap-${opt.key}`;
              return (
                <div
                  key={opt.key}
                  className={`${INSET_CLS} flex items-start justify-between gap-3`}
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <label
                        htmlFor={toggleId}
                        className="text-xs sm:text-sm font-semibold text-[#2C2520] cursor-pointer"
                      >
                        {opt.label}
                      </label>
                      {opt.badge && (
                        <span className="inline-flex items-center rounded-full border border-[#D4E2D8] bg-[#EEF5F0] px-2 py-0.5 text-[10px] font-medium text-[#355A44]">
                          {opt.badge}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-[#7D7066] leading-relaxed">{opt.description}</p>
                  </div>
                  <ToggleSwitch
                    id={toggleId}
                    testId={`qq-bridge-cap-${opt.key}`}
                    checked={draft[opt.key]}
                    onChange={(next) => setDraft((prev) => ({ ...prev, [opt.key]: next }))}
                    label={opt.label}
                  />
                </div>
              );
            })}
          </div>
        </section>
      </form>

      {/* ⑤ 在线联通测试卡片（独立于主配置表单，回车不误触配置提交） */}
      <section className={CARD_CLS} data-testid="qq-bridge-test-card">
        <DisclosureSection
          testId="qq-bridge-test-disclosure"
          icon={<Send className="w-4 h-4" />}
          title="在线联通测试"
          description="给主人 QQ 或测试群发一条验证消息，立刻确认反向 WS 与发送通道是否通畅"
          summary={
            connectedCount > 0
              ? `在线 ${connectedCount} 个小号 · 可随时测试`
              : '等待协议端连入后可测'
          }
          open={testOpen}
          onOpenChange={setTestOpen}
        >
          <div className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* 选择发信小号 */}
              <div className="min-w-0">
                <label
                  htmlFor={`${idPrefix}-test-bot`}
                  className="block text-xs font-medium text-[#5A4F47] mb-1"
                >
                  发信小号
                </label>
                <select
                  id={`${idPrefix}-test-bot`}
                  data-testid="qq-bridge-test-bot"
                  value={testBotQq}
                  onChange={(e) => setTestBotQq(e.target.value)}
                  className={`${INPUT_CLS} text-xs cursor-pointer`}
                >
                  <option value="">
                    {connectedCount > 0
                      ? '自动选择在线主小号（按当前模式优先主号）'
                      : '自动选择在线主小号（当前暂无在线）'}
                  </option>
                  {runtime.connected_bots.map((bot) => (
                    <option key={bot.bot_qq} value={bot.bot_qq}>
                      {bot.nickname ? `${bot.nickname} (${bot.bot_qq})` : bot.bot_qq}
                    </option>
                  ))}
                </select>
              </div>

              {/* 发送目标类型（私聊 / 群聊） */}
              <fieldset className="min-w-0">
                <legend className="block text-xs font-medium text-[#5A4F47] mb-1">
                  发送方式
                </legend>
                <div className="grid grid-cols-2 gap-2">
                  {(
                    [
                      { value: 'private' as const, label: '私聊（QQ 号）' },
                      { value: 'group' as const, label: '群聊（QQ 群号）' },
                    ] as const
                  ).map((opt) => {
                    const checked = testTargetType === opt.value;
                    return (
                      <label
                        key={opt.value}
                        className={`min-h-[44px] flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium cursor-pointer motion-safe:transition-colors focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[#B35B3D] ${
                          checked
                            ? 'border-[#C86D4E] bg-[#FFF8F4] text-[#B35B3D]'
                            : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791]'
                        }`}
                      >
                        <input
                          type="radio"
                          name={`${idPrefix}-test-target-type`}
                          value={opt.value}
                          checked={checked}
                          onChange={() => {
                            setTestTargetType(opt.value);
                            setTestTargetError(null);
                          }}
                          className="sr-only"
                        />
                        <span>{opt.label}</span>
                      </label>
                    );
                  })}
                </div>
              </fieldset>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="min-w-0">
                <label
                  htmlFor={`${idPrefix}-test-target-id`}
                  className="block text-xs font-medium text-[#5A4F47] mb-1"
                >
                  {testTargetType === 'private' ? '目标 QQ 号' : '目标 QQ 群号'}
                </label>
                <input
                  ref={testTargetInputRef}
                  id={`${idPrefix}-test-target-id`}
                  data-testid="qq-bridge-test-target-id"
                  {...NUMERIC_INPUT_PROPS}
                  value={testTargetId}
                  onChange={(e) => {
                    setTestTargetEdited(true);
                    setTestTargetId(e.target.value);
                    if (testTargetError) {
                      const label = testTargetType === 'private' ? '目标 QQ 号' : '目标群号';
                      if (!validateRequiredQqId(e.target.value, label)) {
                        setTestTargetError(null);
                      }
                    }
                  }}
                  onBlur={() => {
                    const label = testTargetType === 'private' ? '目标 QQ 号' : '目标群号';
                    setTestTargetError(validateRequiredQqId(testTargetId, label));
                  }}
                  aria-invalid={Boolean(testTargetError)}
                  aria-describedby={testTargetError ? `${idPrefix}-err-test-target` : undefined}
                  placeholder={
                    testTargetType === 'private' ? '默认预填白名单首个主人 QQ' : '输入测试群号'
                  }
                  className={`${INPUT_CLS} font-mono text-xs ${
                    testTargetError ? INPUT_ERR_CLS : ''
                  }`}
                />
                {testTargetError && (
                  <p
                    id={`${idPrefix}-err-test-target`}
                    role="alert"
                    className="mt-1 text-[11px] text-[#A63530]"
                  >
                    {testTargetError}
                  </p>
                )}
              </div>

              <div className="min-w-0">
                <label
                  htmlFor={`${idPrefix}-test-message`}
                  className="block text-xs font-medium text-[#5A4F47] mb-1"
                >
                  测试文案（可选）
                </label>
                <input
                  id={`${idPrefix}-test-message`}
                  data-testid="qq-bridge-test-message"
                  type="text"
                  maxLength={2000}
                  value={testMessage}
                  onChange={(e) => setTestMessage(e.target.value)}
                  placeholder="留空则发送默认联通测试问候"
                  className={`${INPUT_CLS} text-xs`}
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-[11px] text-[#7D7066]">
                测试发信走实时在线小号，无需等模型回复即可验证链路是否畅通。
              </p>
              <button
                type="button"
                data-testid="qq-bridge-test-send-btn"
                disabled={sendingTest}
                onClick={() => void handleTestSend()}
                className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white px-4 py-2 text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer disabled:opacity-60 ${FOCUS_RING_CLS}`}
              >
                {sendingTest ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Send className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>{sendingTest ? '发送中…' : '发送测试消息'}</span>
              </button>
            </div>

            {testResult && (
              <div
                role="status"
                data-testid="qq-bridge-test-result"
                className={`rounded-xl border px-3.5 py-2.5 flex items-start gap-2 text-xs leading-relaxed ${
                  testResult.ok
                    ? 'border-[#CFE3D6] bg-[#EEF5F0] text-[#355A44]'
                    : 'border-[#F3C4C1] bg-[#FDF0EF] text-[#9E2F2A]'
                }`}
              >
                {testResult.ok ? (
                  <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                ) : (
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                )}
                <span className="min-w-0 flex-1 break-words">{testResult.message}</span>
              </div>
            )}
          </div>
        </DisclosureSection>
      </section>

      {/* ⑥ 小白一键部署指南（默认折叠） */}
      <section className={CARD_CLS} data-testid="qq-bridge-guide-card">
        <DisclosureSection
          testId="qq-bridge-guide-disclosure"
          icon={<BookOpen className="w-4 h-4" />}
          title="小白一键部署指南（NapCatQQ）"
          description="3 步完成协议端对接 · 内含脱敏 Docker Compose 模板与安全提醒"
          summary="默认折叠 · 点击展开"
          defaultOpen={false}
        >
          <div className="rounded-xl border border-[#F0CFA3] bg-[#FEF6EB] px-3.5 py-2.5 text-[11px] text-[#8F4F14] leading-relaxed">
            <strong>账号安全提醒：</strong>请务必使用专门准备的 QQ 小号登录协议端，切勿使用日常大号；NapCat WebUI 请始终仅监听 <code className="font-mono">127.0.0.1</code>，绝不暴露到公网。
          </div>

          <ol className="space-y-2 text-xs text-[#4A4038] list-decimal list-inside leading-relaxed">
            <li>
              <strong>在潮汐小镇完成基础配置：</strong>打开本页总开关，点击「生成随机 Token」并复制，把你的 QQ 号填入「主人 QQ 白名单」，然后点击底部「保存桥接配置」。
            </li>
            <li>
              <strong>启动 NapCatQQ 并扫码登录：</strong>复制下方 <code className="font-mono">docker-compose.yml</code> 到空目录运行 <code className="font-mono">docker compose up -d</code>，访问 <code className="font-mono">http://127.0.0.1:6099/webui</code> 扫码登录小号。
            </li>
            <li>
              <strong>添加反向 WebSocket 客户端：</strong>在 NapCat WebUI → 网络配置 → 新建「Websocket 客户端」，填入本页顶部复制的反向 WS 地址与 Token 并启用；回到本页点「刷新状态」看到绿点即大功告成！
            </li>
          </ol>

          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#2C2520]">
                NapCatQQ Docker Compose 脱敏模板（{draft.mode === 'multi_bot' ? '含多小号示例' : '单小号推荐'}）
              </span>
              <CopyButton
                text={dockerComposeExample}
                label="复制 Compose 模板"
                announceSubject="NapCatQQ Docker Compose 示例"
                onAnnounce={announceCopy}
                testId="qq-bridge-copy-compose-btn"
              />
            </div>
            <pre className="rounded-2xl border border-[#E2D9CE] bg-[#2C2520] text-[#F7F1E8] p-3.5 text-[11px] font-mono leading-relaxed overflow-x-auto max-w-full">
              <code>{dockerComposeExample}</code>
            </pre>
          </div>
        </DisclosureSection>
      </section>

      {/* ⑦ 底部保存栏 */}
      <div
        data-testid="qq-bridge-save-bar"
        className="sticky bottom-[calc(4rem+var(--sab))] lg:landscape:bottom-3 z-20 rounded-2xl border border-[#E5DBC9] bg-white/95 backdrop-blur-xs px-4 py-3 shadow-[0_6px_22px_rgba(44,37,32,0.08)] flex flex-wrap items-center justify-between gap-3"
      >
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {isDirty ? (
            <span
              data-testid="qq-bridge-dirty-badge"
              className="inline-flex items-center gap-1.5 rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2.5 py-1 text-xs font-medium text-[#B35B3D]"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#C86D4E]" aria-hidden="true" />
              <span>有未保存的更改</span>
            </span>
          ) : savedNotice ? (
            <span
              role="status"
              data-testid="qq-bridge-saved-notice"
              className="inline-flex items-center gap-1.5 rounded-full border border-[#CFE3D6] bg-[#EEF5F0] px-2.5 py-1 text-xs font-medium text-[#355A44]"
            >
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>{savedNotice}</span>
            </span>
          ) : (
            <span className="text-xs text-[#7D7066]">当前配置已同步，无未保存修改</span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {isDirty && (
            <button
              type="button"
              data-testid="qq-bridge-reset-btn"
              disabled={saving}
              onClick={handleResetDraft}
              className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl border border-[#E5DBC9] bg-[#FAF7F2] hover:bg-[#F2ECE3] px-3.5 py-2 text-xs font-medium text-[#5A4F47] motion-safe:transition-colors cursor-pointer disabled:opacity-50 ${FOCUS_RING_CLS}`}
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>重置</span>
            </button>
          )}
          <button
            type="submit"
            form={formId}
            data-testid="qq-bridge-save-btn"
            disabled={!isDirty || saving}
            className={`min-h-[44px] inline-flex items-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:bg-[#DFD5C7] disabled:text-[#8C7F74] text-white px-4 py-2 text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer disabled:cursor-not-allowed ${FOCUS_RING_CLS}`}
          >
            {saving ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <Save className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{saving ? '保存中…' : '保存桥接配置'}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
