import { useCallback, useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  Bell,
  BellRing,
  CheckCircle2,
  Eye,
  EyeOff,
  Filter,
  HardDrive,
  KeyRound,
  Loader2,
  Mic,
  Moon,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Send,
  ShieldCheck,
  Sliders,
  Smartphone,
  Sparkles,
  Trash2,
  Volume2,
  XCircle,
} from 'lucide-react';
import { ApiError, api } from '../lib/api';
import type { CharacterTtsConfig } from '../lib/types';
import {
  DEFAULT_TTS_TEXT_FILTER,
  formatByteSize,
  m4Api,
  type CharacterVoiceBinding,
  type ProactiveConfig,
  type ProactiveConfigUpdatePayload,
  type ProactiveIntensity,
  type ProactiveRecord,
  type ProactiveTestPushResponse,
  type TtsConfig,
  type TtsConfigUpdatePayload,
  type TtsPreviewTextResponse,
  type TtsSynthesizeResponse,
  type TtsTextFilterConfig,
} from '../lib/m4Api';
import { useAppStore } from '../stores/appStore';
import { AudioBubble } from './AudioBubble';
import { DisclosureSection } from './ui/DisclosureSection';

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const TTS_MODEL_PRESETS = ['s2.1-pro', 's2-pro', 'drama-3', 'speech-1.6'];
const DEFAULT_TTS_PROXY_URL = 'socks5h://127.0.0.1:1080';
const MAX_CUSTOM_REGEXES = 10;
const MAX_CUSTOM_REGEX_LENGTH = 200;

const DEFAULT_TTS_FILTER_PREVIEW_TEXT =
  '（轻轻推开木门，探头朝屋里望了望）<没想到你今天这么早就回来了>【心跳好像漏了一拍】“真是个难得的晴天呢。”(whispering) 欢迎回家，要不要先喝杯热茶？';

type TtsTextFilterBoolKey = Exclude<keyof TtsTextFilterConfig, 'enabled' | 'custom_regexes'>;

const TTS_FILTER_RULE_OPTIONS: Array<{
  key: TtsTextFilterBoolKey;
  testId: string;
  label: string;
  example: string;
  tone: 'strip' | 'preserve';
  optional?: boolean;
}> = [
  {
    key: 'strip_cn_parens',
    testId: 'tts-filter-strip-cn-parens',
    label: '去除（）动作描写',
    example: '（轻轻推开门）',
    tone: 'strip',
  },
  {
    key: 'strip_en_parens',
    testId: 'tts-filter-strip-en-parens',
    label: '去除 () 英文括号旁白',
    example: '(转身看向窗外)',
    tone: 'strip',
  },
  {
    key: 'strip_cn_quotes',
    testId: 'tts-filter-strip-cn-quotes',
    label: '去除“”引号内文字',
    example: '“轻声嘀咕的内容”',
    tone: 'strip',
  },
  {
    key: 'strip_angle_brackets',
    testId: 'tts-filter-strip-angle-brackets',
    label: '去除 <> / ＜＞ 心声',
    example: '<没想到这么早>',
    tone: 'strip',
  },
  {
    key: 'strip_square_cn',
    testId: 'tts-filter-strip-square-cn',
    label: '去除【】心理活动',
    example: '【悄悄松了口气】',
    tone: 'strip',
  },
  {
    key: 'preserve_emotion_tags',
    testId: 'tts-filter-preserve-emotion-tags',
    label: '保留 (whispering) 情绪标签',
    example: 'Fish Audio 英文情绪如 (whispering)',
    tone: 'preserve',
  },
  {
    key: 'strip_en_quotes',
    testId: 'tts-filter-strip-en-quotes',
    label: '去除 "" 英文双引号',
    example: '"quoted text"',
    tone: 'strip',
    optional: true,
  },
  {
    key: 'strip_asterisks',
    testId: 'tts-filter-strip-asterisks',
    label: '去除 *...* 星号动作',
    example: '*轻轻挥手*',
    tone: 'strip',
    optional: true,
  },
];

function parseCustomRegexLines(rawText: string): string[] {
  return rawText
    .split(/\r?\n/)
    .map((line) => line.replace(/\r$/, ''))
    .filter((line) => line.trim().length > 0);
}

function createDefaultTtsTextFilter(): TtsTextFilterConfig {
  return {
    ...DEFAULT_TTS_TEXT_FILTER,
    custom_regexes: [...DEFAULT_TTS_TEXT_FILTER.custom_regexes],
  };
}

const INTENSITY_OPTIONS: Array<{
  value: ProactiveIntensity;
  label: string;
  desc: string;
}> = [
  {
    value: 'restrained',
    label: '克制',
    desc: '间隔较长，只在关键节点轻声问候，极少打扰',
  },
  {
    value: 'balanced',
    label: '均衡',
    desc: '贴合 24h 作息活跃曲线的自然联系节奏',
  },
  {
    value: 'clingy',
    label: '粘人',
    desc: '更积极分享日常与挂念，仍严格遵守日配额与静默',
  },
];

const PROACTIVE_STATUS_OPTIONS: Array<{ value: string; label: string }> = [
  { value: '', label: '全部状态' },
  { value: 'pending', label: '排队中 (pending)' },
  { value: 'dispatched', label: '已投递 (dispatched)' },
  { value: 'acked', label: '已回执 (acked)' },
  { value: 'fallback_sent', label: '降级 ntfy (fallback_sent)' },
  { value: 'judged_drop', label: '质检/规则拦截 (judged_drop)' },
  { value: 'failed', label: '投递失败 (failed)' },
];

type LlmVoiceFieldKey = 'cooldownTurns' | 'maxSeconds' | 'maxChars';
type LlmVoiceDrafts = Record<LlmVoiceFieldKey, string>;
type LlmVoiceErrors = Partial<Record<LlmVoiceFieldKey, string>>;

const LLM_VOICE_DEFAULTS = {
  enabled: true,
  cooldownTurns: 2,
  maxSeconds: 60,
  maxChars: 360,
  allowDefaultVoiceFallback: true,
} as const;

interface LlmVoiceNumberFieldSpec {
  key: LlmVoiceFieldKey;
  configKey: 'llm_voice_cooldown_turns' | 'llm_voice_max_seconds' | 'llm_voice_max_chars';
  testId: string;
  label: string;
  rangeLabel: string;
  hint: string;
  min: number;
  max: number;
  unit: string;
}

const LLM_VOICE_NUMBER_FIELDS: readonly LlmVoiceNumberFieldSpec[] = [
  {
    key: 'cooldownTurns',
    configKey: 'llm_voice_cooldown_turns',
    testId: 'tts-llm-voice-cooldown',
    label: '主动语音冷却轮数',
    rangeLabel: '0–20',
    hint: '仅限制主动发语音，你要求发语音不受限',
    min: 0,
    max: 20,
    unit: '轮',
  },
  {
    key: 'maxSeconds',
    configKey: 'llm_voice_max_seconds',
    testId: 'tts-llm-voice-max-seconds',
    label: '单条最长秒数',
    rangeLabel: '5–120 秒',
    hint: '单次语音的目标时长保护上限',
    min: 5,
    max: 120,
    unit: '秒',
  },
  {
    key: 'maxChars',
    configKey: 'llm_voice_max_chars',
    testId: 'tts-llm-voice-max-chars',
    label: '单条字数上限',
    rangeLabel: '40–800 字',
    hint: '超长台词句末安全截断，防过度计费',
    min: 40,
    max: 800,
    unit: '字',
  },
];

const LLM_VOICE_FIELD_BY_KEY: Record<LlmVoiceFieldKey, LlmVoiceNumberFieldSpec> = {
  cooldownTurns: LLM_VOICE_NUMBER_FIELDS[0],
  maxSeconds: LLM_VOICE_NUMBER_FIELDS[1],
  maxChars: LLM_VOICE_NUMBER_FIELDS[2],
};

function clampInt(value: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, Math.round(value)));
}

function normalizeLlmVoiceConfig(cfg: TtsConfig): TtsConfig {
  const { cooldownTurns, maxSeconds, maxChars } = LLM_VOICE_FIELD_BY_KEY;
  return {
    ...cfg,
    llm_voice_enabled: cfg.llm_voice_enabled ?? LLM_VOICE_DEFAULTS.enabled,
    llm_voice_cooldown_turns: clampInt(
      cfg.llm_voice_cooldown_turns ?? LLM_VOICE_DEFAULTS.cooldownTurns,
      cooldownTurns.min,
      cooldownTurns.max,
      LLM_VOICE_DEFAULTS.cooldownTurns,
    ),
    llm_voice_max_seconds: clampInt(
      cfg.llm_voice_max_seconds ?? LLM_VOICE_DEFAULTS.maxSeconds,
      maxSeconds.min,
      maxSeconds.max,
      LLM_VOICE_DEFAULTS.maxSeconds,
    ),
    llm_voice_max_chars: clampInt(
      cfg.llm_voice_max_chars ?? LLM_VOICE_DEFAULTS.maxChars,
      maxChars.min,
      maxChars.max,
      LLM_VOICE_DEFAULTS.maxChars,
    ),
    allow_default_voice_fallback:
      cfg.allow_default_voice_fallback ?? LLM_VOICE_DEFAULTS.allowDefaultVoiceFallback,
  };
}

function validateLlmVoiceIntDraft(raw: string, key: LlmVoiceFieldKey): string | null {
  const { min, max, label, unit } = LLM_VOICE_FIELD_BY_KEY[key];
  const trimmed = raw.trim();
  if (trimmed === '') {
    return `请填写${label}（${min}–${max} ${unit}）`;
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || !Number.isInteger(parsed)) {
    return `${label}须为整数（${min}–${max} ${unit}）`;
  }
  if (parsed < min || parsed > max) {
    return `${label}需在 ${min}–${max} ${unit}之间`;
  }
  return null;
}

const DEFAULT_TTS_CONFIG: TtsConfig = {
  enabled: false,
  provider: 'fish_audio',
  base_url: 'https://api.fish.audio',
  proxy_url: '',
  model_id: 's2.1-pro',
  format: 'ogg',
  speed: 1.0,
  volume: 0,
  has_api_key: false,
  key_hint: null,
  auto_voice_in_phone: false,
  auto_voice_autonomous: false,
  llm_voice_enabled: LLM_VOICE_DEFAULTS.enabled,
  llm_voice_cooldown_turns: LLM_VOICE_DEFAULTS.cooldownTurns,
  llm_voice_max_seconds: LLM_VOICE_DEFAULTS.maxSeconds,
  llm_voice_max_chars: LLM_VOICE_DEFAULTS.maxChars,
  allow_default_voice_fallback: LLM_VOICE_DEFAULTS.allowDefaultVoiceFallback,
  cache_max_mb: 500,
  cache_used_bytes: 0,
  cache_asset_count: 0,
  text_filter: createDefaultTtsTextFilter(),
};

const DEFAULT_PROACTIVE_CONFIG: ProactiveConfig = {
  enabled: false,
  quiet_start: '23:30',
  quiet_end: '08:00',
  intensity: 'balanced',
  daily_limit_per_char: 4,
  unanswered_pause_after: 2,
  cooldown_minutes: 15,
  persona_judge_min_score: 70,
  native_apk_push_enabled: true,
  town_event_push_enabled: true,
  ack_timeout_seconds: 20,
  ntfy_enabled: false,
  ntfy_url: 'http://127.0.0.1:8415',
  ntfy_topic: '',
  public_base_url: '',
  has_ntfy_token: false,
  ntfy_token_hint: null,
};

const PROACTIVE_REASON_LABELS: Readonly<Record<string, string>> = {
  unanswered_circuit_breaker: '连续未回复熔断（回她一句即自动解除）',
  quiet_hours: '夜间免打扰时段',
  character_asleep: '角色正在睡觉',
  character_drowsy: '角色犯困准备休息',
  user_rest_silence: '你处于休息静默期',
  recent_chat_cooldown: '刚聊完冷静期',
  daily_quota: '今日主动上限已满',
  daily_quota_exceeded: '今日主动上限已满',
  backoff_pacing: '间隔节奏控制',
  backoff_interval_not_elapsed: '间隔节奏控制',
  dedupe: '同事件去重',
  duplicate_dedupe_key: '同事件去重',
  global_disabled: '主动消息总开关已关闭',
  character_disabled: '该角色已关闭主动消息',
  character_busy: '角色正忙，稍后再试',
  conflicting_greeting_cancelled: '该时段已聊过，自动取消重复问候',
  cancelled_by_user_message: '你刚发了消息，已取消待发主动问候',
  judged_drop_cooldown: '近期刚被拦截，进入冷却期',
  manual_test_push: '手动测试推送',
};

function formatProactiveReason(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  return PROACTIVE_REASON_LABELS[trimmed] ?? trimmed;
}

function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const mm = String(d.getMonth() + 1).padStart(2, '0');
    const dd = String(d.getDate()).padStart(2, '0');
    const hh = String(d.getHours()).padStart(2, '0');
    const mi = String(d.getMinutes()).padStart(2, '0');
    const ss = String(d.getSeconds()).padStart(2, '0');
    return `${mm}-${dd} ${hh}:${mi}:${ss}`;
  } catch {
    return iso;
  }
}

function getStatusBadgeMeta(status: string): { label: string; className: string } {
  switch (status) {
    case 'acked':
      return {
        label: '已回执',
        className: 'bg-[#EEF5F0] border-[#CFE3D6] text-[#3F6851]',
      };
    case 'dispatched':
      return {
        label: '已投递',
        className: 'bg-[#F0F5FA] border-[#D1E0EE] text-[#3B5E7D]',
      };
    case 'fallback_sent':
      return {
        label: '降级已发',
        className: 'bg-[#FDF6E9] border-[#EFE0BE] text-[#8A5D1F]',
      };
    case 'judged_drop':
      return {
        label: '已拦截',
        className: 'bg-[#F5EFE6] border-[#E3D8C8] text-[#7A6B5D]',
      };
    case 'failed':
      return {
        label: '失败',
        className: 'bg-[#FDF0EF] border-[#F2C8C5] text-[#A63530]',
      };
    case 'pending':
    default:
      return {
        label: status === 'pending' ? '排队中' : status,
        className: 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]',
      };
  }
}

function isCrossMidnight(start: string, end: string): boolean {
  if (!start || !end) return false;
  return start > end;
}

const CHAR_SPEED_PRESETS = [0.85, 1.0, 1.15] as const;

function readOptionalTtsNumber(
  cfg: Record<string, unknown> | null | undefined,
  key: 'speed' | 'volume',
): number | null {
  if (!cfg || typeof cfg !== 'object') return null;
  const raw = cfg[key];
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw;
  if (typeof raw === 'string' && raw.trim() !== '') {
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function formatTtsDraftNumber(val: number | null): string {
  return val === null ? '' : String(val);
}

export function TtsProactiveSettingsPanel() {
  const navigate = useNavigate();
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const storeCharacters = useAppStore((s) => s.characters);

  // --- TTS STATE ---
  const llmVoiceIdPrefix = useId();
  const [ttsConfig, setTtsConfig] = useState<TtsConfig>(DEFAULT_TTS_CONFIG);
  const [llmVoiceDrafts, setLlmVoiceDrafts] = useState<LlmVoiceDrafts>({
    cooldownTurns: String(LLM_VOICE_DEFAULTS.cooldownTurns),
    maxSeconds: String(LLM_VOICE_DEFAULTS.maxSeconds),
    maxChars: String(LLM_VOICE_DEFAULTS.maxChars),
  });
  const [llmVoiceErrors, setLlmVoiceErrors] = useState<LlmVoiceErrors>({});
  const llmVoiceInputRefs = useRef<Partial<Record<LlmVoiceFieldKey, HTMLInputElement | null>>>({});
  const [proxyUrl, setProxyUrl] = useState('');
  const [customRegexesText, setCustomRegexesText] = useState('');
  const [filterPreviewInput, setFilterPreviewInput] = useState(DEFAULT_TTS_FILTER_PREVIEW_TEXT);
  const [filterPreviewLoading, setFilterPreviewLoading] = useState(false);
  const [filterPreviewResult, setFilterPreviewResult] = useState<TtsPreviewTextResponse | null>(
    null,
  );
  const [filterPreviewError, setFilterPreviewError] = useState<string | null>(null);
  const filterPreviewSeqRef = useRef(0);
  const [ttsLoading, setTtsLoading] = useState(true);
  const [ttsLoadError, setTtsLoadError] = useState<string | null>(null);
  const [ttsApiKeyInput, setTtsApiKeyInput] = useState('');
  const [showTtsApiKey, setShowTtsApiKey] = useState(false);
  const [clearTtsApiKey, setClearTtsApiKey] = useState(false);
  const [savingTts, setSavingTts] = useState(false);
  const [clearingCache, setClearingCache] = useState(false);
  const [ttsAdvancedOpen, setTtsAdvancedOpen] = useState(false);

  // --- CHARACTER VOICES & AUDITION ---
  const proactiveRecordsHeadingId = useId();
  const proactivePushIdPrefix = useId();
  const [charVoices, setCharVoices] = useState<CharacterVoiceBinding[]>([]);
  const [voiceDrafts, setVoiceDrafts] = useState<Record<string, string>>({});
  const [speedDrafts, setSpeedDrafts] = useState<Record<string, string>>({});
  const [volumeDrafts, setVolumeDrafts] = useState<Record<string, string>>({});
  const [savingVoiceCharId, setSavingVoiceCharId] = useState<string | null>(null);
  const [auditionText, setAuditionText] = useState(
    '你好呀，今天小镇的风很舒服，要不要一起去街角咖啡馆坐坐？',
  );
  const [auditioningCharId, setAuditioningCharId] = useState<string | null>(null);
  const [auditionResults, setAuditionResults] = useState<
    Record<string, { asset: TtsSynthesizeResponse; runId: number }>
  >({});
  const [auditionErrors, setAuditionErrors] = useState<Record<string, string>>({});

  // --- PROACTIVE STATE ---
  const [proactiveConfig, setProactiveConfig] = useState<ProactiveConfig>(DEFAULT_PROACTIVE_CONFIG);
  const [proactiveLoading, setProactiveLoading] = useState(true);
  const [proactiveLoadError, setProactiveLoadError] = useState<string | null>(null);
  const [ntfyTokenInput, setNtfyTokenInput] = useState('');
  const [showNtfyToken, setShowNtfyToken] = useState(false);
  const [clearNtfyToken, setClearNtfyToken] = useState(false);
  const [savingProactive, setSavingProactive] = useState(false);

  // --- TEST PUSH ---
  const [testPushCharId, setTestPushCharId] = useState('');
  const [testPushText, setTestPushText] = useState(
    '这是一条来自潮汐小镇的测试推送，点开即可直达手机聊天页。',
  );
  const [sendingTestPush, setSendingTestPush] = useState(false);
  const [testPushResult, setTestPushResult] = useState<ProactiveTestPushResponse | null>(null);

  // --- PROACTIVE RECORDS ---
  const [records, setRecords] = useState<ProactiveRecord[]>([]);
  const [recordsLoading, setRecordsLoading] = useState(true);
  const [recordsError, setRecordsError] = useState<string | null>(null);
  const [recordsCharFilter, setRecordsCharFilter] = useState('');
  const [recordsStatusFilter, setRecordsStatusFilter] = useState('');

  const charNameMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const ch of storeCharacters) {
      map.set(ch.id, ch.name);
    }
    for (const ch of charVoices) {
      map.set(ch.id, ch.name);
    }
    return map;
  }, [charVoices, storeCharacters]);

  const syncLlmVoiceDrafts = useCallback((cfg: TtsConfig) => {
    setLlmVoiceDrafts({
      cooldownTurns: String(cfg.llm_voice_cooldown_turns),
      maxSeconds: String(cfg.llm_voice_max_seconds),
      maxChars: String(cfg.llm_voice_max_chars),
    });
    setLlmVoiceErrors({});
  }, []);

  const loadTtsConfig = useCallback(async () => {
    setTtsLoading(true);
    setTtsLoadError(null);
    try {
      const cfg = normalizeLlmVoiceConfig(await m4Api.getTtsConfig());
      setTtsConfig(cfg);
      syncLlmVoiceDrafts(cfg);
      setProxyUrl(cfg.proxy_url ?? '');
      setCustomRegexesText(cfg.text_filter.custom_regexes.join('\n'));
    } catch (err) {
      const msg = err instanceof ApiError ? `${err.message} (${err.code})` : '加载语音配置失败';
      setTtsLoadError(msg);
      pushApiError(err, '加载语音配置失败');
    } finally {
      setTtsLoading(false);
    }
  }, [pushApiError, syncLlmVoiceDrafts]);

  const loadCharacterVoices = useCallback(async () => {
    try {
      const list = await m4Api.getCharacterVoices();
      setCharVoices(list);
      setVoiceDrafts((prev) => {
        const next: Record<string, string> = {};
        for (const ch of list) {
          next[ch.id] = prev[ch.id] !== undefined ? prev[ch.id] : ch.tts_voice_id ?? '';
        }
        return next;
      });
      setSpeedDrafts((prev) => {
        const next: Record<string, string> = {};
        for (const ch of list) {
          next[ch.id] =
            prev[ch.id] !== undefined
              ? prev[ch.id]
              : formatTtsDraftNumber(readOptionalTtsNumber(ch.tts_config, 'speed'));
        }
        return next;
      });
      setVolumeDrafts((prev) => {
        const next: Record<string, string> = {};
        for (const ch of list) {
          next[ch.id] =
            prev[ch.id] !== undefined
              ? prev[ch.id]
              : formatTtsDraftNumber(readOptionalTtsNumber(ch.tts_config, 'volume'));
        }
        return next;
      });
      if (list.length > 0) {
        setTestPushCharId((prev) => prev || list[0].id);
      }
    } catch (err) {
      pushApiError(err, '加载角色音色列表失败');
    }
  }, [pushApiError]);

  const loadProactiveConfig = useCallback(async () => {
    setProactiveLoading(true);
    setProactiveLoadError(null);
    try {
      const cfg = await m4Api.getProactiveConfig();
      setProactiveConfig(cfg);
    } catch (err) {
      const msg = err instanceof ApiError ? `${err.message} (${err.code})` : '加载主动消息配置失败';
      setProactiveLoadError(msg);
      pushApiError(err, '加载主动消息配置失败');
    } finally {
      setProactiveLoading(false);
    }
  }, [pushApiError]);

  const loadProactiveRecords = useCallback(
    async (charId: string, status: string) => {
      setRecordsLoading(true);
      setRecordsError(null);
      try {
        const list = await m4Api.getProactiveRecords({
          character_id: charId || undefined,
          status: status || undefined,
          limit: 50,
        });
        setRecords(list);
      } catch (err) {
        const msg = err instanceof ApiError ? `${err.message} (${err.code})` : '加载主动推送流水失败';
        setRecordsError(msg);
        pushApiError(err, '加载主动推送流水失败');
      } finally {
        setRecordsLoading(false);
      }
    },
    [pushApiError],
  );

  useEffect(() => {
    void Promise.allSettled([
      loadTtsConfig(),
      loadCharacterVoices(),
      loadProactiveConfig(),
    ]);
  }, [loadTtsConfig, loadCharacterVoices, loadProactiveConfig]);

  useEffect(() => {
    void loadProactiveRecords(recordsCharFilter, recordsStatusFilter);
  }, [loadProactiveRecords, recordsCharFilter, recordsStatusFilter]);

  // --- HANDLERS: TTS ---
  const buildEffectiveTextFilter = useCallback((): TtsTextFilterConfig => {
    return {
      ...ttsConfig.text_filter,
      custom_regexes: parseCustomRegexLines(customRegexesText),
    };
  }, [ttsConfig.text_filter, customRegexesText]);

  const updateTextFilter = useCallback((patch: Partial<TtsTextFilterConfig>) => {
    setTtsConfig((prev) => ({
      ...prev,
      text_filter: {
        ...prev.text_filter,
        ...patch,
      },
    }));
  }, []);

  const handleResetTextFilter = useCallback(() => {
    setTtsConfig((prev) => ({
      ...prev,
      text_filter: createDefaultTtsTextFilter(),
    }));
    setCustomRegexesText('');
    setFilterPreviewError(null);
  }, []);

  const handlePreviewTtsText = async () => {
    const reqSeq = ++filterPreviewSeqRef.current;
    setFilterPreviewLoading(true);
    setFilterPreviewError(null);
    try {
      const res = await m4Api.previewTtsText({
        text: filterPreviewInput,
        model_id: ttsConfig.model_id.trim() || 's2.1-pro',
        text_filter: buildEffectiveTextFilter(),
      });
      if (reqSeq !== filterPreviewSeqRef.current) return;
      setFilterPreviewResult(res);
    } catch (err) {
      if (reqSeq !== filterPreviewSeqRef.current) return;
      const msg =
        err instanceof ApiError
          ? `${err.message} (${err.code})`
          : err instanceof Error
            ? err.message
            : '朗读正文过滤试测失败';
      setFilterPreviewError(msg);
      setFilterPreviewResult(null);
      pushApiError(err, '朗读正文过滤试测失败');
    } finally {
      if (reqSeq === filterPreviewSeqRef.current) {
        setFilterPreviewLoading(false);
      }
    }
  };

  const handleLlmVoiceDraftChange = useCallback(
    (key: LlmVoiceFieldKey, rawValue: string) => {
      setLlmVoiceDrafts((prev) => ({ ...prev, [key]: rawValue }));

      const trimmed = rawValue.trim();
      const parsed = trimmed === '' ? Number.NaN : Number(trimmed);
      if (Number.isFinite(parsed)) {
        const { configKey } = LLM_VOICE_FIELD_BY_KEY[key];
        setTtsConfig((prev) => ({ ...prev, [configKey]: parsed }));
      }

      // Clear existing validation feedback once the user fixes the value (never warn mid-typing)
      setLlmVoiceErrors((prev) => {
        if (!prev[key]) return prev;
        if (validateLlmVoiceIntDraft(rawValue, key) !== null) return prev;
        const next = { ...prev };
        delete next[key];
        return next;
      });
    },
    [],
  );

  const handleLlmVoiceDraftBlur = useCallback((key: LlmVoiceFieldKey, rawValue: string) => {
    const error = validateLlmVoiceIntDraft(rawValue, key);
    setLlmVoiceErrors((prev) => {
      if (!error) {
        if (!prev[key]) return prev;
        const next = { ...prev };
        delete next[key];
        return next;
      }
      return { ...prev, [key]: error };
    });
  }, []);

  const handleSaveTtsConfig = async (e: FormEvent) => {
    e.preventDefault();

    const nextErrors: LlmVoiceErrors = {};
    let firstInvalidKey: LlmVoiceFieldKey | null = null;
    for (const field of LLM_VOICE_NUMBER_FIELDS) {
      const err = validateLlmVoiceIntDraft(llmVoiceDrafts[field.key], field.key);
      if (err) {
        nextErrors[field.key] = err;
        if (!firstInvalidKey) firstInvalidKey = field.key;
      }
    }
    if (firstInvalidKey) {
      setLlmVoiceErrors(nextErrors);
      setTtsAdvancedOpen(true);
      const targetKey = firstInvalidKey;
      if (typeof window !== 'undefined') {
        window.requestAnimationFrame(() => llmVoiceInputRefs.current[targetKey]?.focus());
      } else {
        llmVoiceInputRefs.current[targetKey]?.focus();
      }
      pushToast({
        type: 'error',
        code: 'VALIDATION_ERROR',
        message: nextErrors[firstInvalidKey] || '请检查主动语音参数范围',
      });
      return;
    }

    setSavingTts(true);
    try {
      const { cooldownTurns, maxSeconds, maxChars } = LLM_VOICE_FIELD_BY_KEY;
      const payload: TtsConfigUpdatePayload = {
        enabled: ttsConfig.enabled,
        provider: ttsConfig.provider.trim() || 'fish_audio',
        base_url: ttsConfig.base_url.trim() || 'https://api.fish.audio',
        proxy_url: proxyUrl.trim(),
        model_id: ttsConfig.model_id.trim() || 's2.1-pro',
        format: ttsConfig.format || 'ogg',
        speed: Number.isFinite(ttsConfig.speed) ? ttsConfig.speed : 1.0,
        volume: Number.isFinite(ttsConfig.volume) ? ttsConfig.volume : 0,
        auto_voice_in_phone: ttsConfig.auto_voice_in_phone,
        auto_voice_autonomous: ttsConfig.auto_voice_autonomous,
        llm_voice_enabled: ttsConfig.llm_voice_enabled ?? LLM_VOICE_DEFAULTS.enabled,
        llm_voice_cooldown_turns: clampInt(
          Number(llmVoiceDrafts.cooldownTurns),
          cooldownTurns.min,
          cooldownTurns.max,
          LLM_VOICE_DEFAULTS.cooldownTurns,
        ),
        llm_voice_max_seconds: clampInt(
          Number(llmVoiceDrafts.maxSeconds),
          maxSeconds.min,
          maxSeconds.max,
          LLM_VOICE_DEFAULTS.maxSeconds,
        ),
        llm_voice_max_chars: clampInt(
          Number(llmVoiceDrafts.maxChars),
          maxChars.min,
          maxChars.max,
          LLM_VOICE_DEFAULTS.maxChars,
        ),
        allow_default_voice_fallback:
          ttsConfig.allow_default_voice_fallback ??
          LLM_VOICE_DEFAULTS.allowDefaultVoiceFallback,
        cache_max_mb: Math.max(10, Math.round(ttsConfig.cache_max_mb || 500)),
        text_filter: buildEffectiveTextFilter(),
      };
      if (ttsApiKeyInput.trim()) {
        payload.api_key = ttsApiKeyInput.trim();
      } else if (clearTtsApiKey) {
        payload.clear_api_key = true;
      }

      const updated = normalizeLlmVoiceConfig(await m4Api.updateTtsConfig(payload));
      setTtsConfig(updated);
      syncLlmVoiceDrafts(updated);
      setProxyUrl(updated.proxy_url ?? '');
      setCustomRegexesText(updated.text_filter.custom_regexes.join('\n'));
      setTtsApiKeyInput('');
      setClearTtsApiKey(false);
      pushToast({ type: 'success', message: 'Fish Audio 语音配置已保存' });
    } catch (err) {
      pushApiError(err, '保存语音配置失败');
    } finally {
      setSavingTts(false);
    }
  };

  const handleSaveCharacterVoice = async (char: CharacterVoiceBinding) => {
    const nextVoiceId = (voiceDrafts[char.id] ?? '').trim();
    const rawSpeed = (speedDrafts[char.id] ?? '').trim();
    const rawVolume = (volumeDrafts[char.id] ?? '').trim();

    let nextSpeed: number | null = null;
    if (rawSpeed !== '') {
      const parsed = Number(rawSpeed);
      if (!Number.isFinite(parsed) || parsed < 0.5 || parsed > 2.0) {
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: `「${char.name}」的专属语速必须在 0.5 ~ 2.0 之间（推荐 0.7 ~ 1.5），或留空沿用全局`,
        });
        return;
      }
      nextSpeed = Math.round(parsed * 1000) / 1000;
    }

    let nextVolume: number | null = null;
    if (rawVolume !== '') {
      const parsed = Number(rawVolume);
      if (!Number.isFinite(parsed) || parsed < -20 || parsed > 20) {
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: `「${char.name}」的专属音量增益必须在 -20 ~ 20 dB 之间，或留空沿用全局`,
        });
        return;
      }
      nextVolume = Math.round(parsed * 1000) / 1000;
    }

    const nextTtsConfig: CharacterTtsConfig = {
      ...(char.tts_config ?? {}),
    };
    if (nextSpeed !== null) {
      nextTtsConfig.speed = nextSpeed;
    } else {
      delete nextTtsConfig.speed;
    }
    if (nextVolume !== null) {
      nextTtsConfig.volume = nextVolume;
    } else {
      delete nextTtsConfig.volume;
    }

    setSavingVoiceCharId(char.id);
    try {
      const updatedChar = await api.updateCharacter(char.id, {
        tts_provider: ttsConfig.provider || char.tts_provider || 'fish_audio',
        tts_voice_id: nextVoiceId || null,
        tts_config: nextTtsConfig,
      });
      const updatedBinding: CharacterVoiceBinding = {
        id: updatedChar.id,
        name: updatedChar.name,
        avatar_url: updatedChar.avatar_url,
        enabled: updatedChar.enabled,
        tts_provider: updatedChar.tts_provider || ttsConfig.provider || 'fish_audio',
        tts_voice_id: updatedChar.tts_voice_id ?? null,
        tts_config: (updatedChar.tts_config ?? {}) as Record<string, unknown>,
      };
      const savedSpeed = readOptionalTtsNumber(updatedBinding.tts_config, 'speed');
      const savedVolume = readOptionalTtsNumber(updatedBinding.tts_config, 'volume');
      setCharVoices((prev) => prev.map((item) => (item.id === char.id ? updatedBinding : item)));
      setVoiceDrafts((prev) => ({ ...prev, [char.id]: updatedBinding.tts_voice_id ?? '' }));
      setSpeedDrafts((prev) => ({ ...prev, [char.id]: formatTtsDraftNumber(savedSpeed) }));
      setVolumeDrafts((prev) => ({ ...prev, [char.id]: formatTtsDraftNumber(savedVolume) }));
      const tuningNotes: string[] = [];
      if (savedSpeed !== null) tuningNotes.push(`语速 ${savedSpeed.toFixed(2)}x`);
      if (savedVolume !== null) {
        tuningNotes.push(`音量 ${savedVolume > 0 ? '+' : ''}${savedVolume} dB`);
      }
      const suffix = tuningNotes.length > 0 ? `（${tuningNotes.join(' · ')}）` : '';
      pushToast({
        type: 'success',
        message: nextVoiceId
          ? `已保存「${char.name}」的专属音色与语音参数${suffix}`
          : `已保存「${char.name}」的语音参数（未绑定专属音色）${suffix}`,
      });
    } catch (err) {
      pushApiError(err, `保存「${char.name}」语音配置失败`);
    } finally {
      setSavingVoiceCharId(null);
    }
  };

  const handleAuditionCharacter = async (char: CharacterVoiceBinding) => {
    const text = auditionText.trim();
    if (!text) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请先输入试听文本' });
      return;
    }
    const voiceId = (voiceDrafts[char.id] ?? char.tts_voice_id ?? '').trim();
    setAuditioningCharId(char.id);
    setAuditionErrors((prev) => {
      const next = { ...prev };
      delete next[char.id];
      return next;
    });
    try {
      const asset = await m4Api.synthesizeTts({
        character_id: char.id,
        voice_id: voiceId || undefined,
        text,
      });
      setAuditionResults((prev) => ({
        ...prev,
        [char.id]: { asset, runId: Date.now() },
      }));
      // Refresh cache stats quietly after synthesis without discarding unsaved form edits
      try {
        const refreshed = await m4Api.getTtsConfig();
        setTtsConfig((prev) => ({
          ...prev,
          cache_used_bytes: refreshed.cache_used_bytes,
          cache_asset_count: refreshed.cache_asset_count,
        }));
      } catch {
        // ignore secondary stat refresh error
      }
    } catch (err) {
      const msg =
        err instanceof ApiError ? `${err.message} (${err.code})` : '试听合成失败';
      setAuditionErrors((prev) => ({ ...prev, [char.id]: msg }));
      pushApiError(err, `「${char.name}」试听合成失败`);
    } finally {
      setAuditioningCharId(null);
    }
  };

  const handleClearAudioCache = async () => {
    setClearingCache(true);
    try {
      const res = await m4Api.clearAudioCache();
      setAuditionResults({});
      setAuditionErrors({});
      const refreshed = await m4Api.getTtsConfig();
      setTtsConfig((prev) => ({
        ...prev,
        cache_used_bytes: refreshed.cache_used_bytes,
        cache_asset_count: refreshed.cache_asset_count,
      }));
      pushToast({
        type: 'success',
        message: `已清理 ${res.deleted_assets} 条音频缓存${
          res.freed_bytes > 0 ? `（释放 ${formatByteSize(res.freed_bytes)}）` : ''
        }`,
      });
    } catch (err) {
      pushApiError(err, '清理音频缓存失败');
    } finally {
      setClearingCache(false);
    }
  };

  // --- HANDLERS: PROACTIVE ---
  const handleSaveProactiveConfig = async (e: FormEvent) => {
    e.preventDefault();
    setSavingProactive(true);
    try {
      const payload: ProactiveConfigUpdatePayload = {
        enabled: proactiveConfig.enabled,
        quiet_start: proactiveConfig.quiet_start || '23:30',
        quiet_end: proactiveConfig.quiet_end || '08:00',
        intensity: proactiveConfig.intensity,
        daily_limit_per_char: Math.max(0, Math.round(proactiveConfig.daily_limit_per_char)),
        unanswered_pause_after: Math.max(1, Math.round(proactiveConfig.unanswered_pause_after)),
        cooldown_minutes: Math.max(0, Math.round(proactiveConfig.cooldown_minutes)),
        persona_judge_min_score: Math.min(
          100,
          Math.max(0, Math.round(proactiveConfig.persona_judge_min_score)),
        ),
        native_apk_push_enabled: proactiveConfig.native_apk_push_enabled,
        town_event_push_enabled: proactiveConfig.town_event_push_enabled,
        ack_timeout_seconds:
          Number.isFinite(proactiveConfig.ack_timeout_seconds) &&
          proactiveConfig.ack_timeout_seconds > 0
            ? proactiveConfig.ack_timeout_seconds
            : 20,
        ntfy_enabled: proactiveConfig.ntfy_enabled,
        ntfy_url: proactiveConfig.ntfy_url.trim(),
        ntfy_topic: proactiveConfig.ntfy_topic.trim(),
        public_base_url: proactiveConfig.public_base_url.trim(),
      };
      if (ntfyTokenInput.trim()) {
        payload.ntfy_token = ntfyTokenInput.trim();
      } else if (clearNtfyToken) {
        payload.clear_ntfy_token = true;
      }

      const updated = await m4Api.updateProactiveConfig(payload);
      setProactiveConfig(updated);
      setNtfyTokenInput('');
      setClearNtfyToken(false);
      pushToast({ type: 'success', message: '主动消息与推送配置已保存' });
    } catch (err) {
      pushApiError(err, '保存主动消息配置失败');
    } finally {
      setSavingProactive(false);
    }
  };

  const handleSendTestPush = async () => {
    setSendingTestPush(true);
    setTestPushResult(null);
    try {
      const res = await m4Api.sendProactiveTestPush({
        character_id: testPushCharId || undefined,
        text: testPushText.trim() || undefined,
      });
      setTestPushResult(res);

      // Honest UI: only show success when backend confirms ok === true
      if (res.ok) {
        pushToast({
          type: 'success',
          message: `测试推送已发出（通道：${res.delivery_channel || '默认'} · 状态：${res.status}）`,
        });
      } else {
        pushToast({
          type: 'error',
          code: res.status || 'TEST_PUSH_FAILED',
          message: res.error || '测试推送未能送达，请检查 Android App 保活推送服务或 ntfy 备用通道配置',
        });
      }
      // Refresh records table so the test push trace appears immediately
      void loadProactiveRecords(recordsCharFilter, recordsStatusFilter);
    } catch (err) {
      const errMsg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : '测试推送请求失败';
      setTestPushResult({
        ok: false,
        delivery_channel: null,
        status: err instanceof ApiError ? err.code : 'REQUEST_ERROR',
        error: errMsg,
      });
      pushApiError(err, '发送测试推送失败');
    } finally {
      setSendingTestPush(false);
    }
  };

  const cacheMaxBytes = Math.max(1, (ttsConfig.cache_max_mb || 500) * 1024 * 1024);
  const cacheUsagePct = Math.min(100, Math.round((ttsConfig.cache_used_bytes / cacheMaxBytes) * 100));
  const crossMidnight = isCrossMidnight(proactiveConfig.quiet_start, proactiveConfig.quiet_end);
  const parsedCustomRegexes = useMemo(
    () => parseCustomRegexLines(customRegexesText),
    [customRegexesText],
  );
  const customRegexOverCount = parsedCustomRegexes.length > MAX_CUSTOM_REGEXES;
  const customRegexOverLength = parsedCustomRegexes.some(
    (pattern) => pattern.length > MAX_CUSTOM_REGEX_LENGTH,
  );
  const textFilter = ttsConfig.text_filter;
  const llmVoiceEnabled = ttsConfig.llm_voice_enabled ?? LLM_VOICE_DEFAULTS.enabled;
  const allowDefaultVoiceFallback =
    ttsConfig.allow_default_voice_fallback ?? LLM_VOICE_DEFAULTS.allowDefaultVoiceFallback;

  const enabledFilterRuleCount = useMemo(
    () => TTS_FILTER_RULE_OPTIONS.filter((rule) => Boolean(textFilter[rule.key])).length,
    [textFilter],
  );
  const boundVoiceCount = useMemo(
    () => charVoices.filter((ch) => Boolean(ch.tts_voice_id?.trim())).length,
    [charVoices],
  );
  const customVoiceTuningCount = useMemo(
    () =>
      charVoices.filter(
        (ch) =>
          readOptionalTtsNumber(ch.tts_config, 'speed') !== null ||
          readOptionalTtsNumber(ch.tts_config, 'volume') !== null,
      ).length,
    [charVoices],
  );
  const deliveredRecordCount = useMemo(
    () =>
      records.filter(
        (rec) =>
          rec.status === 'acked' ||
          rec.status === 'dispatched' ||
          rec.status === 'fallback_sent',
      ).length,
    [records],
  );

  const ttsAdvancedSummary = `语速 ${ttsConfig.speed.toFixed(2)}x · ${
    proxyUrl.trim() ? '已配代理' : '直连'
  } · 主动语音${llmVoiceEnabled ? '开' : '关'}`;
  const ttsFilterSummary = !textFilter.enabled
    ? '已关闭'
    : `已开启 ${enabledFilterRuleCount} 项规则${
        parsedCustomRegexes.length > 0 ? ` · ${parsedCustomRegexes.length} 条正则` : ''
      }`;
  const charVoicesSummary =
    charVoices.length === 0
      ? '暂无角色'
      : `已配 ${boundVoiceCount} / ${charVoices.length} 位角色音色${
          customVoiceTuningCount > 0 ? ` · ${customVoiceTuningCount} 位专属调参` : ''
        }`;
  const ttsCacheSummary = `${formatByteSize(ttsConfig.cache_used_bytes)} / ${
    ttsConfig.cache_max_mb
  } MB · ${ttsConfig.cache_asset_count} 条`;
  const proactiveAntiSpamSummary = `日上限 ${proactiveConfig.daily_limit_per_char} · 未回 ${proactiveConfig.unanswered_pause_after} 次熔断 · 冷却 ${proactiveConfig.cooldown_minutes} 分 · 裁判 ≥${proactiveConfig.persona_judge_min_score}`;
  const ntfySummary = proactiveConfig.ntfy_enabled
    ? proactiveConfig.ntfy_topic.trim()
      ? `已启用 · ${proactiveConfig.ntfy_topic.trim()}`
      : '已启用 · 待填主题'
    : '未启用（仅用原生 App 可不配）';
  const recordsSummary =
    recordsLoading && records.length === 0
      ? '加载中…'
      : `最近 ${records.length} 条${
          deliveredRecordCount > 0 ? ` · 已送达 ${deliveredRecordCount} 条` : ''
        }`;

  const llmVoiceEnabledId = `${llmVoiceIdPrefix}-llm-voice-enabled`;
  const llmVoiceEnabledHintId = `${llmVoiceIdPrefix}-llm-voice-enabled-hint`;
  const defaultVoiceFallbackId = `${llmVoiceIdPrefix}-default-voice-fallback`;
  const defaultVoiceFallbackHintId = `${llmVoiceIdPrefix}-default-voice-fallback-hint`;

  const nativeApkPushId = `${proactivePushIdPrefix}-native-apk-push`;
  const nativeApkPushHintId = `${proactivePushIdPrefix}-native-apk-push-hint`;
  const townEventPushId = `${proactivePushIdPrefix}-town-event-push`;
  const townEventPushHintId = `${proactivePushIdPrefix}-town-event-push-hint`;
  const ntfyEnabledId = `${proactivePushIdPrefix}-ntfy-enabled`;
  const ntfyEnabledHintId = `${proactivePushIdPrefix}-ntfy-enabled-hint`;
  const ntfyUrlId = `${proactivePushIdPrefix}-ntfy-url`;
  const ntfyTopicId = `${proactivePushIdPrefix}-ntfy-topic`;
  const publicBaseUrlId = `${proactivePushIdPrefix}-public-base-url`;
  const ntfyTokenId = `${proactivePushIdPrefix}-ntfy-token`;
  const clearNtfyTokenId = `${proactivePushIdPrefix}-clear-ntfy-token`;

  return (
    <div className="space-y-6" data-testid="voice-proactive-panel">
      {/* =================================================================== */}
      {/* SECTION 1: FISH AUDIO TTS & CACHE                                   */}
      {/* =================================================================== */}
      <section
        data-testid="tts-settings-section"
        className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
      >
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
          <div>
            <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
              <Volume2 className="w-4 h-4 text-[#C86D4E]" aria-hidden="true" />
              <span>Fish Audio 语音与缓存</span>
            </h2>
            <p className="text-xs text-[#6E6259] mt-0.5">
              常用连接与触发策略直接可见，进阶清洗细则、单角色音色与磁盘缓存按需展开
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium border ${
                ttsConfig.enabled
                  ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#3F6851]'
                  : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#8C7F74]'
              }`}
            >
              引擎供给：{ttsConfig.enabled ? '已开启' : '已关闭'}
            </span>
            <span
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium border ${
                ttsConfig.has_api_key
                  ? 'bg-[#FAF7F2] border-[#E8E0D5] text-[#2C2520]'
                  : 'bg-[#FDF6E9] border-[#EFE0BE] text-[#8A5D1F]'
              }`}
            >
              <KeyRound className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
              {ttsConfig.has_api_key
                ? `已加密 · ${ttsConfig.key_hint || '已保存'}`
                : '未配置 Key'}
            </span>
          </div>
        </div>

        {ttsLoadError && (
          <div className="rounded-2xl bg-[#FDF0EF] border border-[#F2C8C5] px-4 py-3 flex items-center justify-between gap-3 text-xs text-[#A63530]">
            <span className="flex items-center gap-2 min-w-0 break-words">
              <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>{ttsLoadError}</span>
            </span>
            <button
              type="button"
              onClick={() => void loadTtsConfig()}
              className={`px-2.5 py-1 rounded-lg bg-white border border-[#EABAB6] text-[#A63530] hover:bg-[#FCE8E6] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
            >
              重试
            </button>
          </div>
        )}

        {ttsLoading ? (
          <div className="py-8 flex items-center justify-center gap-2 text-xs text-[#8C7F74]">
            <Loader2 className="w-4 h-4 animate-spin text-[#C86D4E]" aria-hidden="true" />
            <span>正在加载语音配置…</span>
          </div>
        ) : (
          <form onSubmit={handleSaveTtsConfig} noValidate className="space-y-5">
            {/* Block 1A: Core Engine Connection (Always Visible, Flat Single-Layer) */}
            <div className="space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[#2C2520]">① 底层语音能力供给</h3>
                  <p className="text-[11px] text-[#7C7066]">
                    控制是否允许调用 Fish Audio / 兼容接口合成音频（启用后即可随时点播消息朗读）
                  </p>
                </div>

                <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] cursor-pointer self-start sm:self-auto">
                  <input
                    type="checkbox"
                    data-testid="tts-input-enabled"
                    checked={ttsConfig.enabled}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({ ...prev, enabled: e.target.checked }))
                    }
                    className={`w-4 h-4 accent-[#5E836D] ${FOCUS_RING_CLS}`}
                  />
                  <span>启用语音引擎供给</span>
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                <div className="space-y-1">
                  <label className="block text-xs font-medium text-[#2C2520]">语音供应商</label>
                  <select
                    data-testid="tts-input-provider"
                    value={ttsConfig.provider}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({ ...prev, provider: e.target.value }))
                    }
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  >
                    <option value="fish_audio">Fish Audio (/v1/tts)</option>
                    <option value="openai_compat">OpenAI 兼容 (/v1/audio/speech)</option>
                  </select>
                </div>

                <div className="space-y-1">
                  <label className="block text-xs font-medium text-[#2C2520]">Base URL</label>
                  <input
                    type="url"
                    data-testid="tts-input-base-url"
                    value={ttsConfig.base_url}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({ ...prev, base_url: e.target.value }))
                    }
                    placeholder="https://api.fish.audio"
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>

                <div className="space-y-1 sm:col-span-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label className="text-xs font-medium text-[#2C2520] flex items-center gap-1.5">
                      <ShieldCheck className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                      <span>Fish Audio API Key（AES-256-GCM 加密存储，永不回显明文）</span>
                    </label>
                    {ttsConfig.has_api_key && (
                      <label className="inline-flex items-center gap-1.5 text-[11px] text-[#A63530] cursor-pointer">
                        <input
                          type="checkbox"
                          data-testid="tts-input-clear-api-key"
                          checked={clearTtsApiKey}
                          onChange={(e) => {
                            setClearTtsApiKey(e.target.checked);
                            if (e.target.checked) setTtsApiKeyInput('');
                          }}
                          className={`w-3.5 h-3.5 accent-[#A63530] ${FOCUS_RING_CLS}`}
                        />
                        <span>清除已保存 Key</span>
                      </label>
                    )}
                  </div>
                  <div className="relative">
                    <input
                      type={showTtsApiKey ? 'text' : 'password'}
                      data-testid="tts-input-api-key"
                      value={ttsApiKeyInput}
                      disabled={clearTtsApiKey}
                      onChange={(e) => setTtsApiKeyInput(e.target.value)}
                      autoComplete="new-password"
                      placeholder={
                        ttsConfig.has_api_key
                          ? `已加密保存（${ttsConfig.key_hint || '已配置'}），留空保持原 Key 不变`
                          : '输入 Fish Audio API Key'
                      }
                      className="w-full pl-3 pr-10 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] disabled:bg-[#F3EEE6] disabled:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <button
                      type="button"
                      onClick={() => setShowTtsApiKey((v) => !v)}
                      aria-pressed={showTtsApiKey}
                      aria-label={showTtsApiKey ? '隐藏 API Key' : '显示 API Key'}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded-md text-[#8C7F74] hover:text-[#2C2520] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    >
                      {showTtsApiKey ? (
                        <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <label className="block text-xs font-medium text-[#2C2520]">默认语音模型</label>
                  <input
                    type="text"
                    data-testid="tts-input-model"
                    value={ttsConfig.model_id}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({ ...prev, model_id: e.target.value }))
                    }
                    placeholder="s2.1-pro"
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                  <div className="flex flex-wrap gap-1.5">
                    {TTS_MODEL_PRESETS.map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        onClick={() =>
                          setTtsConfig((prev) => ({ ...prev, model_id: preset }))
                        }
                        className={`px-2 py-0.5 rounded-lg text-[11px] font-mono border cursor-pointer transition-colors ${FOCUS_RING_CLS} ${
                          ttsConfig.model_id === preset
                            ? 'bg-[#FCEEE8] border-[#E7C2B2] text-[#B35B3D]'
                            : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B3]'
                        }`}
                      >
                        {preset}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-1">
                  <label className="block text-xs font-medium text-[#2C2520]">输出音频格式</label>
                  <select
                    data-testid="tts-input-format"
                    value={ttsConfig.format}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({ ...prev, format: e.target.value }))
                    }
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  >
                    <option value="ogg">OGG / Opus（体积小、省流量推荐）</option>
                    <option value="mp3">MP3（全端通用兼容）</option>
                    <option value="wav">WAV（无损体积较大）</option>
                  </select>
                </div>
              </div>
            </div>

            {/* Block 1B: Auto-Voice Strategy Switches (Core Toggles, Clean Divider) */}
            <div className="border-t border-[#F0E9DE] pt-4 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-[#2C2520] flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                  <span>② 自动语音触发策略（与底层供给严格解耦）</span>
                </h3>
                <p className="text-[11px] text-[#7C7066] mt-0.5">
                  关闭自动策略后不会自动消耗额度，启用引擎时仍可对任意消息手动点击「朗读」按需播放
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="flex items-start gap-2.5 p-3 rounded-xl bg-[#FAF7F2]/65 border border-[#EAE2D7] cursor-pointer hover:border-[#D4C5B3] transition-colors">
                  <input
                    type="checkbox"
                    data-testid="tts-input-auto-phone"
                    checked={ttsConfig.auto_voice_in_phone}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({
                        ...prev,
                        auto_voice_in_phone: e.target.checked,
                      }))
                    }
                    className={`w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0 ${FOCUS_RING_CLS}`}
                  />
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[#2C2520]">手机模式自动附带语音条</div>
                    <p className="text-[11px] text-[#8C7F74] mt-0.5">
                      手机私聊/小群回复完成时自动按需触发语音条合成
                    </p>
                  </div>
                </label>

                <label className="flex items-start gap-2.5 p-3 rounded-xl bg-[#FAF7F2]/65 border border-[#EAE2D7] cursor-pointer hover:border-[#D4C5B3] transition-colors">
                  <input
                    type="checkbox"
                    data-testid="tts-input-auto-autonomous"
                    checked={ttsConfig.auto_voice_autonomous}
                    onChange={(e) =>
                      setTtsConfig((prev) => ({
                        ...prev,
                        auto_voice_autonomous: e.target.checked,
                      }))
                    }
                    className={`w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0 ${FOCUS_RING_CLS}`}
                  />
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[#2C2520]">角色自主发送语音</div>
                    <p className="text-[11px] text-[#8C7F74] mt-0.5">
                      允许角色在合适语境或主动问候中自主选择语音形式
                    </p>
                  </div>
                </label>
              </div>
            </div>

            {/* Collapsible Expert Groups inside the TTS <form> (always mounted in DOM for 100% save fidelity) */}
            <div className="space-y-2.5">
              <DisclosureSection
                testId="tts-advanced-disclosure"
                open={ttsAdvancedOpen}
                onOpenChange={setTtsAdvancedOpen}
                icon={<Sliders className="w-4 h-4" />}
                title="语音进阶参数、代理与主动语音工具"
                summary={ttsAdvancedSummary}
              >
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor="tts-proxy-url-input"
                      className="text-xs font-medium text-[#2C2520]"
                    >
                      代理地址（仅作用于 Fish Audio，默认留空直连）
                    </label>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        data-testid="tts-proxy-preset-local"
                        onClick={() => setProxyUrl(DEFAULT_TTS_PROXY_URL)}
                        className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                          proxyUrl.trim() === DEFAULT_TTS_PROXY_URL
                            ? 'bg-[#FCEEE8] border-[#E7C2B2] text-[#B35B3D]'
                            : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B3]'
                        }`}
                      >
                        本地 SOCKS5 代理 (127.0.0.1:1080)
                      </button>
                      <button
                        type="button"
                        data-testid="tts-proxy-preset-direct"
                        onClick={() => setProxyUrl('')}
                        className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS} ${
                          proxyUrl.trim() === ''
                            ? 'bg-[#FCEEE8] border-[#E7C2B2] text-[#B35B3D]'
                            : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B3]'
                        }`}
                      >
                        直连（清空）
                      </button>
                    </div>
                  </div>
                  <input
                    id="tts-proxy-url-input"
                    type="text"
                    data-testid="tts-proxy-url"
                    value={proxyUrl}
                    onChange={(e) => setProxyUrl(e.target.value)}
                    autoComplete="off"
                    spellCheck={false}
                    placeholder="socks5h://127.0.0.1:1080（留空则直连）"
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                  <p className="text-[11px] text-[#8C7F74] leading-relaxed">
                    仅当服务器无法直连海外接口时按需填写本地代理，不影响模型对话与消息推送。S2 系列与 drama-3 模型会自动转换情绪括号标签并保护代码块原文。
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      全局语速 ({ttsConfig.speed.toFixed(2)}x)
                    </label>
                    <input
                      type="number"
                      data-testid="tts-input-speed"
                      min={0.5}
                      max={2.0}
                      step={0.05}
                      value={ttsConfig.speed}
                      onChange={(e) =>
                        setTtsConfig((prev) => ({
                          ...prev,
                          speed: Number(e.target.value) || 1.0,
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      全局音量增益 (dB)
                    </label>
                    <input
                      type="number"
                      data-testid="tts-input-volume"
                      min={-20}
                      max={20}
                      step={1}
                      value={ttsConfig.volume}
                      onChange={(e) =>
                        setTtsConfig((prev) => ({
                          ...prev,
                          volume: Number(e.target.value) || 0,
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      LRU 缓存上限 (MB)
                    </label>
                    <input
                      type="number"
                      data-testid="tts-input-cache-max-mb"
                      min={10}
                      max={2048}
                      step={10}
                      value={ttsConfig.cache_max_mb}
                      onChange={(e) =>
                        setTtsConfig((prev) => ({
                          ...prev,
                          cache_max_mb: Math.max(10, Number(e.target.value) || 500),
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>
                </div>

                {/* Sub-block: LLM Proactive Voice & Target-Duration Tool (Flattened inside Disclosure) */}
                <div
                  data-testid="tts-llm-voice-section"
                  className="border-t border-[#E6DDD0] pt-3.5 min-w-0"
                >
                  <fieldset className="border-0 p-0 m-0 min-w-0">
                    <legend className="p-0 text-xs font-semibold text-[#2C2520]">
                      <span className="inline-flex items-center gap-1.5">
                        <Mic className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        <span>主动语音与指定时长工具</span>
                      </span>
                    </legend>
                    <p className="text-[11px] text-[#6E6259] mt-1 leading-relaxed">
                      调节角色主动附带语音的频率、单条时长与字数保护，以及未填专属音色时的默认兜底。
                    </p>

                    <div className="mt-3 space-y-3.5">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <div className="flex items-start gap-2.5 p-3 rounded-xl bg-white border border-[#E8E0D5] hover:border-[#D4C5B3] transition-colors min-w-0">
                          <input
                            id={llmVoiceEnabledId}
                            name="llm_voice_enabled"
                            type="checkbox"
                            data-testid="tts-llm-voice-enabled"
                            checked={llmVoiceEnabled}
                            aria-describedby={llmVoiceEnabledHintId}
                            onChange={(e) =>
                              setTtsConfig((prev) => ({
                                ...prev,
                                llm_voice_enabled: e.target.checked,
                              }))
                            }
                            className="w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0 cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                          />
                          <div className="min-w-0 flex-1">
                            <label
                              htmlFor={llmVoiceEnabledId}
                              className="block text-xs font-medium text-[#2C2520] leading-snug cursor-pointer"
                            >
                              允许角色主动附带语音 &amp; 响应“发 N 秒语音”
                            </label>
                            <p
                              id={llmVoiceEnabledHintId}
                              className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed"
                            >
                              开启后支持角色自然附带语音条，及按要求生成指定秒数语音
                            </p>
                          </div>
                        </div>

                        <div className="flex items-start gap-2.5 p-3 rounded-xl bg-white border border-[#E8E0D5] hover:border-[#D4C5B3] transition-colors min-w-0">
                          <input
                            id={defaultVoiceFallbackId}
                            name="allow_default_voice_fallback"
                            type="checkbox"
                            data-testid="tts-default-voice-fallback"
                            checked={allowDefaultVoiceFallback}
                            aria-describedby={defaultVoiceFallbackHintId}
                            onChange={(e) =>
                              setTtsConfig((prev) => ({
                                ...prev,
                                allow_default_voice_fallback: e.target.checked,
                              }))
                            }
                            className="w-4 h-4 mt-0.5 accent-[#5E836D] shrink-0 cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                          />
                          <div className="min-w-0 flex-1">
                            <label
                              htmlFor={defaultVoiceFallbackId}
                              className="block text-xs font-medium text-[#2C2520] leading-snug cursor-pointer"
                            >
                              角色未填音色 ID 时自动使用默认音色
                            </label>
                            <p
                              id={defaultVoiceFallbackHintId}
                              className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed"
                            >
                              留空即可直接发声，随时可到下方角色音色绑定填专属 ID
                            </p>
                          </div>
                        </div>
                      </div>

                      <div
                        className={`grid grid-cols-1 sm:grid-cols-3 gap-3 transition-opacity ${
                          llmVoiceEnabled ? 'opacity-100' : 'opacity-70'
                        }`}
                      >
                        {LLM_VOICE_NUMBER_FIELDS.map((field) => {
                          const inputId = `${llmVoiceIdPrefix}-${field.key}`;
                          const hintId = `${inputId}-hint`;
                          const errId = `${inputId}-error`;
                          const fieldError = llmVoiceErrors[field.key];
                          return (
                            <div key={field.key} className="space-y-1 min-w-0">
                              <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
                                <label
                                  htmlFor={inputId}
                                  className="text-xs font-medium text-[#2C2520]"
                                >
                                  {field.label}
                                </label>
                                <span className="text-[11px] font-mono text-[#6E6259]">
                                  {field.rangeLabel}
                                </span>
                              </div>
                              <input
                                ref={(el) => {
                                  llmVoiceInputRefs.current[field.key] = el;
                                }}
                                id={inputId}
                                name={field.configKey}
                                type="number"
                                inputMode="numeric"
                                autoComplete="off"
                                data-testid={field.testId}
                                min={field.min}
                                max={field.max}
                                step={1}
                                required
                                value={llmVoiceDrafts[field.key]}
                                aria-invalid={fieldError ? true : undefined}
                                aria-describedby={fieldError ? `${hintId} ${errId}` : hintId}
                                onChange={(e) => handleLlmVoiceDraftChange(field.key, e.target.value)}
                                onBlur={(e) => handleLlmVoiceDraftBlur(field.key, e.target.value)}
                                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
                                  fieldError ? 'border-[#D96B64]' : 'border-[#E8E0D5]'
                                }`}
                              />
                              <p
                                id={hintId}
                                className="text-[11px] text-[#6E6259] leading-relaxed"
                              >
                                {field.hint}
                              </p>
                              {fieldError && (
                                <p
                                  id={errId}
                                  role="alert"
                                  className="text-[11px] text-[#A63530] flex items-start gap-1 leading-snug"
                                >
                                  <AlertCircle
                                    className="w-3.5 h-3.5 shrink-0 mt-0.5"
                                    aria-hidden="true"
                                  />
                                  <span>{fieldError}</span>
                                </p>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </fieldset>
                </div>
              </DisclosureSection>

              {/* Block 1C: TTS Spoken Text Regex Filter & Live Preview (Default Collapsed) */}
              <DisclosureSection
                testId="tts-text-filter-disclosure"
                icon={<Filter className="w-4 h-4" />}
                title="朗读正文过滤与情绪标签细则"
                summary={ttsFilterSummary}
              >
                <div data-testid="tts-text-filter-card" className="space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <p className="text-[11px] text-[#7C7066] leading-relaxed">
                      朗读前自动去除动作描写、心声与括号旁白，仅送出台词正文；内置生图标签与思考块始终自动剥离
                    </p>

                    <div className="flex flex-wrap items-center gap-2 self-start sm:self-auto shrink-0">
                      <button
                        type="button"
                        data-testid="tts-filter-reset-btn"
                        onClick={handleResetTextFilter}
                        title="恢复默认过滤规则"
                        className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <RotateCcw className="w-3 h-3" aria-hidden="true" />
                        <span>恢复默认</span>
                      </button>

                      <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-white border border-[#E8E0D5] text-xs font-medium text-[#2C2520] cursor-pointer">
                        <input
                          type="checkbox"
                          data-testid="tts-filter-enabled"
                          checked={textFilter.enabled}
                          onChange={(e) => updateTextFilter({ enabled: e.target.checked })}
                          className={`w-4 h-4 accent-[#5E836D] ${FOCUS_RING_CLS}`}
                        />
                        <span>启用正文正则过滤</span>
                      </label>
                    </div>
                  </div>

                  {!textFilter.enabled && (
                    <div className="rounded-xl bg-[#FDF6E9] border border-[#EFE0BE] px-3 py-2 text-[11px] text-[#8A5D1F]">
                      正文正则过滤总开关已关闭：朗读将保留括号与引号原文，仅自动剥离内置媒体/思考控制标签。
                    </div>
                  )}

                  {/* Toggle pills for each built-in rule */}
                  <div
                    className={`space-y-2 transition-opacity ${
                      textFilter.enabled ? 'opacity-100' : 'opacity-60'
                    }`}
                  >
                    <div className="text-[11px] font-medium text-[#6E6259]">
                      常用过滤规则（点击勾选或取消）
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
                      {TTS_FILTER_RULE_OPTIONS.map((rule) => {
                        const checked = Boolean(textFilter[rule.key]);
                        const activeCls =
                          rule.tone === 'preserve'
                            ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#2F533E]'
                            : 'bg-[#FCEEE8] border-[#E8C5B5] text-[#2C2520]';

                        return (
                          <label
                            key={rule.key}
                            className={`flex items-start gap-2 px-3 py-2 rounded-xl border transition-colors cursor-pointer select-none ${
                              checked
                                ? activeCls
                                : 'bg-white border-[#E8E0D5] text-[#5C5047] hover:border-[#D4C5B3]'
                            }`}
                          >
                            <input
                              type="checkbox"
                              data-testid={rule.testId}
                              checked={checked}
                              onChange={(e) => updateTextFilter({ [rule.key]: e.target.checked })}
                              className={`w-3.5 h-3.5 mt-0.5 shrink-0 ${FOCUS_RING_CLS} ${
                                rule.tone === 'preserve' ? 'accent-[#5E836D]' : 'accent-[#C86D4E]'
                              }`}
                            />
                            <span className="min-w-0 leading-snug">
                              <span className="block text-xs font-medium">
                                {rule.label}
                                {rule.optional && (
                                  <span className="ml-1 text-[10px] font-normal text-[#8C7F74]">
                                    可选
                                  </span>
                                )}
                              </span>
                              <span className="block text-[10px] text-[#7C7066] font-mono truncate mt-0.5">
                                {rule.example}
                              </span>
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </div>

                  {/* Custom regex rules */}
                  <div
                    className={`space-y-1.5 transition-opacity ${
                      textFilter.enabled ? 'opacity-100' : 'opacity-60'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <label
                        htmlFor="tts-filter-custom-regexes-input"
                        className="text-xs font-medium text-[#2C2520]"
                      >
                        自定义正则过滤（每行一条正则，匹配内容将被移除）
                      </label>
                      <span
                        className={`text-[11px] font-mono ${
                          customRegexOverCount || customRegexOverLength
                            ? 'text-[#A63530] font-semibold'
                            : 'text-[#8C7F74]'
                        }`}
                      >
                        {parsedCustomRegexes.length} / {MAX_CUSTOM_REGEXES} 条 · 单条 ≤{' '}
                        {MAX_CUSTOM_REGEX_LENGTH} 字
                      </span>
                    </div>
                    <textarea
                      id="tts-filter-custom-regexes-input"
                      data-testid="tts-filter-custom-regexes"
                      rows={3}
                      value={customRegexesText}
                      onChange={(e) => setCustomRegexesText(e.target.value)}
                      spellCheck={false}
                      placeholder={'每行一条 Python 正则表达式（空行自动忽略），例如：\n\\[旁白：[^\\]]*\\]\n#[^\\s#]+'}
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] leading-relaxed"
                    />
                    {(customRegexOverCount || customRegexOverLength) && (
                      <p className="text-[11px] text-[#A63530]">
                        {customRegexOverCount
                          ? `自定义正则最多支持 ${MAX_CUSTOM_REGEXES} 条，请精简后再保存或试测。`
                          : `存在超过 ${MAX_CUSTOM_REGEX_LENGTH} 字的自定义正则，请缩短后再保存或试测。`}
                      </p>
                    )}
                  </div>

                  {/* Live preview sandbox */}
                  <div className="border-t border-[#E6DDD0] pt-3.5 space-y-2.5">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div>
                        <div className="text-xs font-semibold text-[#2C2520]">实时试测预览</div>
                        <p className="text-[11px] text-[#8C7F74]">
                          使用上方当前勾选与自定义正则即时试测（零外部语音调用、不计费），满意后再点击下方「保存语音配置」
                        </p>
                      </div>
                      <button
                        type="button"
                        data-testid="tts-filter-preview-btn"
                        disabled={filterPreviewLoading}
                        onClick={() => void handlePreviewTtsText()}
                        className={`inline-flex items-center justify-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DFD5] border border-[#EFCBC0] text-[#B35B3D] text-xs font-medium shrink-0 disabled:opacity-50 transition-colors cursor-pointer self-start sm:self-auto ${FOCUS_RING_CLS}`}
                      >
                        {filterPreviewLoading ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <Play className="w-3.5 h-3.5" aria-hidden="true" />
                        )}
                        <span>{filterPreviewLoading ? '试测中…' : '试测过滤结果'}</span>
                      </button>
                    </div>

                    <div className="space-y-1">
                      <label
                        htmlFor="tts-filter-preview-input-el"
                        className="block text-[11px] font-medium text-[#6E6259]"
                      >
                        示例 RP 文本（可直接修改测试）
                      </label>
                      <textarea
                        id="tts-filter-preview-input-el"
                        data-testid="tts-filter-preview-input"
                        rows={3}
                        value={filterPreviewInput}
                        onChange={(e) => setFilterPreviewInput(e.target.value)}
                        placeholder="输入带动作描写、心声或情绪标签的 RP 文本…"
                        className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] leading-relaxed"
                      />
                    </div>

                    <div
                      data-testid="tts-filter-preview-output"
                      className={`rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed ${
                        filterPreviewError
                          ? 'bg-[#FDF0EF] border-[#F2C8C5] text-[#A63530]'
                          : filterPreviewResult
                            ? filterPreviewResult.has_speakable_content &&
                              filterPreviewResult.processed_text
                              ? 'bg-[#F5FAF6] border-[#CFE3D6] text-[#2C2520]'
                              : 'bg-[#FDF6E9] border-[#EFE0BE] text-[#8A5D1F]'
                            : 'bg-white border-dashed border-[#DFD5C7] text-[#8C7F74]'
                      }`}
                    >
                      {filterPreviewError ? (
                        <div className="flex items-start gap-2 break-words">
                          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                          <span>{filterPreviewError}</span>
                        </div>
                      ) : filterPreviewResult ? (
                        filterPreviewResult.has_speakable_content &&
                        filterPreviewResult.processed_text ? (
                          <div className="space-y-1.5">
                            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#3F6851]">
                              <span className="font-semibold">最终送去朗读的纯净正文</span>
                              <span className="font-mono text-[10px] text-[#5C7A68]">
                                模型 {filterPreviewResult.model_id || ttsConfig.model_id || 's2.1-pro'} ·
                                原 {filterPreviewResult.original_text.length} 字 → 朗读{' '}
                                {filterPreviewResult.processed_text.length} 字
                              </span>
                            </div>
                            <div className="whitespace-pre-wrap break-words text-[#2C2520] font-medium">
                              {filterPreviewResult.processed_text}
                            </div>
                          </div>
                        ) : (
                          <div className="space-y-0.5">
                            <div className="font-semibold">过滤后无正文可朗读</div>
                            <div className="text-[11px] opacity-90">
                              该条文本去除非台词内容后没有剩余可朗读文字，实际点播时不会向语音引擎发起空请求。
                            </div>
                          </div>
                        )
                      ) : (
                        <span>
                          点击「试测过滤结果」实时查看最终送往 Fish Audio 的纯净朗读正文。
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              </DisclosureSection>
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                data-testid="tts-save-btn"
                disabled={savingTts}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {savingTts ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>保存语音配置</span>
              </button>
            </div>
          </form>
        )}

        {/* Collapsible Secondary TTS Tools: Per-Character Voices & Audio Cache */}
        <div className="space-y-2.5 pt-1 border-t border-[#F0E9DE]">
          {/* Block 1D: Per-Character Voice Binding & Audition */}
          <DisclosureSection
            testId="tts-character-voices-disclosure"
            icon={<Mic className="w-4 h-4" />}
            title="各角色专属音色覆盖与试听"
            summary={charVoicesSummary}
          >
            <div data-testid="tts-character-voices" className="space-y-3.5">
              <p className="text-[11px] text-[#7C7066] leading-relaxed">
                为每位角色绑定独立的 Fish Audio reference_id 与专属语速/音量（留空自动沿用全局配置），并可直接点击「试听语音」实测发声
              </p>

              <div className="space-y-1">
                <label
                  htmlFor="tts-audition-text-input"
                  className="block text-[11px] font-medium text-[#6E6259]"
                >
                  试听样本文本
                </label>
                <input
                  id="tts-audition-text-input"
                  type="text"
                  data-testid="tts-audition-text"
                  value={auditionText}
                  onChange={(e) => setAuditionText(e.target.value)}
                  placeholder="输入一段测试文本用于角色音色试听…"
                  className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                />
              </div>

              {charVoices.length === 0 ? (
                <div className="rounded-xl bg-white border border-dashed border-[#DFD5C7] p-5 text-center text-xs text-[#8C7F74]">
                  尚未创建角色，请先前往左侧「角色管理」新增角色后再绑定专属音色。
                </div>
              ) : (
                <div className="space-y-2.5">
                  {charVoices.map((ch) => {
                    const draft = voiceDrafts[ch.id] ?? '';
                    const speedDraft = speedDrafts[ch.id] ?? '';
                    const volumeDraft = volumeDrafts[ch.id] ?? '';
                    const savedSpeed = readOptionalTtsNumber(ch.tts_config, 'speed');
                    const savedVolume = readOptionalTtsNumber(ch.tts_config, 'volume');
                    const isDirty =
                      draft.trim() !== (ch.tts_voice_id ?? '').trim() ||
                      speedDraft.trim() !== formatTtsDraftNumber(savedSpeed) ||
                      volumeDraft.trim() !== formatTtsDraftNumber(savedVolume);
                    const isSaving = savingVoiceCharId === ch.id;
                    const isAuditioning = auditioningCharId === ch.id;
                    const auditionHit = auditionResults[ch.id];
                    const auditionErr = auditionErrors[ch.id];

                    return (
                      <div
                        key={ch.id}
                        data-testid={`tts-char-voice-row-${ch.id}`}
                        className="rounded-xl bg-white border border-[#EAE2D7] p-3.5 space-y-2.5"
                      >
                        <div className="flex flex-col sm:flex-row sm:items-center gap-2.5">
                          <div className="flex items-center gap-2.5 min-w-0 sm:w-44 shrink-0">
                            <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#B35B3D] font-semibold text-xs flex items-center justify-center shrink-0">
                              {ch.name.slice(0, 1)}
                            </div>
                            <div className="min-w-0">
                              <div className="flex items-center gap-1.5 min-w-0">
                                <span className="text-xs font-semibold text-[#2C2520] truncate">
                                  {ch.name}
                                </span>
                                {savedSpeed !== null && (
                                  <span className="px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-mono shrink-0">
                                    {savedSpeed.toFixed(2)}x
                                  </span>
                                )}
                              </div>
                              <div className="text-[10px] text-[#8C7F74] font-mono truncate">
                                {ch.id}
                              </div>
                            </div>
                          </div>

                          <input
                            type="text"
                            aria-label={`${ch.name} 专属音色 ID`}
                            data-testid={`tts-char-voice-input-${ch.id}`}
                            value={draft}
                            onChange={(e) =>
                              setVoiceDrafts((prev) => ({ ...prev, [ch.id]: e.target.value }))
                            }
                            placeholder="输入 Fish Audio 32 位 voice_id / reference_id"
                            className="flex-1 min-w-0 px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                          />

                          <div className="flex items-center gap-1.5 shrink-0">
                            <button
                              type="button"
                              data-testid={`tts-char-voice-save-${ch.id}`}
                              disabled={isSaving}
                              onClick={() => void handleSaveCharacterVoice(ch)}
                              className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs font-medium border transition-colors cursor-pointer disabled:opacity-50 ${FOCUS_RING_CLS} ${
                                isDirty
                                  ? 'bg-[#5E836D] hover:bg-[#4D6F5B] border-[#5E836D] text-white'
                                  : 'bg-white hover:bg-[#FAF7F2] border-[#E8E0D5] text-[#2C2520]'
                              }`}
                            >
                              {isSaving ? (
                                <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                              ) : (
                                <Save className="w-3.5 h-3.5" aria-hidden="true" />
                              )}
                              <span>保存音色</span>
                            </button>

                            <button
                              type="button"
                              data-testid={`tts-char-audition-btn-${ch.id}`}
                              disabled={isAuditioning}
                              onClick={() => void handleAuditionCharacter(ch)}
                              className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DFD5] border border-[#EFCBC0] text-[#B35B3D] text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 ${FOCUS_RING_CLS}`}
                            >
                              {isAuditioning ? (
                                <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                              ) : (
                                <Volume2 className="w-3.5 h-3.5" aria-hidden="true" />
                              )}
                              <span>试听语音</span>
                            </button>
                          </div>
                        </div>

                        {/* Per-character TTS Speed & Volume overrides */}
                        <div className="pt-2 border-t border-[#F2ECE3] grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                          <div className="space-y-1 min-w-0">
                            <div className="flex flex-wrap items-center justify-between gap-1.5">
                              <label
                                htmlFor={`tts-char-speed-${ch.id}`}
                                className="text-[11px] font-medium text-[#6E6259]"
                              >
                                专属语速（推荐 0.7–1.5，留空沿用全局）
                              </label>
                              <div className="flex flex-wrap items-center gap-1">
                                {CHAR_SPEED_PRESETS.map((preset) => {
                                  const active =
                                    speedDraft.trim() !== '' &&
                                    Number(speedDraft) === preset;
                                  return (
                                    <button
                                      key={preset}
                                      type="button"
                                      onClick={() =>
                                        setSpeedDrafts((prev) => ({
                                          ...prev,
                                          [ch.id]: String(preset),
                                        }))
                                      }
                                      className={`px-1.5 py-0.5 rounded-md border text-[10px] font-mono transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
                                        active
                                          ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] font-semibold'
                                          : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B3]'
                                      }`}
                                    >
                                      {preset.toFixed(2)}x
                                    </button>
                                  );
                                })}
                                {speedDraft.trim() !== '' && (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setSpeedDrafts((prev) => ({ ...prev, [ch.id]: '' }))
                                    }
                                    className="px-1.5 py-0.5 rounded-md border border-[#E8E0D5] bg-white text-[10px] text-[#7C7066] hover:text-[#2C2520] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                  >
                                    沿用全局
                                  </button>
                                )}
                              </div>
                            </div>
                            <input
                              id={`tts-char-speed-${ch.id}`}
                              type="number"
                              data-testid={`tts-char-speed-input-${ch.id}`}
                              min={0.5}
                              max={2.0}
                              step={0.05}
                              inputMode="decimal"
                              value={speedDraft}
                              onChange={(e) =>
                                setSpeedDrafts((prev) => ({ ...prev, [ch.id]: e.target.value }))
                              }
                              placeholder={`沿用全局 (${ttsConfig.speed.toFixed(2)}x)`}
                              className="w-full px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                            />
                          </div>

                          <div className="space-y-1 min-w-0">
                            <div className="flex flex-wrap items-center justify-between gap-1.5">
                              <label
                                htmlFor={`tts-char-volume-${ch.id}`}
                                className="text-[11px] font-medium text-[#6E6259]"
                              >
                                专属音量增益 dB（-20 ~ 20，留空沿用全局）
                              </label>
                              {volumeDraft.trim() !== '' && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    setVolumeDrafts((prev) => ({ ...prev, [ch.id]: '' }))
                                  }
                                  className="px-1.5 py-0.5 rounded-md border border-[#E8E0D5] bg-white text-[10px] text-[#7C7066] hover:text-[#2C2520] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                >
                                  沿用全局
                                </button>
                              )}
                            </div>
                            <input
                              id={`tts-char-volume-${ch.id}`}
                              type="number"
                              data-testid={`tts-char-volume-input-${ch.id}`}
                              min={-20}
                              max={20}
                              step={1}
                              inputMode="decimal"
                              value={volumeDraft}
                              onChange={(e) =>
                                setVolumeDrafts((prev) => ({ ...prev, [ch.id]: e.target.value }))
                              }
                              placeholder={`沿用全局 (${ttsConfig.volume} dB)`}
                              className="w-full px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                            />
                          </div>
                        </div>

                        {auditionHit && (
                          <div className="pt-1 flex flex-wrap items-center gap-2">
                            <AudioBubble
                              key={`${ch.id}-${auditionHit.runId}`}
                              characterId={ch.id}
                              text={auditionText}
                              voiceId={draft.trim() || ch.tts_voice_id}
                              initialAudioAssetId={auditionHit.asset.asset_id}
                              autoPlay
                              label="试听"
                            />
                            <span className="text-[11px] text-[#7C7066]">
                              {auditionHit.asset.cached ? '命中内容哈希缓存（0 外呼）' : '新合成已缓存'}
                              {auditionHit.asset.byte_size > 0
                                ? ` · ${formatByteSize(auditionHit.asset.byte_size)}`
                                : ''}
                              {auditionHit.asset.format ? ` · ${auditionHit.asset.format.toUpperCase()}` : ''}
                            </span>
                          </div>
                        )}

                        {auditionErr && (
                          <div className="rounded-xl bg-[#FDF0EF] border border-[#F2C8C5] px-3 py-2 text-[11px] text-[#A63530] flex items-center gap-1.5 break-words">
                            <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>{auditionErr}</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </DisclosureSection>

          {/* Block 1E: Audio Cache Usage & Clear */}
          <DisclosureSection
            testId="tts-cache-disclosure"
            icon={<HardDrive className="w-4 h-4 text-[#5E836D]" />}
            title="音频磁盘缓存与清理"
            summary={ttsCacheSummary}
          >
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div className="space-y-2 flex-1 min-w-0">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[#2C2520]">
                    磁盘占用（sha256 去重 + LRU）
                  </span>
                  <span
                    data-testid="tts-cache-stats"
                    className="text-xs font-mono text-[#6E6259]"
                  >
                    {formatByteSize(ttsConfig.cache_used_bytes)} / {ttsConfig.cache_max_mb} MB ·{' '}
                    {ttsConfig.cache_asset_count} 条音频
                  </span>
                </div>
                <div className="w-full h-2 rounded-full bg-[#EFE9DF] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-[width] duration-300 ${
                      cacheUsagePct >= 85 ? 'bg-[#C86D4E]' : 'bg-[#5E836D]'
                    }`}
                    style={{ width: `${cacheUsagePct}%` }}
                  />
                </div>
                <p className="text-[11px] text-[#8C7F74]">
                  清理缓存会删除磁盘音频文件并自动将关联消息的 audio_asset_id 置空，下次点播将重新合成
                </p>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => void loadTtsConfig()}
                  disabled={ttsLoading}
                  title="刷新缓存统计"
                  aria-label="刷新缓存统计"
                  className={`p-2 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259] hover:text-[#2C2520] cursor-pointer disabled:opacity-50 ${FOCUS_RING_CLS}`}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${ttsLoading ? 'animate-spin' : ''}`} aria-hidden="true" />
                </button>

                <button
                  type="button"
                  data-testid="tts-clear-cache-btn"
                  disabled={clearingCache}
                  onClick={() => void handleClearAudioCache()}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8D0CE] text-xs font-medium text-[#A63530] disabled:opacity-50 transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  {clearingCache ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>一键清理音频缓存</span>
                </button>
              </div>
            </div>
          </DisclosureSection>
        </div>
      </section>

      {/* =================================================================== */}
      {/* SECTION 2: PROACTIVE MESSAGING & NTFY PUSH                          */}
      {/* =================================================================== */}
      <section
        data-testid="proactive-settings-section"
        className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
      >
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
          <div className="min-w-0">
            <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
              <BellRing className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
              <span>主动消息与手机推送</span>
            </h2>
            <p className="text-xs text-[#6E6259] mt-0.5 leading-relaxed">
              核心开关、免打扰与通知渠道常驻首屏，熔断阈值、ntfy 备用配置与投递流水按需展开
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium border ${
                proactiveConfig.enabled
                  ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#3F6851]'
                  : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]'
              }`}
            >
              主动消息：{proactiveConfig.enabled ? '已开启' : '已关闭'}
            </span>
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium border ${
                proactiveConfig.native_apk_push_enabled
                  ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#3F6851]'
                  : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]'
              }`}
            >
              App 推送：{proactiveConfig.native_apk_push_enabled ? '已启用' : '已关闭'}
            </span>
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium border ${
                proactiveConfig.ntfy_enabled
                  ? 'bg-[#FCEEE8] border-[#EFCBC0] text-[#B35B3D]'
                  : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]'
              }`}
            >
              ntfy 兜底：{proactiveConfig.ntfy_enabled ? '已启用' : '未启用'}
            </span>
          </div>
        </div>

        {proactiveLoadError && (
          <div className="rounded-2xl bg-[#FDF0EF] border border-[#F2C8C5] px-4 py-3 flex items-center justify-between gap-3 text-xs text-[#A63530]">
            <span className="flex items-center gap-2 min-w-0 break-words">
              <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>{proactiveLoadError}</span>
            </span>
            <button
              type="button"
              onClick={() => void loadProactiveConfig()}
              className={`px-2.5 py-1 rounded-lg bg-white border border-[#EABAB6] text-[#A63530] hover:bg-[#FCE8E6] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
            >
              重试
            </button>
          </div>
        )}

        {proactiveLoading ? (
          <div className="py-8 flex items-center justify-center gap-2 text-xs text-[#8C7F74]">
            <Loader2 className="w-4 h-4 animate-spin text-[#5E836D]" aria-hidden="true" />
            <span>正在加载主动消息与推送配置…</span>
          </div>
        ) : (
          <form onSubmit={handleSaveProactiveConfig} noValidate className="space-y-5">
            {/* Block 2A: Core Proactive Toggle, Quiet Hours & Intensity (Always Visible, Flat Single-Layer) */}
            <div className="space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[#2C2520]">① 主动消息与免打扰</h3>
                  <p className="text-[11px] text-[#7C7066]">
                    控制角色是否主动问候、夜间静默时段与联系频率（支持跨午夜免打扰）
                  </p>
                </div>

                <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] cursor-pointer self-start sm:self-auto">
                  <input
                    type="checkbox"
                    data-testid="proactive-input-enabled"
                    checked={proactiveConfig.enabled}
                    onChange={(e) =>
                      setProactiveConfig((prev) => ({ ...prev, enabled: e.target.checked }))
                    }
                    className={`w-4 h-4 accent-[#5E836D] ${FOCUS_RING_CLS}`}
                  />
                  <span>启用主动消息引擎</span>
                </label>
              </div>

              {/* Quiet Hours */}
              <div className="rounded-2xl bg-[#FAF7F2]/70 border border-[#EAE2D7] p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[#2C2520] flex items-center gap-1.5">
                    <Moon className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                    <span>静默时段（支持跨午夜）</span>
                  </span>
                  {crossMidnight && (
                    <span className="px-2 py-0.5 rounded-md bg-white border border-[#E8E0D5] text-[11px] text-[#6E6259]">
                      跨午夜：当日 {proactiveConfig.quiet_start} 至次日 {proactiveConfig.quiet_end}
                    </span>
                  )}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label className="block text-[11px] text-[#6E6259]">静默开始</label>
                    <input
                      type="time"
                      data-testid="proactive-input-quiet-start"
                      value={proactiveConfig.quiet_start}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({ ...prev, quiet_start: e.target.value }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="block text-[11px] text-[#6E6259]">静默结束</label>
                    <input
                      type="time"
                      data-testid="proactive-input-quiet-end"
                      value={proactiveConfig.quiet_end}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({ ...prev, quiet_end: e.target.value }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>
                </div>
              </div>

              {/* Intensity 3-tier selector */}
              <div className="space-y-1.5" data-testid="proactive-intensity-group">
                <label className="block text-xs font-medium text-[#2C2520]">主动联系强度</label>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  {INTENSITY_OPTIONS.map((opt) => {
                    const active = proactiveConfig.intensity === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        data-testid={`proactive-intensity-${opt.value}`}
                        onClick={() =>
                          setProactiveConfig((prev) => ({ ...prev, intensity: opt.value }))
                        }
                        className={`text-left p-3 rounded-xl border transition-all cursor-pointer ${FOCUS_RING_CLS} ${
                          active
                            ? 'bg-[#FCEEE8] border-[#C86D4E] shadow-xs'
                            : 'bg-white border-[#E8E0D5] hover:border-[#D4C5B3]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className={`text-xs font-semibold ${
                              active ? 'text-[#B35B3D]' : 'text-[#2C2520]'
                            }`}
                          >
                            {opt.label}
                          </span>
                          <span
                            className={`w-3.5 h-3.5 rounded-full border flex items-center justify-center ${
                              active ? 'border-[#C86D4E] bg-[#C86D4E]' : 'border-[#CFC4B5]'
                            }`}
                          >
                            {active && <span className="w-1.5 h-1.5 rounded-full bg-white" />}
                          </span>
                        </div>
                        <p className="text-[11px] text-[#6E6259] mt-1 leading-relaxed">
                          {opt.desc}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Block 2B: Notification Push Channels (Core Always-Visible Switches) */}
            <div className="border-t border-[#F0E9DE] pt-4 space-y-3 min-w-0">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold text-[#2C2520] flex items-center gap-1.5">
                  <Bell className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  <span>② 手机通知栏推送开关</span>
                </h3>
                <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                  优先通过潮汐小镇 Android App 原生保活服务直接弹出系统通知栏，可按需在下方展开开启 ntfy 兜底
                </p>
              </div>

              {/* Primary Channel Card: Android App Native Notification Push */}
              <div
                className={`flex items-start gap-3 p-3.5 rounded-xl border motion-safe:transition-colors min-w-0 ${
                  proactiveConfig.native_apk_push_enabled
                    ? 'bg-[#F5FAF6] border-[#CFE3D6]'
                    : 'bg-white border-[#E8E0D5] hover:border-[#D4C5B3]'
                }`}
              >
                <input
                  id={nativeApkPushId}
                  name="native_apk_push_enabled"
                  type="checkbox"
                  data-testid="proactive-native-apk-push"
                  checked={proactiveConfig.native_apk_push_enabled}
                  aria-describedby={nativeApkPushHintId}
                  onChange={(e) =>
                    setProactiveConfig((prev) => ({
                      ...prev,
                      native_apk_push_enabled: e.target.checked,
                    }))
                  }
                  className="w-4 h-4 mt-0.5 accent-[#5E836D] shrink-0 cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                />
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <label
                      htmlFor={nativeApkPushId}
                      className="text-xs font-semibold text-[#2C2520] leading-snug cursor-pointer inline-flex items-start gap-1.5 min-w-0 break-words"
                    >
                      <Smartphone
                        className="w-3.5 h-3.5 mt-0.5 text-[#5E836D] shrink-0"
                        aria-hidden="true"
                      />
                      <span className="min-w-0">启用 Android App 原生通知栏推送（推荐）</span>
                    </label>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium border shrink-0 ${
                        proactiveConfig.native_apk_push_enabled
                          ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#3F6851]'
                          : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]'
                      }`}
                    >
                      {proactiveConfig.native_apk_push_enabled ? '主力通道' : '已关闭'}
                    </span>
                  </div>
                  <p
                    id={nativeApkPushHintId}
                    className="text-[11px] text-[#6E6259] leading-relaxed break-words"
                  >
                    已安装潮汐小镇 App 并开启保活服务时，直接推送到手机系统通知栏，无需安装第三方 ntfy
                  </p>
                </div>
              </div>

              <div className="flex items-start gap-3 p-3.5 rounded-xl border bg-white border-[#E8E0D5] min-w-0">
                <input
                  id={townEventPushId}
                  name="town_event_push_enabled"
                  type="checkbox"
                  data-testid="toggle-town-event-push"
                  checked={proactiveConfig.town_event_push_enabled ?? true}
                  aria-describedby={townEventPushHintId}
                  onChange={(e) =>
                    setProactiveConfig((prev) => ({
                      ...prev,
                      town_event_push_enabled: e.target.checked,
                    }))
                  }
                  className="w-4 h-4 mt-0.5 accent-[#5E836D] shrink-0 cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                />
                <div className="min-w-0 flex-1 space-y-1">
                  <label
                    htmlFor={townEventPushId}
                    className="block text-xs font-semibold text-[#2C2520] leading-snug cursor-pointer break-words"
                  >
                    小镇动态后台通知（醒来 / 幕后小剧场 / 今日日记）
                  </label>
                  <p
                    id={townEventPushHintId}
                    className="text-[11px] text-[#6E6259] leading-relaxed break-words"
                  >
                    App 切出后台时，在手机系统通知栏弹出角色醒来、幕后小剧场与今日日记提醒（优先走原生保活通道，离线自动降级 ntfy；不占用每日主动消息配额）。
                  </p>
                </div>
              </div>
            </div>

            {/* Collapsible Expert Groups inside the Proactive <form> */}
            <div className="space-y-2.5">
              {/* Advanced Anti-Spam & Circuit Breaker Thresholds */}
              <DisclosureSection
                testId="proactive-antispam-disclosure"
                icon={<ShieldCheck className="w-4 h-4 text-[#5E836D]" />}
                title="高级防骚扰与熔断阈值"
                summary={proactiveAntiSpamSummary}
              >
                <p className="text-[11px] text-[#7C7066] leading-relaxed">
                  调节单角色日配额、连续未回自动熔断、刚聊完冷却与只读人设裁判（fail-closed）分数门槛
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      每角色每日上限
                    </label>
                    <input
                      type="number"
                      data-testid="proactive-input-daily-limit"
                      min={0}
                      max={20}
                      value={proactiveConfig.daily_limit_per_char}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({
                          ...prev,
                          daily_limit_per_char: Math.max(0, Number(e.target.value) || 0),
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <p className="text-[10px] text-[#8C7F74]">含在途 pending 占坑</p>
                  </div>

                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      连续未回熔断阈值
                    </label>
                    <input
                      type="number"
                      data-testid="proactive-input-unanswered-pause"
                      min={1}
                      max={10}
                      value={proactiveConfig.unanswered_pause_after}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({
                          ...prev,
                          unanswered_pause_after: Math.max(1, Number(e.target.value) || 1),
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <p className="text-[10px] text-[#8C7F74]">你再次发言即自动解除</p>
                  </div>

                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      刚聊完冷却 (分钟)
                    </label>
                    <input
                      type="number"
                      data-testid="proactive-input-cooldown"
                      min={0}
                      max={240}
                      value={proactiveConfig.cooldown_minutes}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({
                          ...prev,
                          cooldown_minutes: Math.max(0, Number(e.target.value) || 0),
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <p className="text-[10px] text-[#8C7F74]">避免刚聊完又跳弹窗</p>
                  </div>

                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-[#2C2520]">
                      人设裁判最低分 (0-100)
                    </label>
                    <input
                      type="number"
                      data-testid="proactive-input-judge-score"
                      min={0}
                      max={100}
                      value={proactiveConfig.persona_judge_min_score}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({
                          ...prev,
                          persona_judge_min_score: Math.min(
                            100,
                            Math.max(0, Number(e.target.value) || 0),
                          ),
                        }))
                      }
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <p className="text-[10px] text-[#8C7F74]">低分或超时 fail-closed 丢弃</p>
                  </div>
                </div>
              </DisclosureSection>

              {/* Optional Fallback Channel: Self-hosted ntfy */}
              <DisclosureSection
                testId="proactive-ntfy-disclosure"
                icon={<Bell className="w-4 h-4" />}
                title="ntfy 备用兜底推送配置"
                summary={ntfySummary}
              >
                <div className="flex items-start gap-3 p-3 rounded-xl bg-white border border-[#E8E0D5] hover:border-[#D4C5B3] motion-safe:transition-colors min-w-0">
                  <input
                    id={ntfyEnabledId}
                    name="ntfy_enabled"
                    type="checkbox"
                    data-testid="proactive-input-ntfy-enabled"
                    checked={proactiveConfig.ntfy_enabled}
                    aria-describedby={ntfyEnabledHintId}
                    onChange={(e) =>
                      setProactiveConfig((prev) => ({ ...prev, ntfy_enabled: e.target.checked }))
                    }
                    className="w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0 cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                  />
                  <div className="min-w-0 flex-1 space-y-1">
                    <label
                      htmlFor={ntfyEnabledId}
                      className="block text-xs font-semibold text-[#2C2520] leading-snug cursor-pointer"
                    >
                      启用 ntfy 备用兜底推送（可选）
                    </label>
                    <p
                      id={ntfyEnabledHintId}
                      className="text-[11px] text-[#6E6259] leading-relaxed break-words"
                    >
                      仅在未装 App（纯网页）或 App 被系统强杀时兜底；若仅用原生 App 可直接关闭此项避免未配主题提示
                    </p>
                  </div>
                </div>

                <div
                  className={`grid grid-cols-1 sm:grid-cols-2 gap-3.5 motion-safe:transition-opacity ${
                    proactiveConfig.ntfy_enabled ? 'opacity-100' : 'opacity-70'
                  }`}
                >
                  <div className="space-y-1 min-w-0">
                    <label
                      htmlFor={ntfyUrlId}
                      className="block text-xs font-medium text-[#2C2520]"
                    >
                      ntfy 服务地址
                    </label>
                    <input
                      id={ntfyUrlId}
                      name="ntfy_url"
                      type="url"
                      data-testid="proactive-input-ntfy-url"
                      value={proactiveConfig.ntfy_url}
                      autoComplete="off"
                      autoCorrect="off"
                      autoCapitalize="none"
                      spellCheck={false}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({ ...prev, ntfy_url: e.target.value }))
                      }
                      placeholder="http://127.0.0.1:8415"
                      className="w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="space-y-1 min-w-0">
                    <label
                      htmlFor={ntfyTopicId}
                      className="block text-xs font-medium text-[#2C2520]"
                    >
                      私有主题名 (Topic)
                    </label>
                    <input
                      id={ntfyTopicId}
                      name="ntfy_topic"
                      type="text"
                      data-testid="proactive-input-ntfy-topic"
                      value={proactiveConfig.ntfy_topic}
                      autoComplete="off"
                      autoCorrect="off"
                      autoCapitalize="none"
                      spellCheck={false}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({ ...prev, ntfy_topic: e.target.value }))
                      }
                      placeholder="rp-town-private-topic"
                      className="w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="space-y-1 sm:col-span-2 min-w-0">
                    <label
                      htmlFor={publicBaseUrlId}
                      className="block text-xs font-medium text-[#2C2520]"
                    >
                      Web 访问入口地址（public_base_url，用于点击通知直达手机聊天页）
                    </label>
                    <input
                      id={publicBaseUrlId}
                      name="public_base_url"
                      type="url"
                      data-testid="proactive-input-public-base-url"
                      value={proactiveConfig.public_base_url}
                      autoComplete="off"
                      autoCorrect="off"
                      autoCapitalize="none"
                      spellCheck={false}
                      onChange={(e) =>
                        setProactiveConfig((prev) => ({
                          ...prev,
                          public_base_url: e.target.value,
                        }))
                      }
                      placeholder="https://town.example.com"
                      className="w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="space-y-1 sm:col-span-2 min-w-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <label
                        htmlFor={ntfyTokenId}
                        className="text-xs font-medium text-[#2C2520] flex items-center gap-1.5"
                      >
                        <KeyRound className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                        <span>ntfy Access Token（加密存储，永不回显明文）</span>
                      </label>
                      {proactiveConfig.has_ntfy_token && (
                        <div className="inline-flex items-center gap-1.5 text-[11px] text-[#A63530]">
                          <input
                            id={clearNtfyTokenId}
                            name="clear_ntfy_token"
                            type="checkbox"
                            data-testid="proactive-input-clear-ntfy-token"
                            checked={clearNtfyToken}
                            onChange={(e) => {
                              setClearNtfyToken(e.target.checked);
                              if (e.target.checked) setNtfyTokenInput('');
                            }}
                            className="w-3.5 h-3.5 accent-[#A63530] cursor-pointer rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                          />
                          <label htmlFor={clearNtfyTokenId} className="cursor-pointer">
                            清除已存 Token
                          </label>
                        </div>
                      )}
                    </div>
                    <div className="relative">
                      <input
                        id={ntfyTokenId}
                        name="ntfy_token"
                        type={showNtfyToken ? 'text' : 'password'}
                        data-testid="proactive-input-ntfy-token"
                        value={ntfyTokenInput}
                        disabled={clearNtfyToken}
                        onChange={(e) => setNtfyTokenInput(e.target.value)}
                        autoComplete="new-password"
                        autoCorrect="off"
                        autoCapitalize="none"
                        spellCheck={false}
                        placeholder={
                          proactiveConfig.has_ntfy_token
                            ? `已加密保存（${proactiveConfig.ntfy_token_hint || '已配置'}），留空保持不变`
                            : '输入 ntfy tk_... 访问令牌'
                        }
                        className="w-full min-w-0 pl-3 pr-10 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] disabled:bg-[#F3EEE6] disabled:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                      />
                      <button
                        type="button"
                        onClick={() => setShowNtfyToken((v) => !v)}
                        aria-pressed={showNtfyToken}
                        aria-label={showNtfyToken ? '隐藏 Token' : '显示 Token'}
                        className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded-md text-[#6E6259] hover:text-[#2C2520] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                      >
                        {showNtfyToken ? (
                          <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                        ) : (
                          <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                        )}
                      </button>
                    </div>
                  </div>
                </div>
              </DisclosureSection>
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                data-testid="proactive-save-btn"
                disabled={savingProactive}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6F5B] disabled:opacity-50 text-white text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {savingProactive ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>保存主动与推送配置</span>
              </button>
            </div>
          </form>
        )}

        {/* Block 2C: Compact One-Click Test Push Bar (Clean Divider, No Extra Nested Card) */}
        <div className="border-t border-[#F0E9DE] pt-4 space-y-3">
          <div>
            <h3 className="text-sm font-semibold text-[#2C2520]">③ 一键测试手机推送链路</h3>
            <p className="text-[11px] text-[#7C7066]">
              立即通过当前已保存的推送配置发出一条测试通知，诚实展示真实投递通道与回执结果
            </p>
          </div>

          <div className="flex flex-col sm:flex-row gap-2.5">
            <select
              aria-label="测试推送角色"
              data-testid="proactive-test-char"
              value={testPushCharId}
              onChange={(e) => setTestPushCharId(e.target.value)}
              className="sm:w-44 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
            >
              <option value="">默认 / 系统测试</option>
              {charVoices.map((ch) => (
                <option key={ch.id} value={ch.id}>
                  {ch.name}
                </option>
              ))}
            </select>

            <input
              type="text"
              aria-label="测试推送正文"
              data-testid="proactive-test-text"
              value={testPushText}
              onChange={(e) => setTestPushText(e.target.value)}
              placeholder="输入测试通知正文…"
              className="flex-1 min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
            />

            <button
              type="button"
              data-testid="proactive-test-push-btn"
              disabled={sendingTestPush}
              onClick={() => void handleSendTestPush()}
              className={`inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium shrink-0 transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
            >
              {sendingTestPush ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <Send className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>一键测试手机推送</span>
            </button>
          </div>

          {testPushResult && (
            <div
              data-testid="proactive-test-push-result"
              className={`rounded-xl border px-3.5 py-2.5 text-xs flex items-start gap-2 ${
                testPushResult.ok
                  ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#2F5B43]'
                  : 'bg-[#FDF0EF] border-[#F2C8C5] text-[#A63530]'
              }`}
            >
              {testPushResult.ok ? (
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              ) : (
                <XCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              )}
              <div className="min-w-0 space-y-0.5 break-words">
                <div className="font-medium">
                  {testPushResult.ok ? '测试推送已成功投递' : '测试推送未成功'}
                  {testPushResult.delivery_channel
                    ? ` · 通道：${testPushResult.delivery_channel}`
                    : ''}
                  {testPushResult.status ? ` · 状态：${testPushResult.status}` : ''}
                </div>
                {testPushResult.error && (
                  <div className="text-[11px] opacity-90">{testPushResult.error}</div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Collapsible Ops & Diagnostics: Push History Log & APK Keep-Alive Guide */}
        <div className="space-y-2.5">
          {/* Block 2D: Proactive Records Audit Table */}
          <DisclosureSection
            testId="proactive-records-disclosure"
            icon={<BellRing className="w-4 h-4 text-[#5E836D]" />}
            title="推送投递与拦截历史流水"
            summary={recordsSummary}
          >
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
              <div>
                <h3 id={proactiveRecordsHeadingId} className="text-xs font-semibold text-[#2C2520]">
                  机会 / 质检 / 投递 / 拦截审计流水
                </h3>
                <p className="text-[11px] text-[#7C7066]">
                  全量记录每次触发机会、PersonaJudge 打分、推送通道、降级标记与拦截原因（最近 50 条）
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="按角色筛选推送流水"
                  data-testid="proactive-records-char-filter"
                  value={recordsCharFilter}
                  onChange={(e) => setRecordsCharFilter(e.target.value)}
                  className="px-2.5 py-1.5 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                >
                  <option value="">全部角色</option>
                  {charVoices.map((ch) => (
                    <option key={ch.id} value={ch.id}>
                      {ch.name}
                    </option>
                  ))}
                </select>

                <select
                  aria-label="按状态筛选推送流水"
                  data-testid="proactive-records-status-filter"
                  value={recordsStatusFilter}
                  onChange={(e) => setRecordsStatusFilter(e.target.value)}
                  className="px-2.5 py-1.5 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                >
                  {PROACTIVE_STATUS_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  data-testid="proactive-records-refresh-btn"
                  disabled={recordsLoading}
                  onClick={() =>
                    void loadProactiveRecords(recordsCharFilter, recordsStatusFilter)
                  }
                  className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] disabled:opacity-50 cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${recordsLoading ? 'animate-spin' : ''}`} aria-hidden="true" />
                  <span>刷新</span>
                </button>
              </div>
            </div>

            {recordsError && (
              <div
                role="alert"
                className="rounded-xl bg-[#FDF0EF] border border-[#F2C8C5] px-3.5 py-2.5 text-xs text-[#A63530] flex items-center gap-2"
              >
                <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="break-words">{recordsError}</span>
              </div>
            )}

            <div
              tabIndex={0}
              role="region"
              aria-labelledby={proactiveRecordsHeadingId}
              className={`w-full sm:overflow-x-auto sm:rounded-xl sm:border sm:border-[#EAE2D7] ${FOCUS_RING_CLS}`}
            >
              <table
                data-testid="proactive-records-table"
                className="block sm:table w-full text-left border-collapse text-xs"
              >
                <caption className="visually-hidden">
                  主动消息机会、质检、投递与拦截流水（最近 50 条）
                </caption>
                <thead className="hidden sm:table-header-group">
                  <tr className="bg-[#FAF7F2] border-b border-[#EAE2D7] text-[11px] font-semibold text-[#6E6259]">
                    <th scope="col" className="py-2.5 px-3 whitespace-nowrap">
                      时间 / 角色
                    </th>
                    <th scope="col" className="py-2.5 px-3 whitespace-nowrap">
                      意图与去重键
                    </th>
                    <th scope="col" className="py-2.5 px-3 whitespace-nowrap">
                      状态与通道
                    </th>
                    <th scope="col" className="py-2.5 px-3">
                      质检 / 拦截原因
                    </th>
                  </tr>
                </thead>
                <tbody className="block sm:table-row-group space-y-2.5 sm:space-y-0 sm:divide-y sm:divide-[#F2ECE3] sm:bg-white">
                  {recordsLoading && records.length === 0 ? (
                    <tr className="empty-row block sm:table-row rounded-xl border border-[#EAE2D7] bg-white sm:rounded-none sm:border-0">
                      <td colSpan={4} className="block sm:table-cell py-8 px-4 text-center text-[#8C7F74]">
                        <span className="inline-flex items-center gap-2">
                          <Loader2 className="w-4 h-4 animate-spin text-[#C86D4E]" aria-hidden="true" />
                          正在加载主动推送流水…
                        </span>
                      </td>
                    </tr>
                  ) : records.length === 0 ? (
                    <tr className="empty-row block sm:table-row rounded-xl border border-[#EAE2D7] bg-white sm:rounded-none sm:border-0">
                      <td colSpan={4} className="block sm:table-cell py-8 px-4 text-center text-[#8C7F74]">
                        当前筛选条件下暂无主动消息记录
                      </td>
                    </tr>
                  ) : (
                    records.map((rec) => {
                      const badge = getStatusBadgeMeta(rec.status);
                      const charLabel =
                        rec.character_name || charNameMap.get(rec.character_id) || rec.character_id;
                      const judgeScore =
                        rec.judge_result && typeof rec.judge_result.score === 'number'
                          ? rec.judge_result.score
                          : null;
                      const judgeDecision =
                        rec.judge_result && typeof rec.judge_result.decision === 'string'
                          ? rec.judge_result.decision
                          : null;
                      const rawJudgeReason =
                        rec.judge_result && typeof rec.judge_result.reason === 'string'
                          ? rec.judge_result.reason.trim() || null
                          : null;
                      const rawErrorText = rec.error_text ? rec.error_text.trim() || null : null;
                      const displayJudgeReason = formatProactiveReason(rawJudgeReason);
                      const displayErrorText = formatProactiveReason(rawErrorText);
                      const showErrorText = Boolean(
                        displayErrorText &&
                          rawErrorText !== rawJudgeReason &&
                          displayErrorText !== displayJudgeReason,
                      );

                      return (
                        <tr
                          key={rec.id}
                          data-testid={`proactive-record-row-${rec.id}`}
                          className="block sm:table-row rounded-xl border border-[#EAE2D7] bg-white p-3.5 space-y-2.5 shadow-[0_1px_4px_rgba(44,37,32,0.03)] sm:rounded-none sm:border-0 sm:p-0 sm:space-y-0 sm:shadow-none sm:hover:bg-[#FCFBF8] align-top"
                        >
                          <td className="block sm:table-cell p-0 pb-2 border-b border-[#F2ECE3] sm:border-0 sm:py-2.5 sm:px-3 sm:whitespace-nowrap">
                            <div className="flex items-center justify-between gap-2 sm:block">
                              <div className="font-mono text-[11px] text-[#6E6259]">
                                {formatDateTime(rec.created_at)}
                              </div>
                              <div className="text-xs font-semibold sm:font-medium text-[#2C2520] sm:mt-0.5 truncate">
                                {charLabel}
                              </div>
                            </div>
                          </td>

                          <td className="block sm:table-cell p-0 sm:py-2.5 sm:px-3 sm:max-w-[220px]">
                            <div className="sm:hidden text-[10px] font-medium text-[#8C7F74] mb-0.5">
                              意图与去重键
                            </div>
                            <div className="font-medium text-[#2C2520] break-words">
                              {rec.intent || '—'}
                            </div>
                            <div
                              title={rec.dedupe_key}
                              className="text-[10px] font-mono text-[#8C7F74] break-all sm:break-normal sm:truncate mt-0.5"
                            >
                              {rec.dedupe_key || '—'}
                            </div>
                          </td>

                          <td className="block sm:table-cell p-0 sm:py-2.5 sm:px-3 sm:whitespace-nowrap">
                            <div className="sm:hidden text-[10px] font-medium text-[#8C7F74] mb-1">
                              状态与通道
                            </div>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span
                                className={`inline-flex px-2 py-0.5 rounded-md border text-[11px] font-medium ${badge.className}`}
                              >
                                {badge.label}
                              </span>
                              {rec.fallback_used && (
                                <span className="inline-flex px-1.5 py-0.5 rounded-md bg-[#FDF6E9] border border-[#EFE0BE] text-[#8A5D1F] text-[10px] font-medium">
                                  降级兜底
                                </span>
                              )}
                            </div>
                            <div className="text-[11px] text-[#7C7066] font-mono mt-1 break-all sm:break-normal">
                              {rec.delivery_channel || '—'}
                              {rec.message_id ? ` · msg#${rec.message_id}` : ''}
                            </div>
                          </td>

                          <td className="block sm:table-cell p-0 pt-2 border-t border-dashed border-[#F0EAE0] sm:border-0 sm:py-2.5 sm:px-3 sm:min-w-[180px] sm:max-w-[340px]">
                            <div className="sm:hidden text-[10px] font-medium text-[#8C7F74] mb-1">
                              质检 / 拦截原因
                            </div>
                            {(judgeDecision || judgeScore !== null) && (
                              <div className="flex flex-wrap items-center gap-1.5 mb-1">
                                {judgeDecision && (
                                  <span
                                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                                      judgeDecision === 'send'
                                        ? 'bg-[#EEF5F0] text-[#3F6851]'
                                        : 'bg-[#FDF0EF] text-[#A63530]'
                                    }`}
                                  >
                                    judge:{judgeDecision}
                                  </span>
                                )}
                                {judgeScore !== null && (
                                  <span className="text-[11px] font-mono text-[#6E6259]">
                                    得分 {judgeScore}
                                  </span>
                                )}
                              </div>
                            )}
                            {displayJudgeReason && (
                              <div
                                title={
                                  rawJudgeReason && rawJudgeReason !== displayJudgeReason
                                    ? rawJudgeReason
                                    : undefined
                                }
                                data-reason-code={rawJudgeReason ?? undefined}
                                className="text-[11px] text-[#5B5047] break-words leading-relaxed"
                              >
                                {displayJudgeReason}
                              </div>
                            )}
                            {showErrorText && displayErrorText && (
                              <div
                                title={
                                  rawErrorText && rawErrorText !== displayErrorText
                                    ? rawErrorText
                                    : undefined
                                }
                                data-reason-code={rawErrorText ?? undefined}
                                className={`text-[11px] break-words leading-relaxed ${
                                  displayJudgeReason ? 'mt-0.5' : ''
                                } ${rec.status === 'failed' ? 'text-[#A63530]' : 'text-[#6E6259]'}`}
                              >
                                {displayErrorText}
                              </div>
                            )}
                            {!judgeDecision &&
                              judgeScore === null &&
                              !displayJudgeReason &&
                              !showErrorText && <span className="text-[11px] text-[#A69A8F]">—</span>}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </DisclosureSection>

          {/* Block 2E: Phase 2 Android 16 APK Keep-Alive Health & vivo Guide Entry */}
          <DisclosureSection
            testId="proactive-keepalive-disclosure"
            icon={<Smartphone className="w-4 h-4 text-[#5E836D]" />}
            title="Android APK 保活体检与 vivo 指引"
            summary="Android 16 原生保活 · vivo OriginOS 四件套"
          >
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <p className="text-[11px] text-[#7C7066] leading-relaxed min-w-0 flex-1">
                实时查验原生 remoteMessaging 前台服务、系统通知权限、电池优化豁免与 OkHttp WS 心跳，并查看 vivo OriginOS 保活白名单配置步骤（Web 浏览器访问将安全降级展示只读状态）。
              </p>

              <button
                type="button"
                data-testid="open-keepalive-health-btn"
                onClick={() => navigate('/keepalive')}
                className={`inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-white hover:bg-[#FCEEE8] border border-[#E8D5CB] hover:border-[#C86D4E] text-[#B35B3D] text-xs font-medium shrink-0 transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
              >
                <ShieldCheck className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>查看 APK 保活体检与指引</span>
                <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              </button>
            </div>
          </DisclosureSection>
        </div>
      </section>
    </div>
  );
}
