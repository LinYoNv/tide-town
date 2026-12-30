import type { ChatAssistPromptPreset } from './types';

export interface ChatAssistPromptPresetMeta {
  id: ChatAssistPromptPreset;
  label: string;
  shortLabel: string;
  description: string;
  templatePrompt: string;
}

export const DEFAULT_CHAT_ASSIST_PRESET: ChatAssistPromptPreset = 'auto';

export const CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH = 2000;

export const CHAT_ASSIST_PROMPT_PRESETS: ReadonlyArray<ChatAssistPromptPresetMeta> = [
  {
    id: 'auto',
    label: '自动适配当面/手机（推荐）',
    shortLabel: '自动适配',
    description:
      '当面聊自动融入简短动作、神态与口语对话；手机聊遵循真人发消息的自然短句，不写括号动作。',
    templatePrompt:
      '根据当前聊天频道自动适配风格：\n- 当面聊：以第一人称自然融入简短的动作、神态与口语对话，贴合当前房间氛围，不堆砌辞藻。\n- 手机聊：像真人发微信/QQ 一样使用轻松自然的口语短句接话，不写括号动作或旁白描写。',
  },
  {
    id: 'immersive_rp',
    label: '沉浸 RP 细腻扩写',
    shortLabel: '沉浸 RP',
    description:
      '细腻呈现动作、微表情、语气停顿与环境互动感，适合面对面沉浸扮演与润色短句草稿。',
    templatePrompt:
      '以第一人称进行细腻的沉浸式扮演：在严格保留原意与情绪的前提下，自然补充细微动作、眼神神态、语气停顿与环境互动细节，行文流畅有画面感，不冗长、不抢戏。',
  },
  {
    id: 'casual_daily',
    label: '轻松日常口语',
    shortLabel: '轻松口语',
    description:
      '自然松弛、接梗顺滑、像熟人日常聊天一样接地气，不端着、不写书面八股文。',
    templatePrompt:
      '用熟人日常闲聊的口吻自然回复：语气松弛、接地气、接梗顺滑，像真实生活里随口说出的话；不端着、不套用书面客套话或生硬排比。',
  },
  {
    id: 'concise_short',
    label: '极简短句防词穷',
    shortLabel: '极简短句',
    description: '1~2 句简短直接的口语回复，轻松接住话题并顺手把话头抛回去，不啰嗦。',
    templatePrompt:
      '保持极简干脆：只用 1~2 句简短自然的口语回应，稳稳接住对方话题并顺手把话头抛回去，不展开长篇描写、不啰嗦。',
  },
  {
    id: 'custom',
    label: '自定义扩写提示词',
    shortLabel: '自定义',
    description:
      '使用你自定义的风格与扩写指令（若自定义内容留空，将自动安全回落到「自动适配」内置指令）。',
    templatePrompt: '',
  },
];

const CHAT_ASSIST_PRESET_MAP: ReadonlyMap<ChatAssistPromptPreset, ChatAssistPromptPresetMeta> =
  new Map(CHAT_ASSIST_PROMPT_PRESETS.map((item) => [item.id, item]));

/**
 * Normalize an unknown preset value into a valid `ChatAssistPromptPreset`.
 * Falls back to `DEFAULT_CHAT_ASSIST_PRESET` (`'auto'`) for missing or unrecognized values.
 */
export function normalizeChatAssistPreset(raw: unknown): ChatAssistPromptPreset {
  if (typeof raw !== 'string') return DEFAULT_CHAT_ASSIST_PRESET;
  const cleaned = raw.trim().toLowerCase() as ChatAssistPromptPreset;
  return CHAT_ASSIST_PRESET_MAP.has(cleaned) ? cleaned : DEFAULT_CHAT_ASSIST_PRESET;
}

/**
 * Resolve display metadata for a preset value (automatically normalized with `'auto'` fallback).
 */
export function getChatAssistPresetMeta(preset: unknown): ChatAssistPromptPresetMeta {
  const normalized = normalizeChatAssistPreset(preset);
  return CHAT_ASSIST_PRESET_MAP.get(normalized) ?? CHAT_ASSIST_PROMPT_PRESETS[0];
}
