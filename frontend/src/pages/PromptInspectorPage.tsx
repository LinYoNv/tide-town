import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Eye,
  Layers,
  Code2,
  Blocks,
  RefreshCw,
  ChevronDown,
  ChevronUp,
  ArrowUp,
  ArrowDown,
  Save,
  Copy,
  Check,
  AlertTriangle,
  Sparkles,
  Loader2,
  Clock,
  Sliders,
  Globe2,
  MessageSquare,
  Play,
  X,
} from 'lucide-react';
import { api, apiRequest } from '../lib/api';
import {
  TRACE_PURPOSE_FILTERS,
  buildTraceFilterQuery,
  extractDecisionViewModel,
  formatDecisionDropdownPreview,
  formatTracePurposeLabel,
  isDecisionTrace,
  resolveLlmStatsOverview,
  type DecisionAnswerItem,
  type DecisionTraceViewModel,
  type TracePurposeFilter,
} from '../lib/decisionTraceHelpers';
import type {
  Character,
  LlmCallTrace,
  LlmStatsResponse,
  PromptManifest,
  PromptManifestSlot,
  PromptSection,
  PromptSlot,
  TownPlace,
} from '../lib/types';
import { useAppStore } from '../stores/appStore';

type ActiveTab = 'inspect' | 'slots';

interface PromptPreviewMessage {
  role?: string;
  content?: unknown;
  [key: string]: unknown;
}

interface PromptPreviewResponse {
  system_prompt: string;
  messages: PromptPreviewMessage[];
  manifest: PromptManifest;
}

const HAS_NATIVE_FOCUSGROUP =
  typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const TAB_FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const INPUT_FOCUS_WARM =
  'focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const INPUT_FOCUS_SAGE =
  'focus:border-[#5E836D] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#456B54]';

function scrollTabIntoView(el: HTMLElement | null) {
  el?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
    container: 'nearest',
  } as ScrollIntoViewOptions);
}

function handleTabListKeyDown(e: KeyboardEvent<HTMLDivElement>) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isEdge = e.key === 'Home' || e.key === 'End';
  if (!isArrow && !isEdge) return;
  if (HAS_NATIVE_FOCUSGROUP && isArrow) return;

  const tabs = Array.from(
    e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'),
  );
  if (tabs.length <= 1) return;
  const currentIndex = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (currentIndex === -1) return;

  e.preventDefault();
  let nextIndex = currentIndex;
  if (e.key === 'ArrowRight') nextIndex = (currentIndex + 1) % tabs.length;
  else if (e.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
  else if (e.key === 'Home') nextIndex = 0;
  else if (e.key === 'End') nextIndex = tabs.length - 1;

  const nextTab = tabs[nextIndex];
  nextTab?.focus();
  scrollTabIntoView(nextTab ?? null);
}

function formatPreviewMessageContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === 'string') return part;
        if (part && typeof part === 'object') {
          const rec = part as Record<string, unknown>;
          if (typeof rec.text === 'string') return rec.text;
          if (rec.type === 'image_url' || rec.image_url) return '[图片附件]';
        }
        return JSON.stringify(part);
      })
      .join('\n');
  }
  if (content === null || content === undefined) return '';
  return JSON.stringify(content, null, 2);
}

const SECTION_META: Record<
  PromptSection,
  { title: string; subtitle: string; badgeClass: string; borderClass: string }
> = {
  static_prefix: {
    title: '静态前缀区',
    subtitle: '稳定不变的规则、人设与场景基础块（利于前缀缓存命中）',
    badgeClass: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D8CC]',
    borderClass: 'border-l-[#C86D4E]',
  },
  history: {
    title: '历史对话区',
    subtitle: '按角色可见性隔离筛选后的上下文消息流',
    badgeClass: 'bg-[#EEF1F5] text-[#4C627A] border-[#D6DFEA]',
    borderClass: 'border-l-[#5D7A99]',
  },
  dynamic_tail: {
    title: '动态尾注区（KV-Cache 隔离）',
    subtitle: '末尾动态注入的 <live_state>、通道规则与即时状态标签',
    badgeClass: 'bg-[#ECF4EE] text-[#456B54] border-[#C9E0CF]',
    borderClass: 'border-l-[#5E836D]',
  },
};

const DEFAULT_EXPANDED_SLOTS = new Set([
  'persona',
  'character_persona',
  'user_persona',
  'town_world',
  'world_scene',
  'scene_context',
  'place_room_scene',
  'live_state',
  'custom_text',
  'system_rules',
]);

function inferSection(slot: Pick<PromptManifestSlot, 'section' | 'slot_key'>): PromptSection {
  if (
    slot.section === 'static_prefix' ||
    slot.section === 'history' ||
    slot.section === 'dynamic_tail'
  ) {
    return slot.section;
  }
  const key = (slot.slot_key || '').toLowerCase();
  if (key.includes('history')) return 'history';
  if (
    key.includes('live_state') ||
    key.includes('dynamic') ||
    key.includes('channel') ||
    key.includes('tail')
  ) {
    return 'dynamic_tail';
  }
  return 'static_prefix';
}

function formatTraceTime(iso: string): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function formatCompactTokens(val: number): string {
  if (!Number.isFinite(val) || val <= 0) return '0';
  if (val >= 1_000_000) return `${(val / 1_000_000).toFixed(2)}M`;
  if (val >= 1_000) return `${(val / 1_000).toFixed(1)}k`;
  return String(Math.round(val));
}

function formatQuestionTypeMeta(type: string): { label: string; badgeClass: string } {
  switch (type) {
    case 'noul':
      return {
        label: 'noul · 概率判别',
        badgeClass: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D8CC]',
      };
    case 'choice':
      return {
        label: 'choice · 分类单选',
        badgeClass: 'bg-[#FEF3E6] text-[#9A5517] border-[#F3D1A7]',
      };
    case 'score':
      return {
        label: 'score · 数值评分',
        badgeClass: 'bg-[#ECF4EE] text-[#355A44] border-[#C9E0CF]',
      };
    default:
      return {
        label: type || 'unknown',
        badgeClass: 'bg-[#F2ECE3] text-[#6E6259] border-[#E4DACB]',
      };
  }
}

function DecisionAnswerCard({ answer }: { answer: DecisionAnswerItem }) {
  const typeMeta = formatQuestionTypeMeta(answer.type);
  const showNoul = answer.noulPercent !== null;
  const showChoice = answer.choice !== null;
  const showScore = answer.score !== null;

  return (
    <div
      data-testid={`decision-answer-${answer.qid}`}
      className="rounded-2xl border border-[#EAE2D7] bg-[#FCFBF8] p-3.5 sm:p-4 space-y-2.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <span className="font-mono text-xs sm:text-sm font-semibold text-[#2C2520] break-all">
            {answer.qid}
          </span>
          <span
            className={`px-2 py-0.5 rounded-lg border text-[10.5px] font-medium ${typeMeta.badgeClass}`}
          >
            {typeMeta.label}
          </span>
        </div>
        {answer.confidencePercent !== null && (
          <span className="px-2 py-0.5 rounded-lg border border-[#D6DFEA] bg-[#EEF1F5] text-[#4C627A] text-[11px] font-medium tabular-nums shrink-0">
            置信度 {answer.confidencePercent.toFixed(1)}%
          </span>
        )}
      </div>

      {/* noul: 0-100% progress bar */}
      {showNoul && answer.noulPercent !== null && (
        <div className="space-y-1.5">
          <div className="flex items-baseline justify-between gap-2">
            <span
              className={`text-lg font-bold tabular-nums ${
                answer.noulPercent >= 50 ? 'text-[#B35B3D]' : 'text-[#6E6259]'
              }`}
            >
              {answer.noulPercent.toFixed(1)}%
            </span>
            {answer.noul !== null && (
              <span className="text-[11px] font-mono text-[#8C7F74] tabular-nums">
                noul = {answer.noul.toFixed(4)}
              </span>
            )}
          </div>
          <div
            role="progressbar"
            aria-label={`${answer.qid} 概率`}
            aria-valuenow={answer.noulPercent}
            aria-valuemin={0}
            aria-valuemax={100}
            className="h-2.5 w-full rounded-full bg-[#EFE8DC] overflow-hidden"
          >
            <div
              className={`h-full rounded-full transition-all ${
                answer.noulPercent >= 50 ? 'bg-[#C86D4E]' : 'bg-[#BCA895]'
              }`}
              style={{ width: `${Math.max(0, Math.min(100, answer.noulPercent))}%` }}
            />
          </div>
          <div className="flex justify-between text-[10px] font-mono text-[#9C8F84] tabular-nums">
            <span>0%</span>
            <span>50%</span>
            <span>100%</span>
          </div>
        </div>
      )}

      {/* choice: highlighted selection + sorted probability bars */}
      {showChoice && answer.choice !== null && (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span
              data-testid={`decision-choice-selected-${answer.qid}`}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-[#FCEEE8] border border-[#E7BFA9] text-[#9E4226] text-xs font-mono font-semibold break-all"
            >
              <Check className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>{answer.choice}</span>
            </span>
            {answer.choiceDescription && (
              <span className="text-xs text-[#6E6259] break-words">{answer.choiceDescription}</span>
            )}
          </div>

          {answer.probabilities.length > 0 && (
            <div data-testid={`decision-prob-bars-${answer.qid}`} className="space-y-1.5 pt-0.5">
              <div className="text-[11px] text-[#8C7F74]">候选概率分布（按概率降序）</div>
              <div className="space-y-1.5">
                {answer.probabilities.map((prob) => (
                  <div key={prob.label} className="flex items-center gap-2.5 text-xs min-w-0">
                    <div className="w-28 sm:w-36 shrink-0 flex items-center gap-1 min-w-0">
                      <span
                        title={prob.label}
                        className={`font-mono truncate ${
                          prob.isSelected ? 'font-semibold text-[#9E4226]' : 'text-[#5A4F47]'
                        }`}
                      >
                        {prob.label}
                      </span>
                      {prob.isSelected && (
                        <span className="px-1 py-0.25 rounded bg-[#FCEEE8] text-[#B35B3D] text-[9.5px] font-semibold shrink-0">
                          命中
                        </span>
                      )}
                    </div>
                    <div className="flex-1 h-2 rounded-full bg-[#EFE8DC] overflow-hidden min-w-0">
                      <div
                        className={`h-full rounded-full ${
                          prob.isSelected ? 'bg-[#C86D4E]' : 'bg-[#CFC1B0]'
                        }`}
                        style={{ width: `${Math.max(0, Math.min(100, prob.percent))}%` }}
                      />
                    </div>
                    <span
                      className={`w-12 text-right font-mono text-[11px] tabular-nums shrink-0 ${
                        prob.isSelected ? 'font-semibold text-[#9E4226]' : 'text-[#6E6259]'
                      }`}
                    >
                      {prob.percent.toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* score: numeric score + optional confidence bar */}
      {showScore && answer.score !== null && (
        <div className="space-y-2">
          <div className="flex items-baseline gap-2">
            <span className="text-lg font-mono font-bold text-[#2C2520] tabular-nums">
              {answer.score}
            </span>
            <span className="text-[11px] text-[#8C7F74]">分值 (score)</span>
          </div>
          {answer.confidencePercent !== null && (
            <div className="space-y-1">
              <div className="flex justify-between text-[11px] text-[#6E6259] tabular-nums">
                <span>模型置信度</span>
                <span className="font-mono">{answer.confidencePercent.toFixed(1)}%</span>
              </div>
              <div className="h-2 w-full rounded-full bg-[#EFE8DC] overflow-hidden">
                <div
                  className="h-full rounded-full bg-[#5E836D]"
                  style={{ width: `${Math.max(0, Math.min(100, answer.confidencePercent))}%` }}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {!showNoul && !showChoice && !showScore && (
        <div className="text-xs text-[#8C7F74] italic">（本题暂无可展示的答案字段）</div>
      )}
    </div>
  );
}

function DecisionTraceInspector({
  viewModel,
  stateExpanded,
  onToggleStateExpanded,
  questionsExpanded,
  onToggleQuestionsExpanded,
  copiedState,
  onCopyState,
}: {
  viewModel: DecisionTraceViewModel;
  stateExpanded: boolean;
  onToggleStateExpanded: () => void;
  questionsExpanded: boolean;
  onToggleQuestionsExpanded: () => void;
  copiedState: boolean;
  onCopyState: () => void;
}) {
  const answerChoiceByQid = useMemo(() => {
    const map = new Map<string, string>();
    for (const ans of viewModel.answers) {
      if (ans.choice !== null) map.set(ans.qid, ans.choice);
    }
    return map;
  }, [viewModel.answers]);

  return (
    <div data-testid="decision-trace-view" className="space-y-4">
      {/* Card 1: Decision Results Overview (Answers) */}
      <section
        data-testid="decision-answers-card"
        className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3.5 shadow-[0_2px_12px_rgba(44,37,32,0.03)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#F2ECE3]">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <Sparkles className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[#2C2520]">决策结果概览（Answers）</h3>
            <span className="px-2 py-0.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] font-mono text-[#6E6259] tabular-nums">
              {viewModel.answers.length} 题
            </span>
          </div>
          <span
            className={`px-2 py-0.5 rounded-lg text-[11px] font-medium ${
              viewModel.isOk
                ? 'bg-[#ECF4EE] text-[#355A44]'
                : viewModel.isAborted
                  ? 'bg-[#FEF3E6] text-[#9A5517]'
                  : 'bg-[#FDF0EF] text-[#9E2F2A]'
            }`}
          >
            {viewModel.isOk ? '解析成功' : viewModel.isAborted ? '请求已取消' : '调用异常'}
          </span>
        </div>

        {/* Aborted / Error diagnostic callout */}
        {viewModel.isAborted && (
          <div
            data-testid="decision-aborted-banner"
            className="rounded-2xl border border-[#F2D4A6] bg-[#FEF7EC] px-3.5 py-3 text-xs text-[#8A5415] space-y-1"
          >
            <div className="font-semibold flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>本次决策请求已中止（{viewModel.abortReason || 'cancelled'}）</span>
            </div>
            <p className="text-[#7C5A2C] leading-relaxed">
              通常由新消息打断、并发竞速取消或调用方主动中止触发；该记录不计入有效平均耗时统计。
            </p>
          </div>
        )}

        {viewModel.isError && (
          <div
            role="alert"
            data-testid="decision-error-banner"
            className="rounded-2xl border border-[#F0C8C5] bg-[#FDF0EF] px-3.5 py-3 text-xs text-[#9E2F2A] space-y-1.5"
          >
            <div className="flex flex-wrap items-center gap-2 font-semibold">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span className="font-mono break-all">
                {viewModel.errorCode || 'DECISION_ERROR'}
              </span>
              {viewModel.statusCode !== null && (
                <span className="px-1.5 py-0.5 rounded bg-white/80 border border-[#F0C8C5] font-mono text-[10.5px]">
                  HTTP {viewModel.statusCode}
                </span>
              )}
              {viewModel.fallbackTriggered && (
                <span className="px-1.5 py-0.5 rounded bg-[#FEF3E6] border border-[#F3D1A7] text-[#9A5517] text-[10.5px]">
                  已触发回退路由
                </span>
              )}
            </div>
            <p className="leading-relaxed break-words">
              {viewModel.errorMessage || '决策模型上游返回异常，未产出有效答案。'}
            </p>
          </div>
        )}

        {viewModel.answers.length > 0 ? (
          <div className="space-y-2.5">
            {viewModel.answers.map((ans) => (
              <DecisionAnswerCard key={ans.qid} answer={ans} />
            ))}
          </div>
        ) : (
          !viewModel.isAborted &&
          !viewModel.isError && (
            <div className="text-xs text-[#8C7F74] italic py-2 text-center">
              （本条决策调用未记录结构化答案明细，可点击右上角「原始出站 JSON」核对响应元信息）
            </div>
          )
        )}
      </section>

      {/* Card 2: Structured Questions */}
      <section
        data-testid="decision-questions-card"
        className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3 shadow-[0_2px_12px_rgba(44,37,32,0.03)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#F2ECE3]">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <Blocks className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[#2C2520]">结构化提问（Questions）</h3>
            <span className="px-2 py-0.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] font-mono text-[#6E6259] tabular-nums">
              {viewModel.questions.length} 题
            </span>
          </div>
          <button
            type="button"
            aria-expanded={questionsExpanded}
            onClick={onToggleQuestionsExpanded}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] cursor-pointer ${FOCUS_RING_CLS}`}
          >
            <span>{questionsExpanded ? '收起提问' : '展开提问'}</span>
            {questionsExpanded ? (
              <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
            )}
          </button>
        </div>

        {questionsExpanded &&
          (viewModel.questions.length === 0 ? (
            <div className="text-xs text-[#8C7F74] italic py-1">
              （本条请求未记录结构化提问列表）
            </div>
          ) : (
            <div className="space-y-2.5">
              {viewModel.questions.map((q, idx) => {
                const typeMeta = formatQuestionTypeMeta(q.type);
                const selectedChoice = answerChoiceByQid.get(q.qid) ?? null;
                return (
                  <div
                    key={q.qid}
                    data-testid={`decision-question-${q.qid}`}
                    className="rounded-2xl border border-[#EAE2D7] border-l-4 border-l-[#5E836D] bg-[#FCFBF8] p-3.5 space-y-2"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[11px] font-mono text-[#9C8F84]">#{idx + 1}</span>
                      <span className="font-mono text-xs sm:text-sm font-semibold text-[#2C2520] break-all">
                        {q.qid}
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded-lg border text-[10.5px] font-medium ${typeMeta.badgeClass}`}
                      >
                        {typeMeta.label}
                      </span>
                    </div>

                    {q.instructions ? (
                      <p className="text-xs text-[#3D352E] leading-relaxed whitespace-pre-wrap break-words">
                        {q.instructions}
                      </p>
                    ) : (
                      <p className="text-xs text-[#9C8F84] italic">（未记录 instructions 文本）</p>
                    )}

                    {q.criteria.length > 0 && (
                      <div className="space-y-1.5 pt-1 border-t border-[#F0EAE0]">
                        <div className="text-[11px] font-medium text-[#7D7066]">
                          选项标准（Criteria）
                        </div>
                        <ul className="space-y-1">
                          {q.criteria.map((c) => {
                            const isMatched = selectedChoice !== null && selectedChoice === c.key;
                            return (
                              <li
                                key={c.key}
                                className={`flex flex-wrap items-baseline gap-2 rounded-xl px-2.5 py-1.5 text-xs border ${
                                  isMatched
                                    ? 'bg-[#FFF8F4] border-[#E7BFA9]'
                                    : 'bg-white border-[#EFE8DC]'
                                }`}
                              >
                                <span
                                  className={`font-mono font-semibold break-all ${
                                    isMatched ? 'text-[#9E4226]' : 'text-[#2C2520]'
                                  }`}
                                >
                                  {c.key}
                                </span>
                                {isMatched && (
                                  <span className="px-1.5 py-0.25 rounded bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-semibold">
                                    命中
                                  </span>
                                )}
                                {c.description && (
                                  <span className="text-[#6E6259] break-words">
                                    {c.description}
                                  </span>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
      </section>

      {/* Card 3: Input Context (State / Input) */}
      <section
        data-testid="decision-state-card"
        className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3 shadow-[0_2px_12px_rgba(44,37,32,0.03)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#F2ECE3]">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <MessageSquare className="w-4 h-4 text-[#B35B3D] shrink-0" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[#2C2520]">
              输入现场（{viewModel.stateSource === 'input' ? 'Input' : 'State'}）
            </h3>
            <span className="px-2 py-0.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] font-mono text-[#6E6259] tabular-nums">
              {viewModel.stateChars.toLocaleString()} 字
            </span>
            {viewModel.stateSource && (
              <span className="px-2 py-0.5 rounded-lg bg-[#F4EFE6] text-[10.5px] font-mono text-[#7D7066]">
                {viewModel.stateSource === 'input'
                  ? 'body.input'
                  : viewModel.stateSource === 'state'
                    ? 'body.state'
                    : 'manifest.slots'}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {viewModel.stateText !== null && viewModel.stateText.length > 0 && (
              <button
                type="button"
                onClick={onCopyState}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {copiedState ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                    <span>已复制</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>复制现场</span>
                  </>
                )}
              </button>
            )}
            <button
              type="button"
              data-testid="decision-state-toggle"
              aria-expanded={stateExpanded}
              onClick={onToggleStateExpanded}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] cursor-pointer ${FOCUS_RING_CLS}`}
            >
              <span>{stateExpanded ? '收起现场' : '展开现场'}</span>
              {stateExpanded ? (
                <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>

        {stateExpanded &&
          (viewModel.stateText !== null && viewModel.stateText.length > 0 ? (
            <pre
              data-testid="decision-state-text"
              className="p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EAE2D7] text-xs leading-relaxed text-[#2C2520] whitespace-pre-wrap break-words font-mono max-h-[420px] overflow-y-auto"
            >
              {viewModel.stateText}
            </pre>
          ) : (
            <div className="text-xs text-[#9C8F84] italic py-1">
              （本条决策请求未记录输入现场文本）
            </div>
          ))}
      </section>
    </div>
  );
}

function PromptLivePreviewDialog({
  open,
  onClose,
  characters,
  places,
  defaultCharacterId,
}: {
  open: boolean;
  onClose: () => void;
  characters: Character[];
  places: TownPlace[];
  defaultCharacterId?: string | null;
}) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const charSelectRef = useRef<HTMLSelectElement | null>(null);
  const closingByPropRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const previewSeqRef = useRef(0);

  const headingId = useId();
  const charFieldId = useId();
  const channelFieldId = useId();
  const roomFieldId = useId();
  const inputFieldId = useId();

  const [selectedCharId, setSelectedCharId] = useState<string>('');
  const [channel, setChannel] = useState<'in_person' | 'phone'>('in_person');
  const [selectedRoomId, setSelectedRoomId] = useState<string>('');
  const [sampleInput, setSampleInput] = useState<string>('');
  const [submittedSample, setSubmittedSample] = useState<string>('');
  const [running, setRunning] = useState<boolean>(false);
  const [result, setResult] = useState<PromptPreviewResponse | null>(null);
  const [expandedPreviewSlots, setExpandedPreviewSlots] = useState<Record<string, boolean>>({});
  const [copiedPreview, setCopiedPreview] = useState(false);

  const allRooms = useMemo(
    () =>
      places.flatMap((p) =>
        p.rooms.map((r) => ({
          id: r.id,
          name: r.name,
          placeName: p.name,
        })),
      ),
    [places],
  );

  // Initialize default character when dialog opens or character list populates
  useEffect(() => {
    if (!open || characters.length === 0) return;
    setSelectedCharId((prev) => {
      if (prev && characters.some((c) => c.id === prev)) return prev;
      if (defaultCharacterId && characters.some((c) => c.id === defaultCharacterId)) {
        return defaultCharacterId;
      }
      const firstEnabled = characters.find((c) => c.enabled) ?? characters[0];
      return firstEnabled.id;
    });
  }, [open, characters, defaultCharacterId]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
      charSelectRef.current?.focus();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) return;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (dialog.open && pressedOutside && isOutside(e)) dialog.close('');
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  const handleDialogClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const runPreview = useCallback(async () => {
    if (!selectedCharId) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请先选择要预演的角色' });
      return;
    }
    const seq = ++previewSeqRef.current;
    setRunning(true);
    try {
      const resolvedRoomId = selectedRoomId || null;
      const resolvedRoomKey =
        channel === 'phone'
          ? `phone:${selectedCharId}`
          : resolvedRoomId
            ? `room:${resolvedRoomId}`
            : null;
      const res = await apiRequest<PromptPreviewResponse>('/api/prompt/preview', {
        method: 'POST',
        body: JSON.stringify({
          character_id: selectedCharId,
          channel,
          room_id: resolvedRoomId,
          room_key: resolvedRoomKey,
          // Preserve raw user input verbatim without .trim()
          sample_message: sampleInput.length > 0 ? sampleInput : null,
        }),
      });
      if (seq !== previewSeqRef.current) return;
      setResult(res);
      setSubmittedSample(sampleInput);
      const nextExpanded: Record<string, boolean> = {};
      (res.manifest?.slots ?? []).forEach((slot, idx) => {
        const uid = `${slot.slot_key}-${idx}`;
        const hasText = Boolean(slot.rendered_text && slot.rendered_text.length > 0);
        nextExpanded[uid] =
          hasText &&
          (slot.slot_key === 'live_state' ||
            slot.slot_key === 'relevant_memories' ||
            slot.slot_key === 'worldbook_dynamic' ||
            (slot.rendered_text?.length ?? 0) <= 450);
      });
      setExpandedPreviewSlots(nextExpanded);
    } catch (err) {
      if (seq !== previewSeqRef.current) return;
      pushApiError(err, '实时预演提示词失败');
    } finally {
      if (seq === previewSeqRef.current) {
        setRunning(false);
      }
    }
  }, [selectedCharId, channel, selectedRoomId, sampleInput, pushApiError, pushToast]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runPreview();
  };

  const handleCopyPreviewJson = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
      setCopiedPreview(true);
      window.setTimeout(() => setCopiedPreview(false), 1800);
    } catch {
      pushToast({ type: 'error', code: 'CLIPBOARD_ERROR', message: '无法写入剪贴板，请手动复制' });
    }
  };

  const previewSlots = result?.manifest?.slots ?? [];
  const staticPrefixSlots = useMemo(
    () =>
      previewSlots
        .map((slot, idx) => ({ slot, uid: `${slot.slot_key}-${idx}` }))
        .filter(({ slot }) => inferSection(slot) === 'static_prefix'),
    [previewSlots],
  );
  const dynamicTailSlots = useMemo(
    () =>
      previewSlots
        .map((slot, idx) => ({ slot, uid: `${slot.slot_key}-${idx}` }))
        .filter(({ slot }) => inferSection(slot) === 'dynamic_tail'),
    [previewSlots],
  );
  const historySlots = useMemo(
    () =>
      previewSlots
        .map((slot, idx) => ({ slot, uid: `${slot.slot_key}-${idx}` }))
        .filter(({ slot }) => inferSection(slot) === 'history'),
    [previewSlots],
  );

  const staticChars = staticPrefixSlots.reduce(
    (sum, it) => sum + (it.slot.chars ?? it.slot.rendered_text?.length ?? 0),
    0,
  );
  const dynamicChars = dynamicTailSlots.reduce(
    (sum, it) => sum + (it.slot.chars ?? it.slot.rendered_text?.length ?? 0),
    0,
  );
  const historyChars = historySlots.reduce(
    (sum, it) => sum + (it.slot.chars ?? it.slot.rendered_text?.length ?? 0),
    0,
  );
  const totalPreviewChars =
    typeof result?.manifest?.total_chars === 'number' && result.manifest.total_chars > 0
      ? result.manifest.total_chars
      : staticChars + dynamicChars + historyChars;
  const estimatedPreviewTokens =
    result?.manifest?.estimated_tokens !== undefined
      ? Number(result.manifest.estimated_tokens)
      : Math.ceil(totalPreviewChars / 2.2);
  const previewMessages = result?.messages ?? [];
  const previewDropped = result?.manifest?.dropped_items ?? [];
  const selectedCharObj = characters.find((c) => c.id === selectedCharId) ?? null;

  const renderSlotList = (items: Array<{ slot: PromptManifestSlot; uid: string }>, borderCls: string) => {
    if (items.length === 0) {
      return (
        <div className="text-xs text-[#8C7F74] italic py-2">
          （当前条件下本区无启用的拼装槽位）
        </div>
      );
    }
    return (
      <div className="space-y-2">
        {items.map(({ slot, uid }) => {
          const chars = slot.chars ?? slot.rendered_text?.length ?? 0;
          const isOpen = Boolean(expandedPreviewSlots[uid]);
          const hasText = Boolean(slot.rendered_text && slot.rendered_text.length > 0);
          return (
            <div
              key={uid}
              data-testid={`prompt-preview-slot-${slot.slot_key}`}
              className={`rounded-xl border border-[#EAE2D7] border-l-4 ${borderCls} bg-[#FCFBF8] overflow-hidden`}
            >
              <button
                type="button"
                aria-expanded={isOpen}
                onClick={() =>
                  setExpandedPreviewSlots((prev) => ({ ...prev, [uid]: !prev[uid] }))
                }
                className={`w-full px-3 py-2 flex items-center justify-between gap-2 text-left hover:bg-[#F7F2EA] transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
              >
                <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                  <span className="text-xs font-medium text-[#2C2520]">
                    {slot.display_name || slot.slot_key}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-[#F2ECE3] text-[#6E6259] text-[10px] font-mono">
                    {slot.slot_key}
                  </span>
                  {slot.truncated && (
                    <span className="px-1.5 py-0.5 rounded bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium">
                      已截断
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="text-[11px] font-mono text-[#6E6259]">
                    {chars.toLocaleString()} 字
                  </span>
                  {isOpen ? (
                    <ChevronUp className="w-3.5 h-3.5 text-[#9C8F84]" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5 text-[#9C8F84]" aria-hidden="true" />
                  )}
                </div>
              </button>
              {isOpen && (
                <div className="px-3 pb-3 pt-1 border-t border-[#F0EAE0] space-y-1.5">
                  {slot.matched_entries && slot.matched_entries.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1 text-[11px]">
                      <span className="text-[#8C7F74]">命中世界书：</span>
                      {slot.matched_entries.map((m, i) => (
                        <span
                          key={i}
                          className="px-1.5 py-0.5 rounded bg-[#ECF4EE] text-[#355A44] font-mono"
                        >
                          {m.name || m.id}
                          {m.hit ? ` (${m.hit})` : ''}
                        </span>
                      ))}
                    </div>
                  )}
                  {hasText ? (
                    <pre className="p-2.5 rounded-lg bg-white border border-[#EAE2D7] text-[11px] leading-relaxed text-[#2C2520] whitespace-pre-wrap break-words font-mono max-h-60 overflow-y-auto">
                      {slot.rendered_text}
                    </pre>
                  ) : (
                    <div className="text-[11px] text-[#9C8F84] italic py-0.5">（本槽位输出为空）</div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid={open ? 'prompt-live-preview-dialog' : undefined}
      aria-labelledby={headingId}
      onClose={handleDialogClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{ width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 56rem)' }}
    >
      {open && (
        <div className="flex flex-col min-h-0 max-h-[calc(85dvh-var(--sat)-var(--sab))]">
          {/* Dialog Header */}
          <div className="px-5 py-4 border-b border-[#EFE8DC] bg-[#FFFDFA] flex items-start justify-between gap-3 shrink-0">
            <div className="min-w-0">
              <h1
                id={headingId}
                className="text-sm sm:text-base font-bold text-[#2C2520] flex items-center gap-2"
              >
                <Sparkles className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <span>提示词实时预演（Dry-Run）</span>
              </h1>
              <p className="text-xs text-[#6E6259] mt-0.5">
                不消耗模型额度、不写入聊天记录，实时查看 <code className="font-mono">static_prefix</code> /{' '}
                <code className="font-mono">live_state</code> / <code className="font-mono">history</code> 拼装结构与 Token 估算
              </p>
            </div>
            <button
              type="button"
              data-testid="prompt-preview-close-btn"
              onClick={() => dialogRef.current?.close('close')}
              aria-label="关闭实时预演"
              className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1.5 rounded-lg text-[#8C7F74] hover:bg-[#F4EFE6] hover:text-[#2C2520] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          {/* Scrollable Body */}
          <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-4 bg-[#FAF7F2]/50">
            {/* Configuration Form */}
            <form
              onSubmit={handleSubmit}
              className="bg-white border border-[#E8E0D5] rounded-2xl p-4 space-y-3"
            >
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="space-y-1 min-w-0">
                  <label htmlFor={charFieldId} className="block text-[11px] font-medium text-[#6E6259]">
                    角色
                  </label>
                  <select
                    ref={charSelectRef}
                    id={charFieldId}
                    data-testid="prompt-preview-character-select"
                    autoFocus
                    value={selectedCharId}
                    onChange={(e) => setSelectedCharId(e.target.value)}
                    disabled={characters.length === 0}
                    className={`w-full min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
                  >
                    {characters.length === 0 ? (
                      <option value="">暂无可用角色</option>
                    ) : (
                      characters.map((ch) => (
                        <option key={ch.id} value={ch.id}>
                          {ch.name}
                          {ch.room_name ? `（当前在 ${ch.room_name}）` : ''}
                        </option>
                      ))
                    )}
                  </select>
                </div>

                <div className="space-y-1 min-w-0">
                  <label htmlFor={channelFieldId} className="block text-[11px] font-medium text-[#6E6259]">
                    对话通道
                  </label>
                  <select
                    id={channelFieldId}
                    data-testid="prompt-preview-channel-select"
                    value={channel}
                    onChange={(e) => setChannel(e.target.value as 'in_person' | 'phone')}
                    className={`w-full min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
                  >
                    <option value="in_person">当面聊天（in_person）</option>
                    <option value="phone">手机消息（phone）</option>
                  </select>
                </div>

                <div className="space-y-1 min-w-0">
                  <label htmlFor={roomFieldId} className="block text-[11px] font-medium text-[#6E6259]">
                    场景房间
                  </label>
                  <select
                    id={roomFieldId}
                    data-testid="prompt-preview-room-select"
                    value={selectedRoomId}
                    onChange={(e) => setSelectedRoomId(e.target.value)}
                    className={`w-full min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
                  >
                    <option value="">
                      自动跟随角色当前房间
                      {selectedCharObj?.room_name ? `（${selectedCharObj.room_name}）` : ''}
                    </option>
                    {allRooms.map((rm) => (
                      <option key={rm.id} value={rm.id}>
                        {rm.placeName} · {rm.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="space-y-1">
                <label htmlFor={inputFieldId} className="block text-[11px] font-medium text-[#6E6259]">
                  模拟用户输入的一句话（可选，用于实时测试世界书命中与记忆召回）
                </label>
                <textarea
                  id={inputFieldId}
                  data-testid="prompt-preview-input"
                  rows={2}
                  value={sampleInput}
                  onChange={(e) => setSampleInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (
                      e.key === 'Enter' &&
                      (e.ctrlKey || e.metaKey) &&
                      !(e.nativeEvent.isComposing || e.keyCode === 229)
                    ) {
                      e.preventDefault();
                      void runPreview();
                    }
                  }}
                  placeholder="例如：今天天气真好，我们去海边咖啡馆喝拿铁吧？（留空也可直接预演当前上下文）"
                  className={`w-full px-3 py-2 rounded-xl bg-[#FAF7F2] focus:bg-white border border-[#E8E0D5] text-xs text-[#2C2520] leading-relaxed ${INPUT_FOCUS_WARM}`}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                <span className="text-[11px] text-[#8C7F74]">
                  按 <kbd className="px-1.5 py-0.5 rounded bg-[#F4EFE6] border border-[#E8E0D5] font-mono text-[10px]">Ctrl+Enter</kbd> 快速预演
                </span>
                <div className="flex items-center gap-2">
                  {result && (
                    <button
                      type="button"
                      onClick={() => void handleCopyPreviewJson()}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {copiedPreview ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                          <span>已复制预演 JSON</span>
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>复制结果</span>
                        </>
                      )}
                    </button>
                  )}
                  <button
                    type="submit"
                    data-testid="prompt-preview-run-btn"
                    disabled={running || !selectedCharId}
                    aria-busy={running || undefined}
                    className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shadow-xs transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    {running ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Play className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>{running ? '拼装预演中…' : '立即预演'}</span>
                  </button>
                </div>
              </div>
            </form>

            {/* Preview Results */}
            {result ? (
              <div data-testid="prompt-preview-result" className="space-y-4">
                {/* Summary Metrics */}
                <div
                  data-testid="prompt-preview-summary"
                  className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 text-xs"
                >
                  <div className="bg-white rounded-xl px-3 py-2.5 border border-[#E8E0D5]">
                    <div className="text-[11px] text-[#8C7F74]">估算 Token</div>
                    <div className="font-mono font-bold text-[#C86D4E] mt-0.5">
                      ~{estimatedPreviewTokens.toLocaleString()}
                    </div>
                  </div>
                  <div className="bg-white rounded-xl px-3 py-2.5 border border-[#E8E0D5]">
                    <div className="text-[11px] text-[#8C7F74]">总字符数</div>
                    <div className="font-mono font-semibold text-[#2C2520] mt-0.5">
                      {totalPreviewChars.toLocaleString()}
                    </div>
                  </div>
                  <div className="bg-white rounded-xl px-3 py-2.5 border border-[#E8E0D5]">
                    <div className="text-[11px] text-[#8C7F74]">static_prefix</div>
                    <div className="font-mono font-semibold text-[#B35B3D] mt-0.5">
                      {staticChars.toLocaleString()} 字
                    </div>
                  </div>
                  <div className="bg-white rounded-xl px-3 py-2.5 border border-[#E8E0D5]">
                    <div className="text-[11px] text-[#8C7F74]">live_state / 尾注</div>
                    <div className="font-mono font-semibold text-[#456B54] mt-0.5">
                      {dynamicChars.toLocaleString()} 字
                    </div>
                  </div>
                  <div className="bg-white rounded-xl px-3 py-2.5 border border-[#E8E0D5]">
                    <div className="text-[11px] text-[#8C7F74]">history 消息</div>
                    <div className="font-mono font-semibold text-[#4C627A] mt-0.5">
                      {previewMessages.length} 条 · {historyChars.toLocaleString()} 字
                    </div>
                  </div>
                </div>

                {/* Memory Route Metadata Strip */}
                {(result.manifest?.route_layer ||
                  Array.isArray(result.manifest?.recalled_memory_ids)) && (
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    {result.manifest?.route_layer && (
                      <span className="px-2.5 py-1 rounded-lg bg-[#EEF4F0] border border-[#CFE3D6] text-[#355A44] font-mono">
                        route_layer: {result.manifest.route_layer}
                      </span>
                    )}
                    {Array.isArray(result.manifest?.recalled_memory_ids) && (
                      <span className="px-2.5 py-1 rounded-lg bg-white border border-[#E8E0D5] text-[#5C5047] font-mono">
                        召回记忆: {(result.manifest.recalled_memory_ids as unknown[]).length} 条
                      </span>
                    )}
                    {Boolean(result.manifest?.degraded_to_fts) && (
                      <span className="px-2.5 py-1 rounded-lg bg-[#FDF4E2] border border-[#ECD39E] text-[#9A6520]">
                        已降级纯 FTS5
                      </span>
                    )}
                  </div>
                )}

                {/* Section 1: static_prefix */}
                <section
                  data-testid="prompt-preview-static-prefix"
                  className="bg-white border border-[#E8E0D5] rounded-2xl p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#F2ECE3]">
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded-lg border text-xs font-semibold bg-[#FCEEE8] text-[#B35B3D] border-[#F3D8CC]">
                        static_prefix · 静态前缀区
                      </span>
                      <span className="text-[11px] font-mono text-[#8C7F74]">
                        {staticPrefixSlots.length} 个槽位 · {staticChars.toLocaleString()} chars
                      </span>
                    </div>
                  </div>
                  {renderSlotList(staticPrefixSlots, 'border-l-[#C86D4E]')}
                </section>

                {/* Section 2: live_state & dynamic_tail */}
                <section
                  data-testid="prompt-preview-live-state"
                  className="bg-white border border-[#E8E0D5] rounded-2xl p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#F2ECE3]">
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded-lg border text-xs font-semibold bg-[#ECF4EE] text-[#456B54] border-[#C9E0CF]">
                        live_state · 动态尾注区（KV-Cache 隔离）
                      </span>
                      <span className="text-[11px] font-mono text-[#8C7F74]">
                        {dynamicTailSlots.length} 个槽位 · {dynamicChars.toLocaleString()} chars
                      </span>
                    </div>
                  </div>
                  {renderSlotList(dynamicTailSlots, 'border-l-[#5E836D]')}
                </section>

                {/* Section 3: history */}
                <section
                  data-testid="prompt-preview-history"
                  className="bg-white border border-[#E8E0D5] rounded-2xl p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#F2ECE3]">
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded-lg border text-xs font-semibold bg-[#EEF1F5] text-[#4C627A] border-[#D6DFEA]">
                        history · 历史对话与模拟输入
                      </span>
                      <span className="text-[11px] font-mono text-[#8C7F74]">
                        {previewMessages.length} 条消息 · {historyChars.toLocaleString()} chars
                      </span>
                    </div>
                  </div>

                  {previewMessages.length === 0 ? (
                    <div className="text-xs text-[#8C7F74] italic py-1">
                      （当前角色在该视图下暂无历史消息；可在上方输入一句话参与预演）
                    </div>
                  ) : (
                    <div className="space-y-1.5 max-h-64 overflow-y-auto pr-1">
                      {previewMessages.map((msg, idx) => {
                        const role = String(msg.role ?? 'user');
                        const isSimulatedTail =
                          submittedSample.length > 0 && idx === previewMessages.length - 1 && role === 'user';
                        return (
                          <div
                            key={idx}
                            className={`rounded-xl border px-3 py-2 text-xs space-y-1 ${
                              isSimulatedTail
                                ? 'bg-[#FFF9F5] border-[#E7BFA9]'
                                : 'bg-[#FCFBF8] border-[#EAE2D7]'
                            }`}
                          >
                            <div className="flex items-center gap-2">
                              <span
                                className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-semibold ${
                                  role === 'assistant'
                                    ? 'bg-[#EEF4F0] text-[#355A44]'
                                    : role === 'system'
                                      ? 'bg-[#F4EFE6] text-[#6E6259]'
                                      : 'bg-[#FCEEE8] text-[#B35B3D]'
                                }`}
                              >
                                {role}
                              </span>
                              <span className="text-[10px] font-mono text-[#9C8F84]">#{idx + 1}</span>
                              {isSimulatedTail && (
                                <span className="text-[10px] font-semibold text-[#C86D4E]">
                                  本次模拟输入
                                </span>
                              )}
                            </div>
                            <pre className="text-[11px] text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words font-mono">
                              {formatPreviewMessageContent(msg.content)}
                            </pre>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </section>

                {/* Dropped Items Warning */}
                {previewDropped.length > 0 && (
                  <section className="bg-[#FFF9F2] border border-[#F1DAC0] rounded-2xl p-3.5 space-y-2">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-[#9A5517]">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>本轮预算裁切记录 ({previewDropped.length})</span>
                    </div>
                    <ul className="space-y-1 text-xs text-[#6E4A24]">
                      {previewDropped.map((item, idx) => (
                        <li
                          key={idx}
                          className="flex flex-wrap items-center gap-2 bg-white/80 px-2.5 py-1.5 rounded-lg border border-[#F4E3CE]"
                        >
                          <span className="font-mono font-semibold text-[#9A5517]">
                            {item.source || 'unknown'}
                          </span>
                          <span className="text-[#6E6259]">{item.reason || JSON.stringify(item)}</span>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
              </div>
            ) : (
              <div className="bg-white border border-dashed border-[#E2D6C5] rounded-2xl p-6 text-center text-xs text-[#8C7F74]">
                选择角色与场景，输入测试语句后点击「立即预演」，即可实时查看完整拼装槽位与 Token 估算。
              </div>
            )}
          </div>
        </div>
      )}
    </dialog>
  );
}

export function PromptInspectorPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();

  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const bootstrapLoaded = useAppStore((s) => s.bootstrapLoaded);
  const loadBootstrap = useAppStore((s) => s.loadBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const urlTraceId = searchParams.get('traceId');
  const urlTab: ActiveTab = searchParams.get('tab') === 'slots' ? 'slots' : 'inspect';

  const [activeTab, setActiveTab] = useState<ActiveTab>(urlTab);
  const [viewMode, setViewMode] = useState<'blocks' | 'raw'>('blocks');
  const [purposeFilter, setPurposeFilter] = useState<TracePurposeFilter>('all');
  const [previewOpen, setPreviewOpen] = useState(false);

  const [activeTrace, setActiveTrace] = useState<LlmCallTrace | null>(null);
  const [traces, setTraces] = useState<LlmCallTrace[]>([]);
  const [loadingInspect, setLoadingInspect] = useState(true);
  const [loadingTraceList, setLoadingTraceList] = useState(false);
  const [loadingTraceDetail, setLoadingTraceDetail] = useState(false);
  const [decisionStateExpanded, setDecisionStateExpanded] = useState(true);
  const [decisionQuestionsExpanded, setDecisionQuestionsExpanded] = useState(true);
  const [copiedDecisionState, setCopiedDecisionState] = useState(false);

  // C3 LLM Routing & KV-Cache Aggregate Stats
  const [statsHours, setStatsHours] = useState<24 | 168>(24);
  const [llmStats, setLlmStats] = useState<LlmStatsResponse | null>(null);
  const [statsLoadedHours, setStatsLoadedHours] = useState<24 | 168 | null>(null);
  const [loadingStats, setLoadingStats] = useState(false);
  const [statsError, setStatsError] = useState<string | null>(null);
  const statsSeqRef = useRef(0);
  const statsLoadedHoursRef = useRef<24 | 168 | null>(null);

  const [expandedSlots, setExpandedSlots] = useState<Record<string, boolean>>({});
  const [copiedTarget, setCopiedTarget] = useState<'wire' | 'meta' | null>(null);

  // Slots Editor state
  const [slots, setSlots] = useState<PromptSlot[]>([]);
  const [loadingSlots, setLoadingSlots] = useState(false);
  const [savingSlots, setSavingSlots] = useState(false);
  const [slotsDirty, setSlotsDirty] = useState(false);

  // Town world prompt quick editor state
  const [townWorldDraft, setTownWorldDraft] = useState('');
  const [savingWorld, setSavingWorld] = useState(false);

  // Deduplication & race-guard refs (URL is the single source of truth for trace selection)
  const hasLoadedListRef = useRef(false);
  const requestedTraceKeyRef = useRef<string | null>(null);
  const inspectSeqRef = useRef(0);
  const listSeqRef = useRef(0);
  const detailSeqRef = useRef(0);
  const purposeFilterRef = useRef<TracePurposeFilter>(purposeFilter);
  purposeFilterRef.current = purposeFilter;
  const activeTabRef = useRef<ActiveTab>(activeTab);
  activeTabRef.current = activeTab;
  const urlTraceIdRef = useRef<string | null>(urlTraceId);
  urlTraceIdRef.current = urlTraceId;
  const activeTraceIdRef = useRef<string | null>(null);
  activeTraceIdRef.current = activeTrace?.id ?? null;
  const tracesRef = useRef<LlmCallTrace[]>([]);
  tracesRef.current = traces;

  const topTabIdPrefix = useId();
  const topTabListRef = useRef<HTMLDivElement | null>(null);
  const prevTopTabRef = useRef<ActiveTab | null>(null);

  const charNameMap = useMemo(
    () => new Map(characters.map((c) => [c.id, c.name])),
    [characters],
  );

  useEffect(() => {
    if (!bootstrapLoaded) {
      void loadBootstrap();
    }
  }, [bootstrapLoaded, loadBootstrap]);

  useEffect(() => {
    activeTabRef.current = urlTab;
    setActiveTab(urlTab);
  }, [urlTab]);

  useEffect(() => {
    if (prevTopTabRef.current !== null && prevTopTabRef.current !== activeTab) {
      const activeEl = topTabListRef.current?.querySelector<HTMLElement>('[aria-selected="true"]');
      scrollTabIntoView(activeEl ?? null);
    }
    prevTopTabRef.current = activeTab;
  }, [activeTab]);

  useEffect(() => {
    setTownWorldDraft(systemConfig?.town_world_prompt ?? '');
  }, [systemConfig?.town_world_prompt]);

  const initExpandedForTrace = useCallback((trace: LlmCallTrace | null) => {
    setDecisionStateExpanded(true);
    setDecisionQuestionsExpanded(true);
    if (!trace?.manifest?.slots) {
      setExpandedSlots({});
      return;
    }
    const next: Record<string, boolean> = {};
    trace.manifest.slots.forEach((slot, idx) => {
      const uid = `${slot.slot_key}-${idx}`;
      const hasText = Boolean(slot.rendered_text && slot.rendered_text.length > 0);
      next[uid] =
        hasText &&
        (DEFAULT_EXPANDED_SLOTS.has(slot.slot_key) || (slot.rendered_text?.length ?? 0) <= 600);
    });
    setExpandedSlots(next);
  }, []);

  const loadInspectData = useCallback(
    async (explicitTraceId?: string | null, filterOverride?: TracePurposeFilter) => {
      const activeFilter = filterOverride ?? purposeFilterRef.current;
      hasLoadedListRef.current = true;
      requestedTraceKeyRef.current = explicitTraceId || '__LATEST__';
      const seq = ++inspectSeqRef.current;
      // Supersede any in-flight list or single-trace loads
      listSeqRef.current += 1;
      detailSeqRef.current += 1;
      setLoadingTraceList(false);
      setLoadingTraceDetail(false);
      setLoadingInspect(true);
      try {
        const queryParams = buildTraceFilterQuery(activeFilter, 80);
        const [traceList, primaryTrace] = await Promise.all([
          api.getTraces(queryParams),
          explicitTraceId
            ? api.getTraceById(explicitTraceId)
            : activeFilter === 'all'
              ? api.getLatestChatTrace()
              : Promise.resolve(null),
        ]);
        if (seq !== inspectSeqRef.current) return;
        setTraces(traceList);
        let chosen = primaryTrace;
        if (!chosen && traceList.length > 0) {
          chosen = traceList[0];
        }
        setActiveTrace(chosen ?? null);
        initExpandedForTrace(chosen ?? null);
      } catch (err) {
        if (seq !== inspectSeqRef.current) return;
        requestedTraceKeyRef.current = activeTraceIdRef.current;
        pushApiError(err, '加载提示词透视记录失败');
      } finally {
        if (seq === inspectSeqRef.current) {
          setLoadingInspect(false);
        }
      }
    },
    [initExpandedForTrace, pushApiError],
  );

  const loadSingleTrace = useCallback(
    async (traceId: string | null) => {
      const targetKey = traceId || '__LATEST__';
      requestedTraceKeyRef.current = targetKey;
      const seq = ++detailSeqRef.current;
      setLoadingTraceDetail(true);
      try {
        const detail = traceId
          ? await api.getTraceById(traceId)
          : await api.getLatestChatTrace();
        if (seq !== detailSeqRef.current) return;
        const chosen = detail ?? (!traceId && tracesRef.current.length > 0 ? tracesRef.current[0] : null);
        setActiveTrace(chosen ?? null);
        initExpandedForTrace(chosen ?? null);
      } catch (err) {
        if (seq !== detailSeqRef.current) return;
        requestedTraceKeyRef.current = activeTraceIdRef.current;
        pushApiError(err, '加载抓包明细失败');
      } finally {
        if (seq === detailSeqRef.current) {
          setLoadingTraceDetail(false);
        }
      }
    },
    [initExpandedForTrace, pushApiError],
  );

  const loadLlmStats = useCallback(async (hours: 24 | 168) => {
    const seq = ++statsSeqRef.current;
    setLoadingStats(true);
    setStatsError(null);
    if (statsLoadedHoursRef.current !== hours) {
      setLlmStats(null);
      setStatsLoadedHours(null);
    }
    try {
      const res = await api.getLlmStats(hours);
      if (seq !== statsSeqRef.current) return;
      statsLoadedHoursRef.current = hours;
      setStatsLoadedHours(hours);
      setLlmStats(res);
      setStatsError(null);
    } catch (err) {
      if (seq !== statsSeqRef.current) return;
      statsLoadedHoursRef.current = null;
      setStatsLoadedHours(null);
      setLlmStats(null);
      const msg =
        err instanceof Error && err.message.trim()
          ? err.message.trim()
          : '读取调用统计失败，请稍后重试';
      setStatsError(msg);
    } finally {
      if (seq === statsSeqRef.current) {
        setLoadingStats(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadLlmStats(statsHours);
  }, [statsHours, loadLlmStats]);

  const loadSlotsData = useCallback(async () => {
    setLoadingSlots(true);
    try {
      const list = await api.getPromptSlots();
      setSlots(list);
      setSlotsDirty(false);
    } catch (err) {
      pushApiError(err, '加载提示词槽位配置失败');
    } finally {
      setLoadingSlots(false);
    }
  }, [pushApiError]);

  useEffect(() => {
    const targetKey = urlTraceId || '__LATEST__';
    if (!hasLoadedListRef.current) {
      void loadInspectData(urlTraceId);
      return;
    }
    if (requestedTraceKeyRef.current === targetKey) {
      return;
    }
    void loadSingleTrace(urlTraceId);
  }, [urlTraceId, loadInspectData, loadSingleTrace]);

  useEffect(() => {
    if (activeTab === 'slots' && slots.length === 0 && !loadingSlots) {
      void loadSlotsData();
    }
  }, [activeTab, slots.length, loadingSlots, loadSlotsData]);

  const handleChangePurposeFilter = useCallback(
    async (nextFilter: TracePurposeFilter) => {
      if (nextFilter === purposeFilterRef.current && hasLoadedListRef.current) return;
      setPurposeFilter(nextFilter);
      purposeFilterRef.current = nextFilter;

      // Supersede any in-flight initial load or single-trace detail fetch
      inspectSeqRef.current += 1;
      detailSeqRef.current += 1;
      const seq = ++listSeqRef.current;
      setLoadingInspect(false);
      setLoadingTraceDetail(false);
      setLoadingTraceList(true);

      try {
        const traceList = await api.getTraces(buildTraceFilterQuery(nextFilter, 80));
        if (seq !== listSeqRef.current) return;
        setTraces(traceList);

        if (traceList.length === 0) {
          requestedTraceKeyRef.current = '__LATEST__';
          setActiveTrace(null);
          initExpandedForTrace(null);
          if (activeTabRef.current === 'inspect' && urlTraceIdRef.current !== null) {
            setSearchParams(
              (prev) => {
                if (prev.get('tab') === 'slots' || !prev.has('traceId')) return prev;
                const nextParams = new URLSearchParams(prev);
                nextParams.delete('traceId');
                return nextParams;
              },
              { replace: true },
            );
          }
          return;
        }

        const currentId = activeTraceIdRef.current;
        const stillMatches = currentId ? traceList.some((t) => t.id === currentId) : false;
        if (!stillMatches) {
          const nextTrace = traceList[0];
          requestedTraceKeyRef.current = nextTrace.id;
          setActiveTrace(nextTrace);
          initExpandedForTrace(nextTrace);
          if (activeTabRef.current === 'inspect' && urlTraceIdRef.current !== nextTrace.id) {
            setSearchParams(
              (prev) => {
                if (prev.get('tab') === 'slots' || prev.get('traceId') === nextTrace.id) return prev;
                const nextParams = new URLSearchParams(prev);
                nextParams.set('traceId', nextTrace.id);
                return nextParams;
              },
              { replace: true },
            );
          }
        }
      } catch (err) {
        if (seq !== listSeqRef.current) return;
        pushApiError(err, '按分类筛选抓包记录失败');
      } finally {
        if (seq === listSeqRef.current) {
          setLoadingTraceList(false);
        }
      }
    },
    [initExpandedForTrace, pushApiError, setSearchParams],
  );

  const handleSelectTrace = (traceId: string) => {
    if (!traceId || traceId === activeTrace?.id) return;
    if (urlTraceId === traceId) {
      void loadSingleTrace(traceId);
      return;
    }
    activeTabRef.current = 'inspect';
    setSearchParams(
      (prev) => {
        const nextParams = new URLSearchParams(prev);
        nextParams.set('traceId', traceId);
        nextParams.delete('tab');
        return nextParams;
      },
      { replace: true },
    );
  };

  const handleRefreshLatest = () => {
    requestedTraceKeyRef.current = '__LATEST__';
    if (urlTraceIdRef.current !== null) {
      setSearchParams(
        (prev) => {
          if (!prev.has('traceId')) return prev;
          const nextParams = new URLSearchParams(prev);
          nextParams.delete('traceId');
          return nextParams;
        },
        { replace: true },
      );
    }
    void loadInspectData(null, purposeFilterRef.current);
    void loadLlmStats(statsHours);
  };

  const handleSwitchTab = (tab: ActiveTab) => {
    activeTabRef.current = tab;
    setActiveTab(tab);
    setSearchParams(
      (prev) => {
        const nextParams = new URLSearchParams(prev);
        if (tab === 'slots') {
          nextParams.set('tab', 'slots');
        } else {
          nextParams.delete('tab');
        }
        return nextParams;
      },
      { replace: true },
    );
  };

  const handleCopyJson = async (target: 'wire' | 'meta', payload: unknown) => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(payload ?? {}, null, 2));
      setCopiedTarget(target);
      window.setTimeout(() => setCopiedTarget(null), 1800);
    } catch {
      pushToast({ type: 'error', code: 'CLIPBOARD_ERROR', message: '无法写入剪贴板，请手动复制' });
    }
  };

  const activeDecisionVm = useMemo(
    () => (activeTrace && isDecisionTrace(activeTrace) ? extractDecisionViewModel(activeTrace) : null),
    [activeTrace],
  );

  const statsOverview = useMemo(
    () => (llmStats ? resolveLlmStatsOverview(llmStats) : null),
    [llmStats],
  );

  const handleCopyDecisionState = async () => {
    const text = activeDecisionVm?.stateText;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedDecisionState(true);
      window.setTimeout(() => setCopiedDecisionState(false), 1800);
    } catch {
      pushToast({ type: 'error', code: 'CLIPBOARD_ERROR', message: '无法写入剪贴板，请手动复制' });
    }
  };

  // Grouping manifest slots by section in true assembly order
  const groupedSlots = useMemo(() => {
    const manifestSlots = activeTrace?.manifest?.slots ?? [];
    const groups: Array<{
      section: PromptSection;
      items: Array<{ slot: PromptManifestSlot; uid: string }>;
    }> = [
      { section: 'static_prefix', items: [] },
      { section: 'history', items: [] },
      { section: 'dynamic_tail', items: [] },
    ];
    const map = new Map(groups.map((g) => [g.section, g]));
    manifestSlots.forEach((slot, idx) => {
      const sec = inferSection(slot);
      map.get(sec)?.items.push({ slot, uid: `${slot.slot_key}-${idx}` });
    });
    return groups.filter((g) => g.items.length > 0);
  }, [activeTrace]);

  const totalChars = useMemo(() => {
    if (!activeTrace?.manifest) return 0;
    if (typeof activeTrace.manifest.total_chars === 'number' && activeTrace.manifest.total_chars > 0) {
      return activeTrace.manifest.total_chars;
    }
    return (activeTrace.manifest.slots ?? []).reduce((sum, s) => sum + (s.chars ?? 0), 0);
  }, [activeTrace]);

  const setAllExpanded = (open: boolean) => {
    const manifestSlots = activeTrace?.manifest?.slots ?? [];
    const next: Record<string, boolean> = {};
    manifestSlots.forEach((slot, idx) => {
      next[`${slot.slot_key}-${idx}`] = open;
    });
    setExpandedSlots(next);
  };

  // Slot ordering & editing handlers
  const handleMoveSlot = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= slots.length) return;
    setSlots((prev) => {
      const copy = prev.slice();
      const [moved] = copy.splice(index, 1);
      copy.splice(target, 0, moved);
      return copy.map((item, i) => ({ ...item, sort_order: (i + 1) * 10 }));
    });
    setSlotsDirty(true);
  };

  const handleSlotFieldChange = <K extends keyof PromptSlot>(
    id: string,
    field: K,
    value: PromptSlot[K],
  ) => {
    setSlots((prev) =>
      prev.map((slot) => (slot.id === id ? { ...slot, [field]: value } : slot)),
    );
    setSlotsDirty(true);
  };

  const handleSaveSlots = async () => {
    setSavingSlots(true);
    try {
      const payload = slots.map((s, idx) => ({
        id: s.id,
        slot_key: s.slot_key,
        sort_order: (idx + 1) * 10,
        enabled: s.enabled,
        template_text: s.template_text ?? null,
        max_chars:
          typeof s.max_chars === 'number' && Number.isFinite(s.max_chars) && s.max_chars > 0
            ? Math.floor(s.max_chars)
            : null,
      }));
      const updated = await api.updatePromptSlots(payload);
      setSlots(updated.toSorted((a, b) => a.sort_order - b.sort_order));
      setSlotsDirty(false);
      pushToast({ type: 'success', message: '提示词槽位编排已保存并立即生效' });
    } catch (err) {
      pushApiError(err, '保存槽位编排失败');
    } finally {
      setSavingSlots(false);
    }
  };

  const handleSaveTownWorld = async () => {
    setSavingWorld(true);
    try {
      await api.updateSystemConfig({ town_world_prompt: townWorldDraft });
      await loadBootstrap(true);
      pushToast({ type: 'success', message: '小镇全局场景提示词已保存' });
    } catch (err) {
      pushApiError(err, '保存小镇全局场景失败');
    } finally {
      setSavingWorld(false);
    }
  };

  const droppedItems = activeTrace?.manifest?.dropped_items ?? [];

  return (
    <div className="max-w-5xl mx-auto w-full px-4 sm:px-6 py-5 sm:py-7 space-y-5">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2">
            <Eye className="w-5 h-5 text-[#C86D4E] shrink-0" />
            <span>提示词透视与槽位编排</span>
          </h1>
          <p className="text-xs sm:text-sm text-[#6E6259] mt-1">
            真实查看每一次发给模型的积木块拼接与脱敏出站抓包，按需调整槽位顺序与字数预算
          </p>
        </div>

        {/* Header Actions: Live Preview + Two Top Tabs */}
        <div className="flex flex-wrap items-center gap-2.5 self-start sm:self-auto max-w-full">
          <button
            type="button"
            data-testid="prompt-live-preview-btn"
            onClick={() => setPreviewOpen(true)}
            className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs transition-colors whitespace-nowrap cursor-pointer ${FOCUS_RING_CLS}`}
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>实时预演</span>
          </button>

          <div
            ref={topTabListRef}
            role="tablist"
            aria-label="提示词透视模式"
            onKeyDown={handleTabListKeyDown}
            {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
            className="inline-flex flex-nowrap max-w-full overflow-x-auto no-scrollbar tide-tab-scroll p-1 rounded-2xl bg-[#EFE9DF] border border-[#E4DACB] gap-1"
          >
            {(
              [
                ['inspect', 'prompt-tab-inspect', '上一条拼接透视', Eye, 'text-[#C86D4E]'],
                ['slots', 'prompt-tab-slots', '槽位编排', Layers, 'text-[#5E836D]'],
              ] as const
            ).map(([key, testId, label, Icon, iconCls]) => {
              const active = activeTab === key;
              return (
                <button
                  key={key}
                  id={`${topTabIdPrefix}-${key}`}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : active ? 0 : -1}
                  data-testid={testId}
                  onClick={() => handleSwitchTab(key)}
                  onFocus={(e) => scrollTabIntoView(e.currentTarget)}
                  {...(active ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
                  className={`tide-tab shrink-0 inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${TAB_FOCUS_RING_CLS} ${
                    active
                      ? 'bg-white text-[#2C2520] shadow-xs'
                      : 'text-[#6E6259] hover:text-[#2C2520]'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 shrink-0 ${iconCls}`} aria-hidden="true" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      <div role="tabpanel" aria-labelledby={`${topTabIdPrefix}-${activeTab}`}>

      {/* TAB 1: INSPECTOR */}
      {activeTab === 'inspect' && (
        <div className="space-y-4">
          {/* C3 LLM Routing & KV-Cache Aggregate Stats Bar */}
          <section
            data-testid="prompt-llm-stats-bar"
            aria-label="LLM 路由调用聚合统计"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <BarChart3 className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <h2 className="text-xs sm:text-sm font-semibold text-[#2C2520] truncate">
                  LLM 路由调用与前缀缓存统计
                </h2>
                {loadingStats && (
                  <Loader2
                    className="w-3.5 h-3.5 text-[#C86D4E] motion-safe:animate-spin shrink-0"
                    aria-hidden="true"
                  />
                )}
              </div>

              <div
                role="group"
                aria-label="统计时间窗口"
                className="inline-flex items-center rounded-full border border-[#E4DACB] bg-[#FAF7F2] p-0.5 text-[11px] shrink-0"
              >
                <button
                  type="button"
                  data-testid="prompt-llm-stats-24h"
                  aria-pressed={statsHours === 24}
                  onClick={() => setStatsHours(24)}
                  className={`px-2.5 py-1 rounded-full font-medium cursor-pointer transition-colors ${FOCUS_RING_CLS} ${
                    statsHours === 24
                      ? 'bg-white text-[#B35B3D] shadow-2xs'
                      : 'text-[#6E6259] hover:text-[#2C2520]'
                  }`}
                >
                  近 24 小时
                </button>
                <button
                  type="button"
                  data-testid="prompt-llm-stats-7d"
                  aria-pressed={statsHours === 168}
                  onClick={() => setStatsHours(168)}
                  className={`px-2.5 py-1 rounded-full font-medium cursor-pointer transition-colors ${FOCUS_RING_CLS} ${
                    statsHours === 168
                      ? 'bg-white text-[#B35B3D] shadow-2xs'
                      : 'text-[#6E6259] hover:text-[#2C2520]'
                  }`}
                >
                  近 7 天
                </button>
              </div>
            </div>

            {statsError ? (
              <div
                role="alert"
                data-testid="prompt-llm-stats-error"
                className="rounded-2xl border border-[#F0C8C5] bg-[#FDF0EF] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#9E342F]"
              >
                <span className="min-w-0 break-words">
                  加载{statsHours === 168 ? '近 7 天' : '近 24 小时'}调用统计失败：{statsError}
                </span>
                <button
                  type="button"
                  data-testid="prompt-llm-stats-retry"
                  disabled={loadingStats}
                  onClick={() => void loadLlmStats(statsHours)}
                  className={`inline-flex items-center gap-1 rounded-xl border border-[#E5B8B5] bg-white hover:bg-[#FAF0EF] disabled:opacity-50 px-3 py-1 text-xs font-semibold text-[#9E342F] shrink-0 cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <RefreshCw
                    className={`w-3 h-3 ${loadingStats ? 'motion-safe:animate-spin' : ''}`}
                    aria-hidden="true"
                  />
                  <span>重试</span>
                </button>
              </div>
            ) : llmStats && statsLoadedHours === statsHours && statsOverview ? (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                  {/* Card 1: Total Calls / Errors / Aborted */}
                  <div
                    data-testid="prompt-stats-total"
                    className="rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] px-3 py-2.5 min-w-0"
                  >
                    <div className="text-[11px] text-[#7D7066]">总调用 / 异常 / 取消</div>
                    <div className="mt-0.5 flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5 tabular-nums">
                      <span className="text-base font-bold text-[#2C2520]">
                        {statsOverview.total.callCount}
                      </span>
                      <span className="text-[11px] text-[#7D7066]">次</span>
                      {statsOverview.total.errorCount > 0 && (
                        <span className="text-[11px] font-semibold text-[#A63530]">
                          · 异常 {statsOverview.total.errorCount}
                        </span>
                      )}
                      {statsOverview.total.abortedCount > 0 && (
                        <span
                          data-testid="prompt-stats-aborted"
                          className="text-[11px] font-medium text-[#9A5517]"
                        >
                          · 取消 {statsOverview.total.abortedCount}
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-[#8C7F74] tabular-nums truncate">
                      {statsOverview.retrieval.callCount > 0
                        ? `检索 ${statsOverview.retrieval.callCount} 次 · 均耗 ${
                            statsOverview.retrieval.avgLatencyMs !== null
                              ? `${Math.round(statsOverview.retrieval.avgLatencyMs)} ms`
                              : '—'
                          }`
                        : llmStats.may_be_truncated
                          ? `已达留存上限 (${llmStats.retained_trace_count ?? 0}/${llmStats.trace_max_rows ?? 0})`
                          : '取消请求不计入平均耗时'}
                    </div>
                  </div>

                  {/* Card 2: Chat Avg Latency & KV-Cache Hit Ratio (isolated from decision calls) */}
                  <div
                    data-testid="prompt-stats-chat"
                    className="rounded-2xl bg-[#EEF5F0] border border-[#CFE3D6] px-3 py-2.5 min-w-0"
                  >
                    <div className="text-[11px] text-[#3B6952] flex items-center gap-1">
                      <Activity className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span className="truncate">对话均耗 &amp; KV-Cache</span>
                    </div>
                    <div
                      title={`对话分桶已命中缓存 ${statsOverview.chat.cachedTokens.toLocaleString()} tokens`}
                      className="mt-0.5 flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5 tabular-nums"
                    >
                      <span className="text-base font-bold text-[#2C2520]">
                        {statsOverview.chat.avgLatencyMs !== null
                          ? `${Math.round(statsOverview.chat.avgLatencyMs).toLocaleString()} ms`
                          : '—'}
                      </span>
                      <span className="text-xs font-bold text-[#2F6A44]">
                        · KV{' '}
                        {statsOverview.chat.cacheHitRatio !== null
                          ? `${Math.round(statsOverview.chat.cacheHitRatio * 100)}%`
                          : '—'}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-[#3F6B51] tabular-nums truncate">
                      对话 {statsOverview.chat.callCount} 次
                      {statsOverview.chat.cachedTokens > 0
                        ? ` · 缓存 ${formatCompactTokens(statsOverview.chat.cachedTokens)}`
                        : statsOverview.chat.abortedCount > 0
                          ? ` · 取消 ${statsOverview.chat.abortedCount}`
                          : ''}
                    </div>
                  </div>

                  {/* Card 3: Decision Model Calls & Avg Latency */}
                  <div
                    data-testid="prompt-stats-decision"
                    className="rounded-2xl bg-[#FEF9F2] border border-[#F0DEC8] px-3 py-2.5 min-w-0"
                  >
                    <div className="text-[11px] text-[#9A5517] flex items-center gap-1">
                      <Sparkles className="w-3 h-3 shrink-0 text-[#C86D4E]" aria-hidden="true" />
                      <span className="truncate">决策调用 / 均耗</span>
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5 tabular-nums">
                      <span className="text-base font-bold text-[#2C2520]">
                        {statsOverview.decision.callCount}
                      </span>
                      <span className="text-[11px] text-[#7D7066]">次</span>
                      <span className="text-xs font-semibold text-[#9A5517]">
                        ·{' '}
                        {statsOverview.decision.avgLatencyMs !== null
                          ? `${Math.round(statsOverview.decision.avgLatencyMs)} ms`
                          : '—'}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-[#8C6944] tabular-nums truncate">
                      {statsOverview.decision.errorCount > 0 ||
                      statsOverview.decision.abortedCount > 0 ? (
                        <>
                          {statsOverview.decision.errorCount > 0
                            ? `异常 ${statsOverview.decision.errorCount}`
                            : ''}
                          {statsOverview.decision.errorCount > 0 &&
                          statsOverview.decision.abortedCount > 0
                            ? ' · '
                            : ''}
                          {statsOverview.decision.abortedCount > 0
                            ? `取消 ${statsOverview.decision.abortedCount}`
                            : ''}
                        </>
                      ) : statsOverview.decision.callCount > 0 ? (
                        `Token ${formatCompactTokens(statsOverview.decision.promptTokens)} / ${formatCompactTokens(statsOverview.decision.completionTokens)}`
                      ) : (
                        '暂未触发专职决策模型'
                      )}
                    </div>
                  </div>

                  {/* Card 4: Cumulative Prompt / Completion Tokens */}
                  <div
                    data-testid="prompt-stats-tokens"
                    className="rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] px-3 py-2.5 min-w-0"
                  >
                    <div className="text-[11px] text-[#7D7066]">Prompt / Completion</div>
                    <div className="mt-0.5 text-sm sm:text-base font-bold text-[#2C2520] tabular-nums truncate">
                      {formatCompactTokens(statsOverview.total.promptTokens)}
                      <span className="text-xs font-normal text-[#9C8F84] mx-1">/</span>
                      {formatCompactTokens(statsOverview.total.completionTokens)}
                    </div>
                    <div className="mt-0.5 text-[10.5px] text-[#8C7F74] tabular-nums truncate">
                      对话 {formatCompactTokens(statsOverview.chat.promptTokens)} / 决策{' '}
                      {formatCompactTokens(statsOverview.decision.promptTokens)} 输入
                    </div>
                  </div>
                </div>

                {llmStats.routes.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                    {llmStats.routes.map((r) => {
                      const pct =
                        statsOverview.total.callCount > 0
                          ? Math.round((r.call_count / statsOverview.total.callCount) * 100)
                          : 0;
                      const aborted = r.aborted_count ?? 0;
                      const isDecisionRoute =
                        r.route_name === 'decision_default' ||
                        r.route_name === 'air_judge_a' ||
                        r.route_name === 'air_judge_b';
                      const tooltipParts = [
                        r.route_name,
                        `平均 ${Math.round(r.avg_latency_ms)} ms`,
                        ...(aborted > 0 ? [`取消 ${aborted}`] : []),
                        ...(!isDecisionRoute || r.cached_tokens > 0
                          ? [`缓存命中 ${Math.round(r.cache_hit_ratio * 100)}%`]
                          : []),
                      ];
                      return (
                        <span
                          key={r.route_name}
                          data-testid={`prompt-llm-route-pill-${r.route_name}`}
                          title={tooltipParts.join(' · ')}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FAF7F2] border border-[#E8DFD2] text-[11px] text-[#5A4F47] tabular-nums"
                        >
                          <span className="font-semibold text-[#2C2520]">
                            {formatTracePurposeLabel(r.route_name)}
                          </span>
                          <span>
                            {r.call_count} 次 ({pct}%)
                          </span>
                          {r.error_count > 0 && (
                            <span className="text-[#A63530] font-semibold">
                              · 错 {r.error_count}
                            </span>
                          )}
                          {aborted > 0 && (
                            <span className="text-[#9A5517] font-medium">
                              · 取消 {aborted}
                            </span>
                          )}
                        </span>
                      );
                    })}
                  </div>
                )}
              </>
            ) : (
              <p className="text-xs text-[#7D7066]">
                {loadingStats
                  ? `正在统计${statsHours === 168 ? '近 7 天' : '近 24 小时'} LLM 路由调用数据…`
                  : '暂无近期调用统计数据。'}
              </p>
            )}
          </section>

          {/* Controls Bar: Purpose filter + Trace selector + Raw toggle */}
          <div className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3.5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
            {/* Purpose Filter Pills (server-side filtered) */}
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="调用类型筛选">
                {TRACE_PURPOSE_FILTERS.map((f) => {
                  const active = purposeFilter === f.key;
                  return (
                    <button
                      key={f.key}
                      type="button"
                      data-testid={`trace-filter-${f.key}`}
                      aria-pressed={active}
                      onClick={() => void handleChangePurposeFilter(f.key)}
                      className={`px-3 py-1.5 rounded-xl text-xs font-medium transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                        active
                          ? 'bg-[#FCEEE8] text-[#B35B3D] border border-[#F3D8CC]'
                          : 'bg-[#FAF7F2] text-[#6E6259] border border-[#EFE8DC] hover:bg-[#F2ECE3]'
                      }`}
                    >
                      {f.label}
                    </button>
                  );
                })}
                {loadingTraceList && (
                  <Loader2
                    className="w-3.5 h-3.5 text-[#C86D4E] motion-safe:animate-spin ml-1 shrink-0"
                    aria-hidden="true"
                  />
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleRefreshLatest}
                  disabled={loadingInspect || loadingTraceList}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loadingInspect ? 'animate-spin' : ''}`} />
                  <span>刷新最新</span>
                </button>

                <button
                  type="button"
                  data-testid="prompt-raw-toggle"
                  onClick={() => setViewMode((m) => (m === 'blocks' ? 'raw' : 'blocks'))}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                    viewMode === 'raw'
                      ? 'bg-[#2C2520] text-[#FAF7F2] border-[#2C2520]'
                      : 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D8CC] hover:bg-[#F8E0D5]'
                  }`}
                >
                  {viewMode === 'raw' ? (
                    <>
                      <Blocks className="w-3.5 h-3.5" />
                      <span>{activeDecisionVm ? '切回决策可视化' : '切回积木块可视化'}</span>
                    </>
                  ) : (
                    <>
                      <Code2 className="w-3.5 h-3.5" />
                      <span>原始出站 JSON</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* History Selector */}
            <div className="flex flex-col sm:flex-row sm:items-center gap-2 pt-2 border-t border-[#F2ECE3]">
              <label
                htmlFor="trace-history-select"
                className="text-xs font-medium text-[#6E6259] shrink-0 inline-flex items-center gap-1.5"
              >
                <Clock className="w-3.5 h-3.5 text-[#9C8F84]" />
                <span>历史轮次 ({traces.length})：</span>
              </label>
              <select
                id="trace-history-select"
                data-testid="trace-history-select"
                value={activeTrace?.id ?? ''}
                onChange={(e) => handleSelectTrace(e.target.value)}
                disabled={traces.length === 0 || loadingTraceDetail || loadingTraceList}
                className={`flex-1 min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
              >
                {traces.length === 0 ? (
                  <option value="">当前筛选下暂无调用记录</option>
                ) : (
                  <>
                    {activeTrace && !traces.some((t) => t.id === activeTrace.id) && (
                      <option value={activeTrace.id}>
                        [当前查看] {formatTraceTime(activeTrace.created_at)} ·{' '}
                        {formatTracePurposeLabel(activeTrace.purpose)} ·{' '}
                        {activeTrace.model_id || '未知模型'}
                        {isDecisionTrace(activeTrace)
                          ? ` · ${formatDecisionDropdownPreview(activeTrace)}`
                          : ''}
                      </option>
                    )}
                    {traces.map((t) => {
                      const charLabel = t.character_id
                        ? charNameMap.get(t.character_id) || t.character_id
                        : '系统';
                      if (isDecisionTrace(t)) {
                        const preview = formatDecisionDropdownPreview(t);
                        return (
                          <option key={t.id} value={t.id}>
                            {formatTraceTime(t.created_at)} · {formatTracePurposeLabel(t.purpose)}
                            {t.character_id ? ` · ${charLabel}` : ''} · {t.model_id || '未记录模型'} ·{' '}
                            {preview} [{t.status}]
                          </option>
                        );
                      }
                      return (
                        <option key={t.id} value={t.id}>
                          {formatTraceTime(t.created_at)} · {formatTracePurposeLabel(t.purpose)} ·{' '}
                          {charLabel} · {t.model_id || '未记录模型'} [{t.status}]
                        </option>
                      );
                    })}
                  </>
                )}
              </select>
            </div>
          </div>

          {/* Content Area */}
          {loadingInspect || loadingTraceDetail ? (
            <div className="bg-white border border-[#E8E0D5] rounded-3xl p-10 flex flex-col items-center justify-center gap-3 text-[#6E6259]">
              <Loader2 className="w-6 h-6 animate-spin text-[#C86D4E]" />
              <span className="text-sm">正在读取拼接明细与原始抓包…</span>
            </div>
          ) : !activeTrace ? (
            <div
              data-testid="prompt-empty-state"
              className="bg-white border border-[#E8E0D5] rounded-3xl p-8 sm:p-10 text-center space-y-4"
            >
              <div className="w-12 h-12 rounded-2xl bg-[#FCEEE8] text-[#C86D4E] flex items-center justify-center mx-auto">
                <MessageSquare className="w-6 h-6" />
              </div>
              {purposeFilter !== 'all' ? (
                <>
                  <div className="space-y-1.5">
                    <h2 className="text-base font-semibold text-[#2C2520]">
                      当前筛选「
                      {TRACE_PURPOSE_FILTERS.find((f) => f.key === purposeFilter)?.label ??
                        purposeFilter}
                      」下暂无调用记录
                    </h2>
                    <p className="text-xs sm:text-sm text-[#6E6259] max-w-md mx-auto">
                      触发对应场景调用后这里会自动收录最近 80 条记录，也可以切回「全部」查看其他路由抓包。
                    </p>
                  </div>
                  <div className="flex flex-wrap justify-center gap-2.5 pt-1">
                    <button
                      type="button"
                      onClick={() => void handleChangePurposeFilter('all')}
                      className={`px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      查看全部记录
                    </button>
                  </div>
                </>
              ) : (
                <>
                  <div className="space-y-1.5">
                    <h2 className="text-base font-semibold text-[#2C2520]">还没有对话调用记录</h2>
                    <p className="text-xs sm:text-sm text-[#6E6259] max-w-md mx-auto">
                      去小镇房间或手机里和角色说一句话后，这里会自动呈现完整的积木块拼接透视与脱敏后的原始出站 JSON。
                    </p>
                  </div>
                  <div className="flex flex-wrap justify-center gap-2.5 pt-1">
                    <button
                      type="button"
                      onClick={() => navigate('/town')}
                      className={`px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      去小镇地图聊两句
                    </button>
                    <button
                      type="button"
                      onClick={() => handleSwitchTab('slots')}
                      className={`px-4 py-2 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      先调整槽位编排
                    </button>
                  </div>
                </>
              )}
            </div>
          ) : (
            <>
              {/* Trace Metadata Summary Bar */}
              {(() => {
                const rawMeta = activeTrace.wire_response_meta;
                const fallbackUsed = rawMeta?.fallback_used === true;
                const primaryModelId =
                  typeof rawMeta?.primary_model_id === 'string' && rawMeta.primary_model_id.trim()
                    ? rawMeta.primary_model_id.trim()
                    : typeof rawMeta?.fallback_from_model === 'string' &&
                        rawMeta.fallback_from_model.trim()
                      ? rawMeta.fallback_from_model.trim()
                      : '主模型';
                const fallbackModelId = activeTrace.model_id?.trim() || '回退模型';
                const fallbackFromTraceId =
                  typeof rawMeta?.fallback_from_trace_id === 'string' &&
                  rawMeta.fallback_from_trace_id.trim()
                    ? rawMeta.fallback_from_trace_id.trim()
                    : null;
                const primaryErrorCode =
                  typeof rawMeta?.primary_error_code === 'string' &&
                  rawMeta.primary_error_code.trim()
                    ? rawMeta.primary_error_code.trim()
                    : null;
                const fallbackTriggered = !fallbackUsed && rawMeta?.fallback_triggered === true;

                return (
                  <div
                    data-testid="trace-summary"
                    className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 shadow-[0_2px_14px_rgba(44,37,32,0.03)]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#F2ECE3]">
                      <div className="flex flex-wrap items-center gap-2 min-w-0">
                        <span className="px-2.5 py-1 rounded-lg bg-[#FCEEE8] text-[#B35B3D] text-xs font-semibold">
                          {formatTracePurposeLabel(activeTrace.purpose)}
                        </span>
                        {activeDecisionVm && (
                          <span
                            data-testid="trace-decision-protocol-badge"
                            className={`px-2 py-0.5 rounded-lg border text-[11px] font-semibold ${
                              activeDecisionVm.protocol === 'decision_gemini'
                                ? 'bg-[#EEF1F5] text-[#4C627A] border-[#D6DFEA]'
                                : 'bg-[#FEF3E6] text-[#9A5517] border-[#F3D1A7]'
                            }`}
                          >
                            {activeDecisionVm.protocolLabel}
                          </span>
                        )}
                        <span
                          className={`px-2 py-0.5 rounded-lg text-[11px] font-mono font-medium ${
                            activeTrace.status === 'ok'
                              ? 'bg-[#ECF4EE] text-[#355A44]'
                              : activeTrace.status === 'aborted'
                                ? 'bg-[#FEF3E6] text-[#9A5517]'
                                : 'bg-[#FDF0EF] text-[#9E2F2A]'
                          }`}
                        >
                          {activeTrace.status === 'aborted' ? 'aborted · 已取消' : activeTrace.status}
                        </span>
                        {fallbackTriggered && (
                          <span className="px-2 py-0.5 rounded-lg bg-[#FEF3E6] border border-[#F3D1A7] text-[#9A5517] text-[11px] font-medium">
                            主请求失败 · 已触发回退
                          </span>
                        )}
                        {activeTrace.character_id && (
                          <span className="text-xs text-[#2C2520] font-medium">
                            角色：{charNameMap.get(activeTrace.character_id) || activeTrace.character_id}
                          </span>
                        )}
                        {!activeDecisionVm && activeTrace.manifest?.channel && (
                          <span className="text-xs text-[#6E6259]">
                            通道：{activeTrace.manifest.channel === 'phone' ? '手机' : '当面'}
                          </span>
                        )}
                      </div>
                      <span className="text-[11px] text-[#9C8F84] font-mono">
                        {formatTraceTime(activeTrace.created_at)}
                      </span>
                    </div>

                    {fallbackUsed && (
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-[#FEF7EC] border border-[#F2D4A6] px-3.5 py-2.5">
                        <div className="flex flex-wrap items-center gap-2 min-w-0">
                          <span
                            data-testid="trace-fallback-badge"
                            className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-lg bg-[#FCEBD2] border border-[#EBC48A] text-[#9A5517] text-xs font-semibold break-all"
                          >
                            <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>
                              已切回退模型（{primaryModelId} → {fallbackModelId}）
                            </span>
                          </span>
                          {primaryErrorCode && (
                            <span className="text-[11px] font-mono text-[#8A5A2B] break-all">
                              主错误：{primaryErrorCode}
                            </span>
                          )}
                        </div>
                        {fallbackFromTraceId && (
                          <button
                            type="button"
                            data-testid="trace-view-primary-error"
                            onClick={() => handleSelectTrace(fallbackFromTraceId)}
                            className={`shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#FFFDF9] border border-[#E8C592] text-xs font-medium text-[#9A5517] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                          >
                            <Eye className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>查看主模型失败抓包</span>
                          </button>
                        )}
                      </div>
                    )}

                    {activeDecisionVm ? (
                      <>
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 text-xs">
                          <div
                            data-testid="decision-metric-model"
                            className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0] min-w-0"
                          >
                            <div className="text-[11px] text-[#9C8F84]">决策模型 &amp; 协议</div>
                            <div
                              title={activeTrace.model_id || undefined}
                              className="font-mono font-semibold text-[#2C2520] truncate mt-0.5"
                            >
                              {activeTrace.model_id || '—'}
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-1 text-[10.5px]">
                              <span
                                className={`px-1.5 py-0.25 rounded font-medium ${
                                  activeDecisionVm.protocol === 'decision_gemini'
                                    ? 'bg-[#EEF1F5] text-[#4C627A]'
                                    : 'bg-[#FEF3E6] text-[#9A5517]'
                                }`}
                              >
                                {activeDecisionVm.protocolShortLabel}
                              </span>
                              {activeDecisionVm.providerProtocol && (
                                <span className="text-[#8C7F74] font-mono truncate">
                                  via {activeDecisionVm.providerProtocol}
                                </span>
                              )}
                            </div>
                          </div>

                          <div
                            data-testid="decision-metric-latency"
                            className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0] min-w-0"
                          >
                            <div className="text-[11px] text-[#9C8F84]">耗时 (latency_ms)</div>
                            <div className="font-mono font-bold text-[#2C2520] mt-0.5 tabular-nums">
                              {activeDecisionVm.latencyMs !== null
                                ? `${Math.round(activeDecisionVm.latencyMs).toLocaleString()} ms`
                                : '—'}
                            </div>
                            <div className="mt-1 text-[10.5px] font-mono text-[#8C7F74] truncate">
                              {activeDecisionVm.statusCode !== null
                                ? `HTTP ${activeDecisionVm.statusCode}`
                                : activeDecisionVm.isAborted
                                  ? '请求已取消'
                                  : activeDecisionVm.isError
                                    ? activeDecisionVm.errorType || '网络/超时异常'
                                    : '—'}
                            </div>
                          </div>

                          <div
                            data-testid="decision-metric-usage"
                            className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0] min-w-0"
                          >
                            <div className="text-[11px] text-[#9C8F84]">真实 Token (in/out)</div>
                            <div className="font-mono font-semibold text-[#2C2520] mt-0.5 tabular-nums truncate">
                              {activeDecisionVm.usage.has_usage
                                ? `${activeDecisionVm.usage.input_tokens?.toLocaleString() ?? '—'} / ${activeDecisionVm.usage.output_tokens?.toLocaleString() ?? '—'}`
                                : '—'}
                            </div>
                            <div className="mt-1 text-[10.5px] text-[#6E6259] tabular-nums truncate">
                              {activeDecisionVm.usage.cached_tokens !== null &&
                              activeDecisionVm.usage.cached_tokens > 0
                                ? `缓存命中 ${formatCompactTokens(activeDecisionVm.usage.cached_tokens)}`
                                : activeDecisionVm.usage.total_tokens !== null
                                  ? `总计 ${activeDecisionVm.usage.total_tokens.toLocaleString()}`
                                  : '上游未返回 usage'}
                            </div>
                          </div>

                          <div
                            data-testid="decision-metric-task"
                            className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0] min-w-0"
                          >
                            <div className="text-[11px] text-[#9C8F84]">Trace ID &amp; 任务</div>
                            <div className="mt-0.5 flex items-center gap-1.5 min-w-0">
                              <span
                                title={activeDecisionVm.task || activeTrace.purpose}
                                className="px-1.5 py-0.25 rounded bg-[#FCEEE8] text-[#B35B3D] font-mono text-[11px] font-semibold truncate"
                              >
                                {activeDecisionVm.task || activeTrace.purpose}
                              </span>
                            </div>
                            <div
                              title={activeTrace.id}
                              className="font-mono text-[10.5px] text-[#7D7066] truncate mt-1"
                            >
                              {activeTrace.id}
                            </div>
                          </div>
                        </div>

                        {activeDecisionVm.endpointUrl && (
                          <div className="mt-2.5 px-3 py-1.5 rounded-xl bg-[#FCFBF8] border border-[#F0EAE0] flex flex-wrap items-center gap-2 text-[11px] font-mono text-[#6E6259]">
                            <span className="px-1.5 py-0.25 rounded bg-[#EFE9DF] text-[#534A43] font-semibold shrink-0">
                              {activeDecisionVm.httpMethod}
                            </span>
                            <span className="break-all min-w-0">{activeDecisionVm.endpointUrl}</span>
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 text-xs">
                        <div className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0] min-w-0">
                          <div className="text-[11px] text-[#9C8F84]">模型</div>
                          <div className="font-mono font-medium text-[#2C2520] truncate mt-0.5">
                            {activeTrace.model_id || '—'}
                          </div>
                        </div>
                        <div className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0]">
                          <div className="text-[11px] text-[#9C8F84]">总字符数</div>
                          <div className="font-mono font-semibold text-[#2C2520] mt-0.5">
                            {totalChars.toLocaleString()} chars
                          </div>
                        </div>
                        <div className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0]">
                          <div className="text-[11px] text-[#9C8F84]">估算 Token</div>
                          <div className="font-mono font-semibold text-[#2C2520] mt-0.5">
                            {activeTrace.manifest?.estimated_tokens !== undefined
                              ? `~${Number(activeTrace.manifest.estimated_tokens).toLocaleString()}`
                              : `~${Math.ceil(totalChars / 2.2).toLocaleString()}`}
                          </div>
                        </div>
                        <div className="bg-[#FAF7F2] rounded-xl px-3 py-2 border border-[#F0EAE0] min-w-0">
                          <div className="text-[11px] text-[#9C8F84]">Trace ID</div>
                          <div className="font-mono text-[11px] text-[#6E6259] truncate mt-0.5">
                            {activeTrace.id}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}

              {/* BLOCKS / DECISION VISUAL VIEW */}
              {viewMode === 'blocks' ? (
                <div data-testid="prompt-blocks-view" className="space-y-4">
                  {activeDecisionVm ? (
                    <DecisionTraceInspector
                      viewModel={activeDecisionVm}
                      stateExpanded={decisionStateExpanded}
                      onToggleStateExpanded={() => setDecisionStateExpanded((v) => !v)}
                      questionsExpanded={decisionQuestionsExpanded}
                      onToggleQuestionsExpanded={() => setDecisionQuestionsExpanded((v) => !v)}
                      copiedState={copiedDecisionState}
                      onCopyState={() => void handleCopyDecisionState()}
                    />
                  ) : (
                    <>
                      {/* Expand / Collapse all bar */}
                      <div className="flex items-center justify-between gap-2 px-1">
                        <span className="text-xs text-[#6E6259]">
                          按真实拼接顺序展示全部 {(activeTrace.manifest?.slots ?? []).length} 个积木块
                        </span>
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setAllExpanded(true)}
                            className={`text-xs text-[#C86D4E] hover:underline cursor-pointer ${FOCUS_RING_CLS}`}
                          >
                            全部展开
                          </button>
                          <span className="text-[#D8CFC3]">|</span>
                          <button
                            type="button"
                            onClick={() => setAllExpanded(false)}
                            className={`text-xs text-[#6E6259] hover:underline cursor-pointer ${FOCUS_RING_CLS}`}
                          >
                            全部折叠
                          </button>
                        </div>
                      </div>

                      {groupedSlots.length === 0 ? (
                        <div className="bg-white border border-[#E8E0D5] rounded-3xl p-6 text-center text-xs text-[#6E6259]">
                          本条记录没有槽位明细（可能是小功能辅助调用，可点击右上角「原始出站 JSON」查看实际请求体）。
                        </div>
                      ) : (
                        groupedSlots.map((group) => {
                          const meta = SECTION_META[group.section];
                          const sectionChars = group.items.reduce(
                            (acc, it) => acc + (it.slot.chars ?? 0),
                            0,
                          );
                          return (
                            <section
                              key={group.section}
                              className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3 shadow-[0_2px_12px_rgba(44,37,32,0.03)]"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#F2ECE3]">
                                <div className="min-w-0">
                                  <div className="flex items-center gap-2 flex-wrap">
                                    <span
                                      className={`px-2.5 py-0.5 rounded-lg border text-xs font-semibold ${meta.badgeClass}`}
                                    >
                                      {meta.title}
                                    </span>
                                    <span className="text-[11px] font-mono text-[#9C8F84]">
                                      {sectionChars.toLocaleString()} chars
                                    </span>
                                  </div>
                                  <p className="text-xs text-[#8C7F74] mt-1">{meta.subtitle}</p>
                                </div>
                              </div>

                              <div className="space-y-2.5">
                                {group.items.map(({ slot, uid }) => {
                                  const chars = slot.chars ?? (slot.rendered_text?.length ?? 0);
                                  const pct =
                                    totalChars > 0 ? Math.round((chars / totalChars) * 1000) / 10 : 0;
                                  const isOpen = Boolean(expandedSlots[uid]);
                                  const hasContent = Boolean(
                                    slot.rendered_text && slot.rendered_text.length > 0,
                                  );
                                  const isDisabled = slot.enabled === false;

                                  return (
                                    <div
                                      key={uid}
                                      data-testid={`prompt-slot-block-${slot.slot_key}`}
                                      className={`rounded-2xl border border-[#EAE2D7] border-l-4 ${meta.borderClass} overflow-hidden ${
                                        isDisabled ? 'bg-[#FAF7F2]/60 opacity-70' : 'bg-[#FCFBF8]'
                                      }`}
                                    >
                                      <button
                                        type="button"
                                        onClick={() =>
                                          setExpandedSlots((prev) => ({ ...prev, [uid]: !prev[uid] }))
                                        }
                                        className={`w-full px-3.5 py-3 flex items-center justify-between gap-3 text-left hover:bg-[#F7F2EA] transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                                      >
                                        <div className="flex items-center gap-2 min-w-0 flex-wrap">
                                          <span className="text-[11px] font-mono text-[#9C8F84] shrink-0">
                                            #{slot.order ?? '-'}
                                          </span>
                                          <span className="text-sm font-medium text-[#2C2520]">
                                            {slot.display_name || slot.slot_key}
                                          </span>
                                          <span className="px-2 py-0.5 rounded-md bg-[#F2ECE3] text-[#6E6259] text-[11px] font-mono">
                                            {slot.slot_key}
                                          </span>
                                          {isDisabled && (
                                            <span className="px-2 py-0.5 rounded-md bg-[#EFE9DF] text-[#9C8F84] text-[10px]">
                                              已禁用
                                            </span>
                                          )}
                                          {slot.truncated && (
                                            <span
                                              data-testid={`slot-truncated-${slot.slot_key}`}
                                              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium"
                                            >
                                              <AlertTriangle className="w-3 h-3" />
                                              已截断
                                            </span>
                                          )}
                                        </div>

                                        <div className="flex items-center gap-2.5 shrink-0">
                                          <span className="text-[11px] font-mono text-[#6E6259]">
                                            {chars.toLocaleString()} 字
                                            {totalChars > 0 ? ` (${pct}%)` : ''}
                                          </span>
                                          {isOpen ? (
                                            <ChevronUp className="w-4 h-4 text-[#9C8F84]" />
                                          ) : (
                                            <ChevronDown className="w-4 h-4 text-[#9C8F84]" />
                                          )}
                                        </div>
                                      </button>

                                      {isOpen && (
                                        <div className="px-3.5 pb-3.5 pt-1 border-t border-[#F0EAE0] space-y-2">
                                          {slot.truncate_reason && (
                                            <div className="text-[11px] text-[#A85D16] bg-[#FEF3E6] px-2.5 py-1.5 rounded-lg">
                                              截断原因：{slot.truncate_reason}
                                            </div>
                                          )}

                                          {slot.matched_entries && slot.matched_entries.length > 0 && (
                                            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                                              <span className="text-[#8C7F74]">命中词条：</span>
                                              {slot.matched_entries.map((m, i) => (
                                                <span
                                                  key={i}
                                                  className="px-2 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] font-mono"
                                                >
                                                  {m.name || m.id}
                                                  {m.hit ? ` (${m.hit})` : ''}
                                                </span>
                                              ))}
                                            </div>
                                          )}

                                          {hasContent ? (
                                            <pre className="p-3 rounded-xl bg-white border border-[#EAE2D7] text-xs leading-relaxed text-[#2C2520] whitespace-pre-wrap break-words font-mono max-h-[420px] overflow-y-auto">
                                              {slot.rendered_text}
                                            </pre>
                                          ) : (
                                            <div className="text-xs text-[#9C8F84] italic py-1">
                                              （本轮此槽位输出为空）
                                            </div>
                                          )}
                                        </div>
                                      )}
                                    </div>
                                  );
                                })}
                              </div>
                            </section>
                          );
                        })
                      )}

                      {/* Dropped Items */}
                      {droppedItems.length > 0 && (
                        <section
                          data-testid="prompt-dropped-items"
                          className="bg-[#FFF9F2] border border-[#F1DAC0] rounded-3xl p-4 sm:p-5 space-y-2.5"
                        >
                          <div className="flex items-center gap-2 text-xs font-semibold text-[#9A5517]">
                            <AlertTriangle className="w-4 h-4 shrink-0" />
                            <span>本轮裁切与丢弃记录 ({droppedItems.length})</span>
                          </div>
                          <ul className="space-y-1.5 text-xs text-[#6E4A24]">
                            {droppedItems.map((item, idx) => (
                              <li
                                key={idx}
                                className="flex flex-wrap items-center gap-2 bg-white/80 px-3 py-2 rounded-xl border border-[#F4E3CE]"
                              >
                                <span className="font-mono font-semibold text-[#9A5517]">
                                  {item.source || 'unknown'}
                                </span>
                                <span className="text-[#6E6259]">
                                  {item.reason || JSON.stringify(item)}
                                </span>
                              </li>
                            ))}
                          </ul>
                        </section>
                      )}
                    </>
                  )}
                </div>
              ) : (
                /* RAW WIRE SNAPSHOT VIEW */
                <div data-testid="prompt-raw-view" className="space-y-4">
                  <section className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3 shadow-[0_2px_12px_rgba(44,37,32,0.03)]">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold text-[#2C2520] flex items-center gap-1.5">
                          <Code2 className="w-4 h-4 text-[#C86D4E]" />
                          <span>原始出站请求（WireSnapshot · 已脱敏）</span>
                        </h2>
                        <p className="text-[11px] text-[#8C7F74] mt-0.5">
                          Authorization 等密钥头已自动替换为 [REDACTED]，图片 Base64 已压缩为占位摘要
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleCopyJson('wire', activeTrace.wire_request)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] shrink-0 cursor-pointer"
                      >
                        {copiedTarget === 'wire' ? (
                          <>
                            <Check className="w-3.5 h-3.5 text-[#5E836D]" />
                            <span>已复制</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3.5 h-3.5" />
                            <span>复制 JSON</span>
                          </>
                        )}
                      </button>
                    </div>

                    <pre
                      data-testid="prompt-wire-request-json"
                      className="p-4 rounded-2xl bg-[#241F1C] text-[#F4ECE1] text-xs leading-relaxed font-mono overflow-x-auto max-h-[560px] overflow-y-auto whitespace-pre-wrap break-all"
                    >
                      {JSON.stringify(activeTrace.wire_request ?? {}, null, 2)}
                    </pre>
                  </section>

                  <section className="bg-white border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 space-y-3 shadow-[0_2px_12px_rgba(44,37,32,0.03)]">
                    <div className="flex items-center justify-between gap-2">
                      <h2 className="text-sm font-semibold text-[#2C2520] flex items-center gap-1.5">
                        <Sparkles className="w-4 h-4 text-[#5E836D]" />
                        <span>出站响应元信息 (wire_response_meta)</span>
                      </h2>
                      <button
                        type="button"
                        onClick={() => void handleCopyJson('meta', activeTrace.wire_response_meta)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] shrink-0 cursor-pointer"
                      >
                        {copiedTarget === 'meta' ? (
                          <>
                            <Check className="w-3.5 h-3.5 text-[#5E836D]" />
                            <span>已复制</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3.5 h-3.5" />
                            <span>复制</span>
                          </>
                        )}
                      </button>
                    </div>

                    <pre
                      data-testid="prompt-wire-meta-json"
                      className="p-4 rounded-2xl bg-[#FAF7F2] border border-[#EAE2D7] text-[#2C2520] text-xs leading-relaxed font-mono overflow-x-auto max-h-[320px] overflow-y-auto whitespace-pre-wrap break-all"
                    >
                      {JSON.stringify(activeTrace.wire_response_meta ?? {}, null, 2)}
                    </pre>
                  </section>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 2: SLOT ORCHESTRATION */}
      {activeTab === 'slots' && (
        <div data-testid="prompt-slots-editor" className="space-y-5">
          {/* Quick Edit: Town World Prompt */}
          <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 space-y-3 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[#2C2520] flex items-center gap-2">
                  <Globe2 className="w-4 h-4 text-[#5E836D]" />
                  <span>小镇全局场景（town_world_prompt）</span>
                </h2>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  作为三层场景的最底层，会被自动注入到每位角色的静态前缀中
                </p>
              </div>
              <button
                type="button"
                data-testid="save-town-world-quick"
                disabled={savingWorld}
                onClick={() => void handleSaveTownWorld()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-50 text-white text-xs font-medium cursor-pointer"
              >
                {savingWorld ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Save className="w-3.5 h-3.5" />
                )}
                <span>保存全局场景</span>
              </button>
            </div>
            <textarea
              data-testid="town-world-prompt-quick-input"
              rows={3}
              value={townWorldDraft}
              onChange={(e) => setTownWorldDraft(e.target.value)}
              placeholder="描述小镇的整体氛围、季节、建筑风貌与生活节奏…"
              aria-label="小镇全局场景提示词"
              className={`w-full px-3.5 py-2.5 rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] leading-relaxed focus:bg-white transition-colors ${INPUT_FOCUS_SAGE}`}
            />
          </section>

          {/* Prompt Slots Ordering & Editing */}
          <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
            <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
              <div>
                <h2 className="text-sm font-semibold text-[#2C2520] flex items-center gap-2">
                  <Sliders className="w-4 h-4 text-[#C86D4E]" />
                  <span>拼接槽位编排 ({slots.length})</span>
                </h2>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  调整开关、先后顺序、单槽字数上限与自定义附言（custom_text），保存后下一次对话立即生效
                </p>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => void loadSlotsData()}
                  disabled={loadingSlots}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] cursor-pointer"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loadingSlots ? 'animate-spin' : ''}`} />
                  <span>重置</span>
                </button>
                <button
                  type="button"
                  data-testid="save-prompt-slots"
                  disabled={savingSlots || loadingSlots}
                  onClick={() => void handleSaveSlots()}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer"
                >
                  {savingSlots ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Save className="w-3.5 h-3.5" />
                  )}
                  <span>{slotsDirty ? '保存槽位编排 *' : '保存槽位编排'}</span>
                </button>
              </div>
            </div>

            {loadingSlots ? (
              <div className="py-10 flex items-center justify-center gap-2 text-sm text-[#6E6259]">
                <Loader2 className="w-5 h-5 animate-spin text-[#C86D4E]" />
                <span>正在加载槽位清单…</span>
              </div>
            ) : (
              <div className="space-y-3">
                {slots.map((slot, index) => {
                  const sec = inferSection(slot);
                  const meta = SECTION_META[sec];
                  const showTemplate =
                    slot.slot_key === 'custom_text' ||
                    (slot.template_text !== null && slot.template_text !== undefined);

                  return (
                    <div
                      key={slot.id}
                      data-testid={`slot-row-${slot.slot_key}`}
                      className={`rounded-2xl border border-[#EAE2D7] border-l-4 ${meta.borderClass} p-3.5 sm:p-4 space-y-3 transition-colors ${
                        slot.enabled ? 'bg-[#FCFBF8]' : 'bg-[#FAF7F2]/60 opacity-75'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex items-center gap-2.5 min-w-0 flex-wrap">
                          <span className="w-6 h-6 rounded-lg bg-[#F2ECE3] text-[#6E6259] text-[11px] font-mono font-semibold inline-flex items-center justify-center shrink-0">
                            {index + 1}
                          </span>
                          <div className="min-w-0">
                            <div className="flex items-center gap-2 flex-wrap">
                              <span className="text-sm font-medium text-[#2C2520]">
                                {slot.display_name || slot.slot_key}
                              </span>
                              <span className="px-2 py-0.5 rounded-md bg-[#F2ECE3] text-[#6E6259] text-[11px] font-mono">
                                {slot.slot_key}
                              </span>
                              <span
                                className={`px-2 py-0.5 rounded-md border text-[10px] font-medium ${meta.badgeClass}`}
                              >
                                {meta.title}
                              </span>
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center gap-2 shrink-0 flex-wrap">
                          {/* max_chars */}
                          <label className="inline-flex items-center gap-1.5 text-xs text-[#6E6259]">
                            <span>字数上限</span>
                            <input
                              type="number"
                              min={1}
                              step={100}
                              data-testid={`slot-maxchars-${slot.slot_key}`}
                              value={slot.max_chars ?? ''}
                              placeholder="不限"
                              onChange={(e) => {
                                const raw = e.target.value;
                                handleSlotFieldChange(
                                  slot.id,
                                  'max_chars',
                                  raw === '' ? null : Math.max(1, parseInt(raw, 10) || 1),
                                );
                              }}
                              className={`w-24 px-2.5 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] ${INPUT_FOCUS_WARM}`}
                            />
                          </label>
                          {inferSection(slot) === 'history' && (
                            <span className="basis-full text-[10px] leading-relaxed text-[#8C7F74]">设置正数时优先于系统设置中的全局历史字数上限；清空留空则回落使用全局设置</span>
                          )}

                          {/* Up / Down reorder */}
                          <div className="inline-flex items-center rounded-xl border border-[#E8E0D5] bg-white overflow-hidden">
                            <button
                              type="button"
                              aria-label="上移槽位"
                              data-testid={`slot-up-${slot.slot_key}`}
                              disabled={index === 0}
                              onClick={() => handleMoveSlot(index, -1)}
                              className="p-1.5 text-[#6E6259] hover:bg-[#FAF7F2] disabled:opacity-30 cursor-pointer"
                            >
                              <ArrowUp className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label="下移槽位"
                              data-testid={`slot-down-${slot.slot_key}`}
                              disabled={index === slots.length - 1}
                              onClick={() => handleMoveSlot(index, 1)}
                              className="p-1.5 text-[#6E6259] hover:bg-[#FAF7F2] border-l border-[#E8E0D5] disabled:opacity-30 cursor-pointer"
                            >
                              <ArrowDown className="w-3.5 h-3.5" />
                            </button>
                          </div>

                          {/* Enabled toggle */}
                          <label className="inline-flex items-center gap-1.5 text-xs font-medium text-[#2C2520] cursor-pointer select-none pl-1">
                            <input
                              type="checkbox"
                              data-testid={`slot-toggle-${slot.slot_key}`}
                              checked={slot.enabled}
                              onChange={(e) =>
                                handleSlotFieldChange(slot.id, 'enabled', e.target.checked)
                              }
                              className="w-4 h-4 accent-[#C86D4E] rounded cursor-pointer"
                            />
                            <span>{slot.enabled ? '启用' : '禁用'}</span>
                          </label>
                        </div>
                      </div>

                      {showTemplate && (
                        <div className="space-y-1">
                          <label className="block text-[11px] font-medium text-[#6E6259]">
                            {slot.slot_key === 'custom_text'
                              ? '自定义提示词模板（支持 {{char_name}}、{{user_name}} 等变量）'
                              : '槽位自定义模板文本'}
                          </label>
                          <textarea
                            rows={slot.slot_key === 'custom_text' ? 4 : 2}
                            data-testid={`slot-template-${slot.slot_key}`}
                            value={slot.template_text ?? ''}
                            onChange={(e) =>
                              handleSlotFieldChange(slot.id, 'template_text', e.target.value)
                            }
                            placeholder="留空则不额外追加内容…"
                            className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] leading-relaxed ${INPUT_FOCUS_WARM}`}
                          />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      )}
      </div>

      {/* Live Prompt Dry-Run Preview Native Dialog */}
      <PromptLivePreviewDialog
        open={previewOpen}
        onClose={() => setPreviewOpen(false)}
        characters={characters}
        places={places}
        defaultCharacterId={activeTrace?.character_id}
      />
    </div>
  );
}
