"""Read-only fail-closed PersonaJudge and unverified self-claim guard for proactive messages."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

from app.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_PERSONA_JUDGE_MIN_SCORE = 70
DEFAULT_PERSONA_JUDGE_MAX_TOKENS: int | None = None
DEFAULT_PERSONA_JUDGE_TIMEOUT_SECONDS = 25.0
MIN_PERSONA_JUDGE_TIMEOUT_SECONDS = 0.05
MAX_PERSONA_JUDGE_TIMEOUT_SECONDS = 120.0
CONSECUTIVE_FAILURE_ALERT_THRESHOLD = 3
DEFAULT_PERSONA_EXCERPT_MAX_CHARS = 900


def _clamp_timeout_seconds(value: Any, fallback: float) -> float:
    if value is None or isinstance(value, bool):
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if parsed <= 0:
        return fallback
    return max(MIN_PERSONA_JUDGE_TIMEOUT_SECONDS, min(MAX_PERSONA_JUDGE_TIMEOUT_SECONDS, parsed))


def _resolve_default_timeout_seconds(settings: Settings | None) -> float:
    cfg_val = getattr(settings, "persona_judge_timeout_seconds", None) if settings is not None else None
    if cfg_val is not None:
        return _clamp_timeout_seconds(cfg_val, DEFAULT_PERSONA_JUDGE_TIMEOUT_SECONDS)
    env_val = os.environ.get("RP_TOWN_PERSONA_JUDGE_TIMEOUT_S")
    if env_val is not None and env_val.strip():
        return _clamp_timeout_seconds(env_val.strip(), DEFAULT_PERSONA_JUDGE_TIMEOUT_SECONDS)
    return DEFAULT_PERSONA_JUDGE_TIMEOUT_SECONDS

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# Concrete physical/real-world completed-action phrases that require an execution receipt.
_COMPLETED_ACTION_CORE = (
    r"(?:"
    r"买了|买好了|买到了|买回来了|买完了|下单了|点好了|"
    r"点了(?:一杯|杯|份|一份|个|外卖)|叫了外卖|"
    r"拍了照|拍了张|拍了几张|拍好照|拍完照|自拍了|录了视频|"
    r"吃完了|吃完饭了|吃饱了|吃过了|喝完了|喝了(?:一杯|杯)|"
    r"煮好了|煮了|做好了饭|做完饭了|泡好了|泡了(?:一杯|杯)|冲了(?:一杯|杯)|烤好了|切好水果|"
    r"去了趟|去了一趟|逛完了|跑完步了?|散完步了?|游完泳了?|洗完澡了?|吹完头了?|"
    r"取了快递|拿了快递|"
    r"到家了|回到家了|下楼了|出门了|刚从.{1,12}回来"
    r")"
)

# Pattern 1: Explicit first-person ("我"/"自己") claiming a recent/completed physical action.
# Excludes negated/planned forms like "我还没吃完", "我想去买", "我打算买".
_FIRST_PERSON_SELF_CLAIM_RE = re.compile(
    r"(?P<claim>"
    r"(?:我|自己)"
    r"(?:刚才|刚刚|刚|方才|已经|顺手|顺路|特意)"
    r"(?:在[\u4e00-\u9fffA-Za-z0-9]{1,10})?"
    r"(?:去|跑去|出去|出门去|出门|顺路去|下来|下楼)?"
    + _COMPLETED_ACTION_CORE
    + r")"
)

# Pattern 2: Implicit-subject recent completed-action self-claim starting with "刚/刚才/刚刚"
# (e.g. "刚买了奶茶", "刚拍了照", "刚吃完", "刚才去买了咖啡").
# Explicitly excludes non-self subjects (你/他/她/朋友/...) and negation/intention prefixes.
_IMPLICIT_RECENT_SELF_CLAIM_RE = re.compile(
    r"(?P<claim>"
    r"(?:刚才|刚刚|刚)"
    r"(?:在[\u4e00-\u9fffA-Za-z0-9]{1,10})?"
    r"(?:去|跑去|出去|出门去|出门|顺路去|下来|下楼)?"
    + _COMPLETED_ACTION_CORE
    + r")"
)

# Simpler completed forms like "刚吃完" / "我刚吃完" / "刚到家" / "我刚拍了照" without trailing 了
_SHORT_RECENT_ACTION_CORE = (
    r"(?:"
    r"吃完|吃饱|喝完|煮好|泡好|烤好|买好|买完|逛完|跑完步|散完步|洗完澡|"
    r"到家|回到家|回来|出门|下楼"
    r")"
)
_SHORT_RECENT_SELF_CLAIM_RE = re.compile(
    r"(?P<claim>"
    r"(?:(?:我|自己))?"
    r"(?:刚才|刚刚|刚)"
    r"(?:去|跑去|出去|出门去|出门|顺路去)?"
    + _SHORT_RECENT_ACTION_CORE
    + r")"
)

_NON_SELF_OR_NEGATION_PREFIX_RE = re.compile(
    r"(?:你|你们|他|她|它|他们|她们|大家|朋友|同事|同学|室友|老板|别人|妈妈|爸爸|"
    r"没|还没|没有|别|不要|想|打算|准备|计划|快要|如果|要是|假如|听说|好像)\s*$"
)

# Unambiguous long-distance weather / timezone phrasing treating a co-resident as remote.
# Deliberately narrow so normal local spatial expressions ("你那边忙完没", "我待会儿去你那边",
# "往你那边蹭了蹭", "你那边几点方便/下班") are never falsely intercepted.
_REMOTE_LOCATION_WEATHER_TIME_RE = re.compile(
    r"(?P<phrase>"
    r"(?:(?:你那边|你那儿|你那里)"
    r"(?:现在|此刻|今天|最近|这会儿|外头|外面)?"
    r"(?:也|还|是不是|会不会|是什么|很|挺|太|有点)?"
    r"(?:"
    r"冷不冷|热不热|冷[吗嘛么]|热[吗嘛么]|"
    r"下没下雪|下没下雨|"
    r"(?:在|有没有|有没|没)?(?:下雪|下雨|下大雪|下小雪|下大雨|下小雨|飘雪|刮风|刮大风|起风|打雷|出太阳|放晴)|"
    r"(?:是)?(?:晴天|阴天|雨天|雪天)|"
    r"天气|气温|温度|降温|回暖|"
    r"天黑了|天亮了|"
    r"几点(?:钟)?(?:了|啦|呀|啊|呢){0,2}(?=$|[？?！!。，,\s])"
    r"))"
    r"|"
    r"(?:你(?:那(?:个|座)?|所在的?)(?:城市|地方)"
    r".{0,6}"
    r"(?:冷不冷|热不热|冷[吗嘛么]|热[吗嘛么]|下雪|下雨|刮风|天气|气温|温度|降温|几点(?:钟)?(?:了|啦|呀|啊|呢){0,2}(?=$|[？?！!。，,\s])))"
    r")"
)

_PERSONA_JUDGE_SYSTEM_PROMPT = (
    "你是一位严格、客观、只读的二次元角色主动消息质检裁判。\n"
    "你的唯一职责是判断候选主动消息草稿是否应该发给用户，严禁改写草稿正文。\n"
    "请严格按以下标准打分（0~100）并决策：\n"
    "1. 高度契合角色人设与口吻，自然不尴尬、不 OOC；\n"
    "2. 语境合乎当前本地时间与当前日程活动、不机械播报系统状态/生理数值、不突兀打扰；\n"
    "3. 【睡眠硬规则】若角色作息状态（sleep_state）为 asleep 或 drowsy，"
    "或当前日程活动明确处于睡觉、深度睡眠、熟睡、补眠、补觉、午睡、小憩、犯困或准备入睡中，"
    '无论草稿写得多温柔都必须直接判低分（<=25）并输出 decision="drop"；\n'
    "4. 【反复读硬规则】若「最近已发主动消息摘要」中存在对方尚未回复的主动消息，"
    "且本次草稿与近期未回复主动消息高度重复、复读同一物品/话题/梗（例如连续围绕同一杯饮品、同一件事或反复催回复），"
    '必须直接判低分（<=30）并输出 decision="drop"；\n'
    "5. 【同镇空间一致硬规则】角色与用户同住一个小镇（甚至此刻就在同一栋屋檐下或同一地点），共享同一片天气与本地时间；"
    "若草稿把用户当成异地网友问「你那边冷不冷」「你那边下雨/下雪了吗」「你那边天气怎么样」「你那边几点了」等异地天气或时差套话，"
    '必须判低分（<=35）并输出 decision="drop"；'
    "同时注意：正常的本地空间日常口语（如「你那边忙完没」「我待会儿去你那边」「往你那边蹭了蹭」）完全合理，不得误杀；\n"
    "6. 若内容生硬、出戏、与当前日程明显矛盾、胡编未发生事实或质量不足，必须判 drop。\n"
    "只输出严格合法的 JSON 对象，不要附加任何解释或多余文字：\n"
    '{"decision": "send" | "drop", "score": 0..100, "reason": "简短中文原因"}'
)


def _format_recent_proactive_summary(
    recent_proactive_messages: list[str] | tuple[str, ...] | str | None,
    *,
    max_items: int = 5,
    max_chars: int = 480,
) -> str:
    """Format recent proactive message summaries compactly for PersonaJudge prompt injection."""
    if not recent_proactive_messages:
        return ""
    if isinstance(recent_proactive_messages, str):
        cleaned = recent_proactive_messages.strip()
        if not cleaned:
            return ""
        return cleaned[:max_chars]

    lines: list[str] = []
    used_chars = 0
    for item in list(recent_proactive_messages)[-max(1, int(max_items)) :]:
        text = " ".join(str(item or "").split()).strip()
        if not text:
            continue
        if len(text) > 110:
            text = text[:109].rstrip() + "…"
        line = text if text.startswith("-") else f"- {text}"
        projected = used_chars + len(line) + (1 if lines else 0)
        if lines and projected > max_chars:
            break
        lines.append(line)
        used_chars = projected
    return "\n".join(lines)[:max_chars]


@dataclass(slots=True)
class PersonaJudgeVerdict:
    """Structured fail-closed verdict from PersonaJudge or pre-judge claim guard."""

    allow: bool
    decision: Literal["send", "drop"]
    score: int
    reason: str
    source: str
    trace_id: str | None = None
    raw_output: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow": self.allow,
            "decision": self.decision,
            "score": self.score,
            "reason": self.reason,
            "source": self.source,
            "trace_id": self.trace_id,
        }


def detect_unverified_self_claim(draft: str, has_execution_receipt: bool) -> str | None:
    """Detect hallucinated/unverified completed real-world action self-claims when no receipt exists.

    Returns a descriptive rejection reason if intercepted, or ``None`` when allowed.
    """
    if has_execution_receipt:
        return None
    if not draft or not draft.strip():
        return None

    for pattern in (
        _FIRST_PERSON_SELF_CLAIM_RE,
        _IMPLICIT_RECENT_SELF_CLAIM_RE,
        _SHORT_RECENT_SELF_CLAIM_RE,
    ):
        for match in pattern.finditer(draft):
            claim_start = match.start("claim")
            claim_text = match.group("claim")
            # Check immediate preceding window within the same clause for non-self subjects or negation.
            prefix_window = draft[max(0, claim_start - 10) : claim_start]
            if _NON_SELF_OR_NEGATION_PREFIX_RE.search(prefix_window):
                continue
            # Also exclude hypothetical/question forms like "我刚买了吗？" if preceded by "如果/要是"
            clause_start = max(
                draft.rfind("，", 0, claim_start),
                draft.rfind(",", 0, claim_start),
                draft.rfind("。", 0, claim_start),
                draft.rfind("！", 0, claim_start),
                draft.rfind("？", 0, claim_start),
                draft.rfind("\n", 0, claim_start),
            )
            clause_prefix = draft[clause_start + 1 : claim_start]
            if _NON_SELF_OR_NEGATION_PREFIX_RE.search(clause_prefix):
                continue
            return f"unverified_self_claim: 无真实执行回执却自述已完成现实动作（命中: {claim_text}）"

    return None


def detect_remote_location_mismatch(draft: str) -> str | None:
    """Detect unambiguous long-distance weather/timezone questions that break same-town immersion.

    Returns a descriptive rejection reason if intercepted, or ``None`` when allowed.
    """
    if not draft or not draft.strip():
        return None
    match = _REMOTE_LOCATION_WEATHER_TIME_RE.search(draft)
    if match is None:
        return None
    phrase = match.group("phrase")
    return f"remote_location_mismatch: 同镇/同屋设定下出现异地天气或时差问句（命中: {phrase}）"


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw LLM text (supporting optional markdown fences)."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None

    candidates: list[str] = [cleaned]
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(cleaned[brace_start : brace_end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_judge_payload(
    raw_text: str,
    *,
    min_score: int,
    trace_id: str | None,
) -> PersonaJudgeVerdict:
    """Strictly validate PersonaJudge JSON output with fail-closed semantics."""
    payload = _extract_json_object(raw_text)
    if payload is None:
        return PersonaJudgeVerdict(
            allow=False,
            decision="drop",
            score=0,
            reason="fail_closed: persona_judge 返回非合法 JSON",
            source="fail_closed_parse",
            trace_id=trace_id,
            raw_output=raw_text[:400],
        )

    raw_decision = payload.get("decision")
    if not isinstance(raw_decision, str) or raw_decision.strip().lower() not in ("send", "drop"):
        return PersonaJudgeVerdict(
            allow=False,
            decision="drop",
            score=0,
            reason=f"fail_closed: persona_judge decision 非法 ({raw_decision!r})",
            source="fail_closed_parse",
            trace_id=trace_id,
            raw_output=raw_text[:400],
        )
    decision_norm = raw_decision.strip().lower()

    raw_score = payload.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return PersonaJudgeVerdict(
            allow=False,
            decision="drop",
            score=0,
            reason=f"fail_closed: persona_judge score 非法 ({raw_score!r})",
            source="fail_closed_parse",
            trace_id=trace_id,
            raw_output=raw_text[:400],
        )
    score_int = int(round(float(raw_score)))
    if score_int < 0 or score_int > 100:
        return PersonaJudgeVerdict(
            allow=False,
            decision="drop",
            score=0,
            reason=f"fail_closed: persona_judge score 越界 ({score_int})",
            source="fail_closed_parse",
            trace_id=trace_id,
            raw_output=raw_text[:400],
        )

    raw_reason = payload.get("reason")
    reason_str = str(raw_reason).strip() if raw_reason is not None else ""
    if not reason_str:
        reason_str = "no reason provided"

    if decision_norm != "send":
        return PersonaJudgeVerdict(
            allow=False,
            decision="drop",
            score=score_int,
            reason=reason_str,
            source="persona_judge_drop",
            trace_id=trace_id,
            raw_output=raw_text[:400],
        )

    if score_int < min_score:
        return PersonaJudgeVerdict(
            allow=False,
            decision="drop",
            score=score_int,
            reason=f"score_below_threshold ({score_int} < {min_score}): {reason_str}",
            source="fail_closed_score",
            trace_id=trace_id,
            raw_output=raw_text[:400],
        )

    return PersonaJudgeVerdict(
        allow=True,
        decision="send",
        score=score_int,
        reason=reason_str,
        source="persona_judge",
        trace_id=trace_id,
        raw_output=raw_text[:400],
    )


class PersonaJudge:
    """Read-only, strictly fail-closed proactive message quality judge via cheap LLM route."""

    def __init__(
        self,
        llm_client: Any,
        settings: Settings,
        *,
        min_score: int = DEFAULT_PERSONA_JUDGE_MIN_SCORE,
        max_tokens: int | None = DEFAULT_PERSONA_JUDGE_MAX_TOKENS,
        timeout_seconds: float | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings
        self.min_score = max(0, min(100, int(min_score)))
        if max_tokens is None or isinstance(max_tokens, bool):
            self.max_tokens: int | None = None
        else:
            parsed_max_tokens = int(max_tokens)
            self.max_tokens = max(32, parsed_max_tokens) if parsed_max_tokens > 0 else None
        self._default_timeout_seconds = _resolve_default_timeout_seconds(settings)
        if timeout_seconds is not None:
            self.timeout_seconds = max(MIN_PERSONA_JUDGE_TIMEOUT_SECONDS, float(timeout_seconds))
            self._timeout_explicit = True
        else:
            self.timeout_seconds = self._default_timeout_seconds
            self._timeout_explicit = False
        self._consecutive_timeouts: int = 0
        self._consecutive_failures: int = 0

    @property
    def health_stats(self) -> dict[str, Any]:
        """Read-only diagnostics for consecutive judge failures/timeouts."""
        return {
            "timeout_seconds": self.timeout_seconds,
            "consecutive_timeouts": self._consecutive_timeouts,
            "consecutive_failures": self._consecutive_failures,
        }

    async def _resolve_effective_timeout(self, timeout_override: float | None) -> float:
        if timeout_override is not None:
            return max(MIN_PERSONA_JUDGE_TIMEOUT_SECONDS, float(timeout_override))
        if self._timeout_explicit or self.timeout_seconds != self._default_timeout_seconds:
            return max(MIN_PERSONA_JUDGE_TIMEOUT_SECONDS, float(self.timeout_seconds))

        db = getattr(self.llm_client, "db", None)
        get_cfg = getattr(db, "get_config", None) if db is not None else None
        if callable(get_cfg):
            try:
                raw_direct = await get_cfg("persona_judge_timeout_seconds", None)
                if raw_direct is not None:
                    return _clamp_timeout_seconds(raw_direct, self.timeout_seconds)
                raw_proactive = await get_cfg("proactive_config", None)
                if isinstance(raw_proactive, dict) and raw_proactive.get("persona_judge_timeout_seconds") is not None:
                    return _clamp_timeout_seconds(
                        raw_proactive.get("persona_judge_timeout_seconds"),
                        self.timeout_seconds,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("PersonaJudge failed to read dynamic timeout from system_config: %s", exc)

        return max(MIN_PERSONA_JUDGE_TIMEOUT_SECONDS, float(self.timeout_seconds))

    async def evaluate(
        self,
        *,
        character_id: str,
        character_name: str,
        draft: str,
        intent: str = "life",
        short_bio: str = "",
        persona_excerpt: str = "",
        context_summary: str = "",
        has_execution_receipt: bool = True,
        min_score: int | None = None,
        timeout_seconds: float | None = None,
        local_time_text: str = "",
        sleep_state: str = "",
        current_schedule_activity: str = "",
        recent_proactive_messages: list[str] | tuple[str, ...] | str | None = None,
    ) -> PersonaJudgeVerdict:
        """Evaluate a proactive draft strictly read-only and fail-closed.

        NEVER mutates or rewrites ``draft``. Any drop decision, score below ``min_score``,
        invalid JSON, timeout, or runtime/network error yields ``allow=False``.
        """
        effective_min_score = (
            max(0, min(100, int(min_score))) if min_score is not None else self.min_score
        )
        effective_timeout = await self._resolve_effective_timeout(timeout_seconds)

        if not draft or not draft.strip():
            logger.warning(
                "PersonaJudge fail-closed drop (empty draft): character_id=%s intent=%s",
                character_id,
                intent,
            )
            return PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=0,
                reason="fail_closed: 候选主动消息草稿为空",
                source="fail_closed_empty",
            )

        claim_violation = detect_unverified_self_claim(draft, has_execution_receipt)
        if claim_violation is not None:
            logger.info(
                "PersonaJudge pre-guard blocked unverified self-claim: character_id=%s intent=%s reason=%s",
                character_id,
                intent,
                claim_violation,
            )
            return PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=0,
                reason=claim_violation,
                source="unverified_claim_rule",
            )

        remote_violation = detect_remote_location_mismatch(draft)
        if remote_violation is not None:
            logger.info(
                "PersonaJudge pre-guard blocked remote-location phrasing: character_id=%s intent=%s reason=%s",
                character_id,
                intent,
                remote_violation,
            )
            return PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=15,
                reason=remote_violation,
                source="remote_location_rule",
            )

        if self.llm_client is None:
            logger.warning(
                "PersonaJudge fail-closed drop (llm_client unavailable): character_id=%s intent=%s",
                character_id,
                intent,
            )
            return PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=0,
                reason="fail_closed: LLMClient 不可用",
                source="fail_closed_error",
            )

        persona_snippet = (persona_excerpt or "")[:DEFAULT_PERSONA_EXCERPT_MAX_CHARS]
        bio_snippet = (short_bio or "")[:160]
        ctx_snippet = (context_summary or "")[:650]
        local_time_snippet = " ".join(str(local_time_text or "").split()).strip()[:40]
        sleep_state_snippet = str(sleep_state or "").strip().lower()[:24]
        schedule_snippet = " ".join(str(current_schedule_activity or "").split()).strip()[:160]
        recent_proactive_block = _format_recent_proactive_summary(recent_proactive_messages)

        user_lines = [
            f"角色ID：{character_id}",
            f"角色名：{character_name}",
            f"角色简介：{bio_snippet or '（无）'}",
            f"人设摘录：{persona_snippet or '（无）'}",
            f"当前本地时间：{local_time_snippet or '（未提供）'}",
            f"角色作息状态（sleep_state）：{sleep_state_snippet or '（未提供）'}",
            f"当前日程活动：{schedule_snippet or '（无）'}",
            f"主动意图：{intent}",
            f"当前情境：{ctx_snippet or '（普通日常）'}",
            f"是否有真实执行回执：{'是' if has_execution_receipt else '否'}",
        ]
        if recent_proactive_block:
            user_lines.append(f"最近已发主动消息摘要：\n{recent_proactive_block}")
        else:
            user_lines.append("最近已发主动消息摘要：（近期无已发主动消息）")
        user_lines.append(f"候选主动消息草稿（只读评审，禁止改写）：\n{draft}")
        user_payload = "\n".join(user_lines)

        recent_count = (
            len(recent_proactive_messages)
            if isinstance(recent_proactive_messages, (list, tuple))
            else (1 if recent_proactive_block else 0)
        )
        manifest = {
            "purpose": "persona_judge",
            "character_id": character_id,
            "intent": intent,
            "draft_chars": len(draft),
            "min_score": effective_min_score,
            "max_tokens": self.max_tokens,
            "local_time": local_time_snippet or None,
            "sleep_state": sleep_state_snippet or None,
            "recent_proactive_count": recent_count,
        }

        judge_params: dict[str, Any] = {
            "temperature": 0.0,
            "timeout_s": effective_timeout,
            "disable_thinking": True,
        }
        if self.max_tokens is not None:
            judge_params["max_tokens"] = self.max_tokens

        try:
            llm_result = await asyncio.wait_for(
                self.llm_client.complete(
                    purpose="persona_judge",
                    system_prompt=_PERSONA_JUDGE_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_payload}],
                    manifest=manifest,
                    character_id=character_id,
                    params=judge_params,
                ),
                timeout=effective_timeout,
            )
        except asyncio.TimeoutError:
            self._consecutive_timeouts += 1
            self._consecutive_failures += 1
            log_fn = (
                logger.error
                if self._consecutive_timeouts >= CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                else logger.warning
            )
            log_fn(
                "PersonaJudge fail-closed drop (timeout after %.2fs, consecutive_timeouts=%d, "
                "consecutive_failures=%d): character_id=%s intent=%s%s",
                effective_timeout,
                self._consecutive_timeouts,
                self._consecutive_failures,
                character_id,
                intent,
                " — 建议检查 persona_judge 模型路由或切换非思考快模型"
                if self._consecutive_timeouts >= CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                else "",
            )
            return PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=0,
                reason=f"fail_closed: persona_judge 超时 ({effective_timeout:.2f}s)",
                source="fail_closed_timeout",
            )
        except Exception as exc:  # noqa: BLE001
            self._consecutive_failures += 1
            log_fn = (
                logger.error
                if self._consecutive_failures >= CONSECUTIVE_FAILURE_ALERT_THRESHOLD
                else logger.warning
            )
            log_fn(
                "PersonaJudge fail-closed drop (exception=%s, consecutive_failures=%d): "
                "character_id=%s intent=%s err=%s",
                type(exc).__name__,
                self._consecutive_failures,
                character_id,
                intent,
                exc,
            )
            return PersonaJudgeVerdict(
                allow=False,
                decision="drop",
                score=0,
                reason=f"fail_closed: persona_judge 调用异常 ({type(exc).__name__}: {exc})",
                source="fail_closed_error",
            )

        raw_content = getattr(llm_result, "content", "")
        trace_id = getattr(llm_result, "trace_id", None)
        verdict = _parse_judge_payload(
            str(raw_content or ""),
            min_score=effective_min_score,
            trace_id=trace_id,
        )
        if verdict.source == "fail_closed_parse":
            self._consecutive_failures += 1
            logger.warning(
                "PersonaJudge fail-closed parse error (consecutive_failures=%d): "
                "character_id=%s intent=%s reason=%s",
                self._consecutive_failures,
                character_id,
                intent,
                verdict.reason,
            )
        else:
            self._consecutive_timeouts = 0
            self._consecutive_failures = 0

        if not verdict.allow:
            logger.info(
                "PersonaJudge dropped proactive draft: character_id=%s intent=%s source=%s score=%d reason=%s",
                character_id,
                intent,
                verdict.source,
                verdict.score,
                verdict.reason,
            )
        return verdict
