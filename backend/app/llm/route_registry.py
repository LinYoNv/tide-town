"""Single source of truth for all model route purposes and metadata."""

from __future__ import annotations

from typing import Any

MODEL_ROUTE_PURPOSE_META: dict[str, dict[str, Any]] = {
    "chat_main": {
        "label": "主对话模型",
        "description": "全部角色日常对话共享的主力模型（不会自动回落小模型）",
        "category": "chat",
        "inherits_from": None,
        "supports_fallback": True,
        "testable": False,
    },
    "utility_default": {
        "label": "默认便宜小模型",
        "description": "未单独配置的辅助文本用途默认回落至此模型",
        "category": "utility",
        "inherits_from": None,
        "supports_fallback": True,
        "testable": False,
    },
    "decision_default": {
        "label": "默认决策模型",
        "description": (
            "全局专职决策模型（用于群聊读空气、主动消息人设质检、"
            "日程/换装/生图/情绪智能门控、电视伴看选片等结构化判读，0 思考输出，延迟约 1~2 秒）"
        ),
        "category": "decision",
        "inherits_from": None,
        "supports_fallback": True,
        "testable": True,
    },
    "air_judge_a": {
        "label": "多角色群聊判读 A",
        "description": "专职决策模型：评估多角色场景发言意愿与先后顺序（A 路，留空自动继承默认决策模型，不参与默认小模型一键套用）",
        "category": "decision",
        "inherits_from": "decision_default",
        "supports_fallback": True,
        "testable": True,
    },
    "air_judge_b": {
        "label": "多角色群聊判读 B",
        "description": "专职决策模型：评估多角色场景发言意愿与接力顺序（B 路，留空自动继承默认决策模型，不参与默认小模型一键套用）",
        "category": "decision",
        "inherits_from": "decision_default",
        "supports_fallback": True,
        "testable": True,
    },
    "schedule_planner": {
        "label": "每日日程规划",
        "description": "生成角色 24 小时行程与今日穿搭安排",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    },
    "schedule_revisor": {
        "label": "日程与穿搭动态修订",
        "description": "根据对话临时调整后续日程或即时换装状态",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    },
    "memory_summarizer": {
        "label": "长期记忆提炼",
        "description": "长期记忆批量沉淀与一句话纠偏（不含睡前日记）",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    },
    "persona_judge": {
        "label": "主动消息人设质检",
        "description": "主动消息人设审核（已配置默认决策模型时优先自动走决策模型，未配置时回退此文本模型）",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    },
    "backstage": {
        "label": "幕后小剧场",
        "description": "生成角色离线共处时的轻量幕后互动片段",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    },
    "chat_image_prompt": {
        "label": "生图提示词编写",
        "description": "未单独配置时自动回落 utility_default 或 chat_main",
        "category": "utility",
        "inherits_from": "chat_main",
        "supports_fallback": False,
        "testable": False,
    },
    "chat_assist": {
        "label": "AI 帮写 / 扩写",
        "description": "在聊天输入框旁一键代答或扩写草稿（留空自动回落默认小模型或主对话模型）",
        "category": "utility",
        "inherits_from": "utility_default",
        "supports_fallback": False,
        "testable": False,
    },
    "embedding": {
        "label": "向量嵌入模型",
        "description": "为长期记忆生成向量用于语义检索",
        "category": "embedding",
        "inherits_from": None,
        "supports_fallback": False,
        "testable": True,
    },
    "rerank": {
        "label": "记忆重排模型",
        "description": "对召回候选记忆做相关性精排",
        "category": "rerank",
        "inherits_from": None,
        "supports_fallback": False,
        "testable": True,
    },
}

ALL_MODEL_PURPOSES: tuple[str, ...] = tuple(MODEL_ROUTE_PURPOSE_META.keys())
DEFAULT_MODEL_PURPOSES: tuple[str, ...] = ALL_MODEL_PURPOSES

DECISION_PURPOSES: frozenset[str] = frozenset({"decision_default", "air_judge_a", "air_judge_b"})
UTILITY_TEXT_PURPOSES: frozenset[str] = frozenset(
    {
        "utility_default",
        "schedule_planner",
        "schedule_revisor",
        "memory_summarizer",
        "persona_judge",
        "backstage",
        "chat_image_prompt",
        "chat_assist",
    }
)
UTILITY_APPLY_TARGET_PURPOSES: tuple[str, ...] = tuple(
    p for p in ALL_MODEL_PURPOSES if p in UTILITY_TEXT_PURPOSES and p != "utility_default"
)
TESTABLE_ROUTE_PURPOSES: frozenset[str] = frozenset(
    {"decision_default", "air_judge_a", "air_judge_b", "embedding", "rerank"}
)
RETRIEVAL_PURPOSES: frozenset[str] = frozenset({"embedding", "rerank"})
