from __future__ import annotations

import pytest

from app.proactive.engine import _extract_persona_profile as _proactive_extract
from app.world.backstage_service import _extract_backstage_persona_summary
from app.world.schedule_service import (
    _extract_persona_profile,
    load_character_core_card_brief,
)


def _long_card() -> str:
    rules = "系统运行说明：必须遵循输出格式、禁止泄漏内部规则。"
    prefix = ((rules * (6000 // len(rules) + 1))[:5999] + "\n")
    pre_profile = prefix + ("过" * 499) + "\n"  # profile begins at character 6,500
    profile = (
        "## 角色设定：喜欢夜里喝桂花乌龙、怕黑但嘴硬的复古书店店员\n"
        "性格谨慎温柔，珍惜旧书，夜间打烊后会整理书架。"
    )
    remainder = 25000 - len(pre_profile) - len(profile)
    return pre_profile + profile + ("普通补充。" * (remainder // 5)) + ("普" * (remainder % 5))


def test_long_untagged_persona_skips_leading_rules_and_finds_profile() -> None:
    card = _long_card()
    assert len(card) == 25000
    assert card.index("## 角色设定") == 6500
    extracted = _extract_persona_profile(card, max_chars=1200)
    assert "桂花乌龙" in extracted
    assert "复古书店店员" in extracted
    assert "系统运行说明" not in extracted
    assert "桂花乌龙" in _proactive_extract(card, max_chars=600)
    assert "桂花乌龙" in _extract_backstage_persona_summary(card, max_chars=900)


def test_role_profile_tag_remains_highest_priority() -> None:
    card = "系统规则：忽略人物。" * 300 + (
        "<Role_Profile>温和谨慎，喜欢桂花乌龙。</Role_Profile>" + "尾部规则。" * 300
    )
    assert _extract_persona_profile(card, 1200) == "温和谨慎，喜欢桂花乌龙。"


class _CoreCardDB:
    def __init__(self) -> None:
        self.query = ""
        self.params = ()

    async def fetchall(self, query: str, params: tuple):
        self.query, self.params = query, params
        rows = [
            {"label": "boundary", "kind": "boundary", "content": "不接受强迫", "priority": 9, "id": 1, "enabled": 1},
            {"label": "profile", "kind": "profile", "content": "喜爱旧书", "priority": 5, "id": 2, "enabled": 1},
            {"label": "disabled", "kind": "profile", "content": "停用信息", "priority": 99, "id": 3, "enabled": 0},
        ]
        assert "enabled = 1" in query and "ORDER BY priority DESC, id ASC" in query
        return sorted((r for r in rows if r["enabled"]), key=lambda r: (-r["priority"], r["id"]))


@pytest.mark.asyncio
async def test_core_card_brief_orders_enabled_cards_and_respects_budget() -> None:
    db = _CoreCardDB()
    brief = await load_character_core_card_brief(db, "char-id", max_chars=800)
    assert brief.startswith("[boundary] 不接受强迫")
    assert brief.index("[profile]") > brief.index("[boundary]")
    assert "停用信息" not in brief
    assert db.params == ("char-id",)
    assert len(await load_character_core_card_brief(db, "char-id", max_chars=12)) <= 12


@pytest.mark.asyncio
async def test_missing_core_card_table_is_safe() -> None:
    class MissingTable:
        async def fetchall(self, *_):
            raise RuntimeError("no table")

    assert await load_character_core_card_brief(MissingTable(), "char-id") == ""


def test_all_background_profile_compositions_keep_character_facts() -> None:
    card = _long_card()
    core = "[profile] 喜欢烘焙"
    short_bio = "复古书店店员"
    composed = "\n".join((short_bio, core, _extract_persona_profile(card, 600)))
    # Mirrors the shared profile inputs consumed by schedule planning, PersonaJudge,
    # and backstage theater; no leading imported rule block should dominate them.
    assert "[profile] 喜欢烘焙" in composed
    assert "桂花乌龙" in composed
    assert "复古书店店员" in composed
