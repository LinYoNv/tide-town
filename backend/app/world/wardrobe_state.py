"""Whole-outfit transitions during the legacy single-snapshot migration."""
import re
from typing import Any, Literal

EMPTY_NOTE = '全部衣物已脱下'
# Accept complete clauses only: plans, negations and partial removal aren't events.
_EMPTY = re.compile(
    r'(?:目前|当前|现在|正在|已经|已)*(?:裸睡(?:中)?|全裸|未着衣物?|没(?:有)?穿衣服|'
    r'一丝不挂|不着寸缕|脱光(?:了)?(?:衣服|衣物)?|脱下(?:了)?(?:所有|全部|全身)衣[服物]|'
    r'(?:所有|全部|全身)?衣[服物](?:已经|已|都|全部|均)*脱(?:下|掉|光)(?:了)?)'
)
_WORN = re.compile(r'(?:目前|当前|现在|已经|已|又|重新)*(?:穿上|穿好|换上|穿回|穿着).+')


def wear_state(outfit: dict[str, Any] | None) -> Literal['unknown', 'empty', 'worn']:
    if not outfit:
        return 'unknown'
    note = str(outfit.get('state_note') or '').strip()
    if note in ('脱下', '已脱下', '已经脱下'):
        return 'empty'
    for clause in reversed(re.split(r'[，。；,;\n]', note)):
        text = clause.strip()
        if _WORN.fullmatch(text) or text in ('已穿好', '穿戴整齐', '已重新穿好'):
            return 'worn'
        if _EMPTY.fullmatch(text):
            return 'empty'
    return 'worn'


def visual_outfit(outfit: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep an explicit override without leaking historical tags or asset IDs."""
    if wear_state(outfit) == 'empty':
        return {'state_note': EMPTY_NOTE}
    if outfit and 'free_layers' in outfit:
        # Recovery data must never enter a visual prompt or reference selection.
        return {key: value for key, value in outfit.items() if key != 'free_layers'}
    return outfit


def transition_note(change: dict[str, Any], note: str) -> str:
    state = change.get('wear_state')
    if state == 'empty':
        return EMPTY_NOTE
    if state == 'worn' and wear_state({'state_note': note}) == 'empty':
        return ''
    return note
