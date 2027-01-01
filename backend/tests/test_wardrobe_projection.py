import asyncio
from unittest.mock import AsyncMock

import pytest
from app.image_gen import chat_image as image
from app.world import wardrobe_neatness as neatness
from app.world.wardrobe_assets import format_outfit_one_line
from app.world.wardrobe_neatness import evaluate_departure_neatness
from app.world.wardrobe_state import (
    EMPTY_NOTE,
    free_layers_readiness,
    visual_outfit,
)


def _layers(*slots, removed=()):
    return {
        'pieces': [
            {'slot': slot, 'name': f'{slot}-物件', 'description': f'{slot}-描述', 'visual_tags': slot}
            for slot in slots
        ],
        'removed': list(removed),
    }


@pytest.mark.parametrize('note', ['已脱下', '裸睡', '全部衣物已脱下'])
def test_text_and_asset_projection(note, monkeypatch):
    old = dict(state_note=note, visual_tags='old_dress', outfit_name='旧裙',
               image_asset_id='img', wardrobe_item_id='id', accessories_text='旧项链')
    lookup = AsyncMock()
    monkeypatch.setattr(image.wardrobe_store, 'get_wardrobe_item', lookup)
    current, item = asyncio.run(image._resolve_primary_outfit_with_item(None, 'c', preloaded_outfit=old))
    lookup.assert_not_awaited()
    assert item is None and current == visual_outfit(old)
    assert set(current) == {'state_note'}
    assert image._has_explicit_non_default_outfit(current)
    section = image._format_outfit_section(current)
    assert section == image._format_outfit_section(old)
    assert '未登记' not in section and '旧' not in section and 'old_dress' not in section
    assert old['image_asset_id'] == 'img'


@pytest.mark.parametrize('note', ['脱下外套', '没有脱下衣服', '裸睡，重新穿上睡衣'])
def test_worn_keeps_tags(note):
    outfit = dict(state_note=note, visual_tags='sleepwear', image_asset_id='ref')
    assert visual_outfit(outfit) == outfit
    assert 'sleepwear' in image._format_outfit_section(outfit)
    assert '未登记' in image._format_outfit_section(None)


@pytest.mark.parametrize('note', ['已脱下', '裸睡', EMPTY_NOTE])
def test_one_line_empty_outfit_hides_history(note):
    outfit = {
        'state_note': note,
        'name': '旧连衣裙',
        'description': '旧连衣裙：白色吊带长裙',
        'accessories_text': '旧珍珠项链',
        'wardrobe_item_id': 'id',
    }
    assert format_outfit_one_line(outfit) == EMPTY_NOTE
    for leaked in ('旧连衣裙', '白色吊带长裙', '旧珍珠项链'):
        assert leaked not in format_outfit_one_line(outfit)
    assert format_outfit_one_line(outfit, max_chars=4) == '全部衣…'


def test_one_line_non_empty_outfit_keeps_text():
    outfit = {
        'state_note': '衣衫不整',
        'name': '连衣裙',
        'description': '白色吊带长裙',
        'accessories_text': '珍珠项链',
    }
    line = format_outfit_one_line(outfit)
    assert '白色吊带长裙' in line and '衣衫不整' in line and '珍珠项链' in line


def test_one_line_without_free_layers_still_formats():
    outfit = {'name': '春日针织开衫', 'description': '浅色针织开衫与休闲长裤'}
    assert '浅色针织开衫' in format_outfit_one_line(outfit)


def test_free_layers_readiness_none_cases():
    assert free_layers_readiness(None) is None
    assert free_layers_readiness({}) is None
    assert free_layers_readiness({'state_note': '衣衫不整', 'name': '连衣裙'}) is None
    assert free_layers_readiness({'free_layers': 'broken'}) is None
    assert free_layers_readiness({'free_layers': {'removed': []}}) is None


def test_free_layers_readiness_empty():
    assert free_layers_readiness({'free_layers': _layers('top', 'bottom', removed=('top', 'bottom'))}) == 'empty'
    assert free_layers_readiness({'state_note': EMPTY_NOTE, 'free_layers': _layers('top', 'bottom')}) == 'empty'
    assert free_layers_readiness({'free_layers': {'pieces': [], 'removed': []}}) == 'empty'


def test_free_layers_readiness_insufficient():
    assert free_layers_readiness({'free_layers': _layers('socks', 'footwear')}) == 'insufficient'
    assert free_layers_readiness({'free_layers': _layers('accessory')}) == 'insufficient'
    assert free_layers_readiness({'free_layers': _layers('top', 'bottom', removed=('bottom',))}) == 'insufficient'
    assert free_layers_readiness({'free_layers': _layers('outerwear', 'headwear')}) == 'insufficient'


def test_free_layers_readiness_complete():
    assert free_layers_readiness({'free_layers': _layers('top', 'bottom')}) == 'complete'
    assert free_layers_readiness({'free_layers': _layers('one_piece', 'footwear')}) == 'complete'
    assert free_layers_readiness(
        {'free_layers': _layers('one_piece', 'socks', removed=('socks',))}
    ) == 'complete'


def test_visual_outfit_strips_free_layers():
    outfit = {
        'state_note': '整洁',
        'name': '自由穿搭',
        'description': '白色衬衫；牛仔裤',
        'free_layers': _layers('top', 'bottom'),
    }
    projected = visual_outfit(outfit)
    assert 'free_layers' not in projected
    assert projected['description'] == '白色衬衫；牛仔裤'
    assert 'free_layers' in outfit
    assert visual_outfit({'state_note': EMPTY_NOTE, 'free_layers': _layers('top')}) == {
        'state_note': EMPTY_NOTE
    }


def _plan_for(outfit, monkeypatch):
    monkeypatch.setattr(neatness, 'get_current_outfit', AsyncMock(return_value=outfit))
    monkeypatch.setattr(neatness, 'compute_outfit_fingerprint', lambda _o: 'fp')
    monkeypatch.setattr(neatness, 'is_home_place', AsyncMock(return_value=False))
    monkeypatch.setattr(neatness, '_pick_replacement_outfit', AsyncMock(return_value={
        'target_action': 'wear_default_outdoor',
        'target_outfit_name': '日常常服',
        'target_outfit_category': 'outdoor',
        'target_outfit_description': '整洁得体的日常常服',
    }))
    return asyncio.run(evaluate_departure_neatness(
        None,
        'char-1',
        {'room_id': 'r1', 'place_id': 'p1'},
        {'room_id': 'r2', 'place_id': 'p2'},
    ))


@pytest.mark.parametrize('outfit', [
    {'state_note': EMPTY_NOTE},
    {'state_note': '已脱下', 'name': '旧连衣裙', 'description': '旧连衣裙'},
    {'state_note': EMPTY_NOTE, 'free_layers': _layers('top', 'bottom')},
])
def test_departure_detects_empty_outfit(outfit, monkeypatch):
    plan = _plan_for(dict(outfit), monkeypatch)
    assert plan.needs_dressing is True
    assert plan.reason == 'undressed'
    assert plan.mode == 'dress_up'


def test_departure_detects_insufficient_free_layers(monkeypatch):
    outfit = {
        'state_note': '',
        'name': '自由穿搭',
        'description': '短袜：白色棉袜；鞋子：帆布鞋',
        'free_layers': _layers('socks', 'footwear'),
    }
    plan = _plan_for(outfit, monkeypatch)
    assert plan.needs_dressing is True
    assert plan.reason == 'undressed'
    assert plan.mode == 'dress_up'


def test_departure_allows_complete_free_layers(monkeypatch):
    outfit = {
        'state_note': '',
        'name': '自由穿搭',
        'description': '衬衫：白色衬衫；长裤：牛仔长裤',
        'free_layers': _layers('top', 'bottom'),
    }
    plan = _plan_for(outfit, monkeypatch)
    assert plan.needs_dressing is False
    assert plan.reason == 'clean'


def test_departure_keeps_legacy_rule_without_free_layers(monkeypatch):
    plan = _plan_for({'state_note': '', 'name': '春日针织开衫', 'description': '浅色针织开衫与长裤'}, monkeypatch)
    assert plan.needs_dressing is False
    assert plan.reason == 'clean'
