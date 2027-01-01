import asyncio
from unittest.mock import AsyncMock

import pytest
from app.image_gen import chat_image as image
from app.world.wardrobe_state import visual_outfit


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
