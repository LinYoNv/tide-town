"""Free dressing: compose a draft without mutating the source set or active outfit."""
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from app.config import AppError
from app.db.database import Database
from app.world.wardrobe_state import EMPTY_NOTE, wear_state
from app.world.wardrobe_store import (
    _ensure_character_exists, compute_outfit_fingerprint, parse_current_outfit_json,
    wear_outfit_if_unchanged,
)

Slot = Literal['top', 'bottom', 'one_piece', 'outerwear', 'footwear', 'socks',
               'headwear', 'eyewear', 'accessory']

# Matches the composer limits enforced by frontend/src/pages/FreeDressingPanel.tsx.
PIECE_TEXT_MAX_CHARS = 300
# Hard cap on saved piece reads so the collection query can never scan unboundedly.
COLLECTION_LIMIT = 200


class DressingPreference(BaseModel):
    model_config = ConfigDict(extra='forbid')
    free_dressing: StrictBool


class AiPreference(BaseModel):
    model_config = ConfigDict(extra='forbid')
    ai_dressing: StrictBool


class Piece(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, frozen=True)
    slot: Slot
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=PIECE_TEXT_MAX_CHARS)
    visual_tags: str = Field(default='', max_length=PIECE_TEXT_MAX_CHARS)


class Draft(BaseModel):
    model_config = ConfigDict(extra='forbid')
    # Explicitly resolved parts only. Never infer parts from a legacy tag string.
    base: list[Piece] = Field(max_length=9)
    remove: set[Slot] = Field(default_factory=set)
    equip: list[Piece] = Field(default_factory=list, max_length=9)

    def compose(self) -> list[Piece]:
        for group in (self.base, self.equip):
            slots = {p.slot for p in group}
            if len(slots) != len(group) or ('one_piece' in slots and slots & {'top', 'bottom'}):
                raise AppError('ERR_SLOT_CONFLICT', '同一批衣物存在部位冲突', status_code=422)
        worn = {p.slot: p for p in self.base if p.slot not in self.remove}
        for piece in self.equip:
            if piece.slot == 'one_piece':
                worn.pop('top', None)
                worn.pop('bottom', None)
            elif piece.slot in ('top', 'bottom'):
                worn.pop('one_piece', None)
            worn[piece.slot] = piece
        return list(worn.values())


async def enabled(db: Database, cid: str) -> bool:
    await _ensure_character_exists(db, cid)
    row = await db.fetchone('SELECT free_dressing FROM wardrobe_preferences WHERE character_id=?', (cid,))
    return bool(row and row['free_dressing'])


async def set_enabled(db: Database, cid: str, value: bool) -> None:
    async with db.write_transaction() as conn:
        await _ensure_character_exists(db, cid)
        await conn.execute(
            'INSERT INTO wardrobe_preferences(character_id,free_dressing) VALUES (?,?) '
            'ON CONFLICT(character_id) DO UPDATE SET free_dressing=excluded.free_dressing, '
            'ai_dressing=CASE WHEN excluded.free_dressing THEN ai_dressing ELSE 0 END', (cid, int(value)))


async def preferences(db: Database, cid: str) -> dict[str, bool]:
    row = await db.fetchone(
        'SELECT free_dressing,ai_dressing FROM wardrobe_preferences WHERE character_id=?', (cid,))
    manual = bool(row and row['free_dressing'])
    return {'free_dressing': manual, 'ai_dressing': bool(manual and row['ai_dressing'])}


async def ai_enabled(db: Database, cid: str) -> bool:
    return (await preferences(db, cid))['ai_dressing']


async def set_ai_enabled(db: Database, cid: str, value: bool) -> None:
    # A stale AI toggle must never re-enable a disabled master switch.
    async with db.write_transaction() as conn:
        await require_enabled(db, cid)
        await conn.execute('UPDATE wardrobe_preferences SET ai_dressing=? WHERE character_id=?',
                           (int(value), cid))


async def require_enabled(db: Database, cid: str) -> None:
    if not await enabled(db, cid):
        raise AppError('ERR_FREE_DRESSING_OFF', '该角色未开启自由穿搭', status_code=409)


async def collect(db: Database, cid: str, piece: Piece) -> dict:
    fields = (cid, piece.slot, piece.name, piece.description, piece.visual_tags)
    async with db.write_transaction() as conn:
        await require_enabled(db, cid)
        await conn.execute(
            'INSERT INTO wardrobe_pieces(id,character_id,slot,name,description,visual_tags) '
            'VALUES (?,?,?,?,?,?) ON CONFLICT(character_id,slot,name,description,visual_tags) DO NOTHING',
            (uuid4().hex, *fields))
        row = await db.fetchone(
            'SELECT * FROM wardrobe_pieces WHERE character_id=? AND slot=? AND name=? '
            'AND description=? AND visual_tags=?', fields)
        return dict(row)


async def collection(db: Database, cid: str) -> list[dict]:
    await _ensure_character_exists(db, cid)
    return [dict(row) for row in await db.fetchall(
        'SELECT * FROM wardrobe_pieces WHERE character_id=? ORDER BY rowid DESC LIMIT ?',
        (cid, COLLECTION_LIMIT))]


def compose_fields(pieces: list[Piece]) -> dict[str, str] | None:
    if not pieces:
        return None
    return {
        'description': '；'.join(f'{p.name}：{p.description}' for p in pieces),
        'visual_tags': ', '.join(p.visual_tags for p in pieces if p.visual_tags),
    }


class Layers(BaseModel):
    # Keep original ordering even when a piece is temporarily taken off.
    pieces: list[Piece] = Field(min_length=1, max_length=9)
    removed: list[Slot] = Field(default_factory=list, max_length=9)

    def active(self) -> list[Piece]:
        return [p for p in self.pieces if p.slot not in self.removed]


class ApplyDraft(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: str = Field(min_length=1, max_length=64)
    pieces: list[Piece] = Field(min_length=1, max_length=9)
    category: str = 'outdoor'
    allow_weather: StrictBool = False


class ChangeSlot(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: str = Field(min_length=1, max_length=64)
    slot: Slot
    worn: StrictBool


async def read_current(db: Database, cid: str) -> dict | None:
    await require_enabled(db, cid)
    # A legacy daily fallback is not the snapshot checked by the atomic writer.
    row = await db.fetchone('SELECT current_outfit_json FROM character_states WHERE character_id=?', (cid,))
    return parse_current_outfit_json(row['current_outfit_json']) if row else None


def layers_of(current: dict | None) -> Layers | None:
    if not current or not current.get('free_layers'):
        return None
    layers = Layers.model_validate(current['free_layers'])
    if wear_state(current) == 'empty':
        layers.removed = [p.slot for p in layers.pieces]
    return layers


def snapshot(current: dict | None) -> dict:
    layers = layers_of(current)
    active = layers.active() if layers else []
    return {
        'version': compute_outfit_fingerprint(current),
        'legacy': {
            'description': current.get('description') or '',
            'visual_tags': current.get('visual_tags') or '',
            'category': current.get('category') or 'outdoor',
        } if current and not layers else None,
        'locked': bool(current and current.get('locked_by_user')),
        'category': current.get('category', 'outdoor') if layers else 'outdoor',
        'pieces': active,
        'set_fields': compose_fields(active),
        'removed': [p for p in layers.pieces if p.slot in layers.removed] if layers else [],
    }


def format_ai_context(current: dict | None, saved_pieces: list[dict], *, limit: int = 20) -> str:
    layers = layers_of(current)
    lines = ['- AI 自主穿搭：已开启（可使用 action="free_change" 逐步增减、脱下或穿回单品）']
    if layers:
        active = layers.active()
        removed = [p for p in layers.pieces if p.slot in layers.removed]
        lines.append('- 当前单品：' + ('；'.join(f'{p.slot}:{p.name}' for p in active) if active else '全部已脱下'))
        if removed:
            lines.append('- 已脱下（可用 restore_slots 原样穿回）：' + '；'.join(f'{p.slot}:{p.name}' for p in removed))
    else:
        lines.append('- 当前单品：尚未启用单品层（如装备新单品将切入自由穿搭；不可对普通套装凭空 remove/restore）')
    if saved_pieces:
        lines.append('- 单品收藏（可用 equip_piece_ids 复用）：')
        for row in saved_pieces[:limit]:
            lines.append(f"  * {row['id']} [{row['slot']}] {row['name']}")
    return '\n'.join(lines)


async def resolve_ai_layers(
    db: Database,
    cid: str,
    current: dict | None,
    *,
    remove_slots: list[str] | None = None,
    restore_slots: list[str] | None = None,
    equip_piece_ids: list[str] | None = None,
    equip_pieces: list[dict] | None = None,
) -> Layers | None:
    """Compute next free-dressing Layers for an AI chat change without mutating collections.

    Returns None when no valid change could be produced.
    """
    valid_slots = {'top', 'bottom', 'one_piece', 'outerwear', 'footwear', 'socks',
                   'headwear', 'eyewear', 'accessory'}
    base_layers = layers_of(current)
    pieces_by_slot: dict[str, Piece] = {p.slot: p for p in base_layers.pieces} if base_layers else {}
    removed_set: set[str] = set(base_layers.removed) if base_layers else set()
    changed = False

    for raw_slot in (remove_slots or []):
        slot = str(raw_slot or '').strip()
        if slot in pieces_by_slot and slot not in removed_set:
            removed_set.add(slot)
            changed = True

    for raw_slot in (restore_slots or []):
        slot = str(raw_slot or '').strip()
        if slot in pieces_by_slot and slot in removed_set:
            if slot == 'one_piece':
                for conflict in ('top', 'bottom'):
                    if conflict in pieces_by_slot and conflict not in removed_set:
                        removed_set.add(conflict)
            elif slot in ('top', 'bottom') and 'one_piece' in pieces_by_slot and 'one_piece' not in removed_set:
                removed_set.add('one_piece')
            removed_set.remove(slot)
            changed = True

    to_equip: list[Piece] = []
    for raw_id in (equip_piece_ids or [])[:9]:
        pid = str(raw_id or '').strip()
        if not pid:
            continue
        row = await db.fetchone(
            'SELECT slot,name,description,visual_tags FROM wardrobe_pieces WHERE id=? AND character_id=?',
            (pid, cid),
        )
        if not row:
            continue
        try:
            to_equip.append(Piece(
                slot=row['slot'],
                name=row['name'],
                description=row['description'],
                visual_tags=row['visual_tags'] or '',
            ))
        except Exception:
            continue

    for raw_piece in (equip_pieces or [])[:9]:
        if not isinstance(raw_piece, dict):
            continue
        slot = str(raw_piece.get('slot') or '').strip()
        name = str(raw_piece.get('name') or '').strip()
        desc = str(raw_piece.get('description') or name).strip()
        vtags = str(raw_piece.get('visual_tags') or '').strip()
        if slot not in valid_slots or not name or not desc:
            continue
        try:
            to_equip.append(Piece(slot=slot, name=name[:100],
                                  description=desc[:PIECE_TEXT_MAX_CHARS],
                                  visual_tags=vtags[:PIECE_TEXT_MAX_CHARS]))
        except Exception:
            continue

    seen_batch: set[str] = set()
    for piece in to_equip:
        if piece.slot in seen_batch:
            continue
        if piece.slot == 'one_piece' and seen_batch & {'top', 'bottom'}:
            continue
        if piece.slot in ('top', 'bottom') and 'one_piece' in seen_batch:
            continue
        seen_batch.add(piece.slot)
        if piece.slot == 'one_piece':
            pieces_by_slot.pop('top', None)
            pieces_by_slot.pop('bottom', None)
            removed_set.discard('top')
            removed_set.discard('bottom')
        elif piece.slot in ('top', 'bottom'):
            pieces_by_slot.pop('one_piece', None)
            removed_set.discard('one_piece')
        existing = pieces_by_slot.get(piece.slot)
        if existing != piece or piece.slot in removed_set:
            pieces_by_slot[piece.slot] = piece
            removed_set.discard(piece.slot)
            changed = True

    if not changed or not pieces_by_slot:
        return None
    return Layers(
        pieces=list(pieces_by_slot.values()),
        removed=[slot for slot in pieces_by_slot if slot in removed_set],
    )


async def apply(
    db: Database,
    cid: str,
    change: ApplyDraft | ChangeSlot,
    local_date: str,
    *,
    expected_world_id: str | None = None,
) -> dict:
    current = await read_current(db, cid)
    conflict = AppError('ERR_OUTFIT_CHANGED', '穿搭已变化，请刷新后重试', status_code=409)
    if compute_outfit_fingerprint(current) != change.version:
        raise conflict
    if isinstance(change, ApplyDraft):
        layers = Layers(pieces=Draft(base=change.pieces).compose())
        category = change.category
    else:
        layers = layers_of(current)
        if not layers or not current or not any(p.slot == change.slot for p in layers.pieces):
            raise conflict
        if change.worn != (change.slot in layers.removed):
            raise conflict
        if change.worn:
            layers.removed.remove(change.slot)
        else:
            layers.removed.append(change.slot)
        category = current['category']

    fields = compose_fields(layers.active())
    result = await wear_outfit_if_unchanged(
        db, cid, expected_fingerprint=change.version, expected_world_id=expected_world_id,
        forbid_override_if_locked=True,
        allow_weather=isinstance(change, ApplyDraft) and change.allow_weather,
        free_layers=layers.model_dump(), source='manual', category=category, local_date=local_date,
        name='自由穿搭', state_note='' if fields else EMPTY_NOTE,
        **(fields or {'description': EMPTY_NOTE, 'visual_tags': ''}),
    )
    if result['status'] == 'skipped_locked':
        raise AppError('ERR_OUTFIT_LOCKED', '当前穿搭已锁定，请先解锁', status_code=409)
    if result['status'] == 'skipped_world_changed':
        raise AppError('ERR_OUTFIT_CHANGED', '世界已切换，请刷新后重试', status_code=409)
    if result['status'] != 'applied':
        raise conflict
    return result['current_outfit']
