"""Free dressing: compose a draft without mutating the source set or active outfit."""
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from app.config import AppError
from app.db.database import Database
from app.world.wardrobe_store import _ensure_character_exists

Slot = Literal['top', 'bottom', 'one_piece', 'outerwear', 'footwear', 'socks',
               'headwear', 'eyewear', 'accessory']


class DressingPreference(BaseModel):
    model_config = ConfigDict(extra='forbid')
    free_dressing: StrictBool


class Piece(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, frozen=True)
    slot: Slot
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=1000)
    visual_tags: str = Field(default='', max_length=1000)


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
            'ON CONFLICT(character_id) DO UPDATE SET free_dressing=excluded.free_dressing', (cid, int(value)))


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
        'SELECT * FROM wardrobe_pieces WHERE character_id=? ORDER BY rowid DESC', (cid,))]
