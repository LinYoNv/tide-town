from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path

import pytest

from app.db.crypto import (
    ENC_PREFIX,
    SecretManager,
    generate_base64url_token,
    hash_password,
    is_pure_hex,
    mask_secret_tail,
    redact_headers,
    verify_password,
)
from app.db.database import Database, utc_now_iso
from app.db.migrations import SCHEMA_VERSION, run_migrations

EXPECTED_BUSINESS_TABLES = {
    "system_config",
    "providers",
    "model_routes",
    "characters",
    "town_places",
    "rooms",
    "character_states",
    "schedule_slots",
    "schedule_revisions",
    "audio_assets",
    "timeline_messages",
    "character_read_cursors",
    "worldbook_entries",
    "character_core_cards",
    "memories",
    "memory_embeddings",
    "memory_graph_edges",
    "prompt_slots",
    "llm_call_traces",
    "proactive_records",
    "auth_sessions",
    "worlds",
    "character_world_profiles",
}


@pytest.mark.asyncio
async def test_migrations_idempotent_and_defaults(tmp_path: Path) -> None:
    db = Database(tmp_path / "rp_town.db")
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)

        rows = await db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
        table_names = {r["name"] for r in rows}
        missing = EXPECTED_BUSINESS_TABLES - table_names
        assert not missing, f"Missing business tables: {missing}"
        assert "schema_migrations" in table_names
        assert "memories_fts" in table_names

        places = await db.fetchall("SELECT id FROM town_places")
        assert {r["id"] for r in places} == {"home", "cafe", "park", "bookstore"}

        rooms = await db.fetchall("SELECT id, place_id FROM rooms")
        assert len(rooms) == 12
        home_rooms = {r["id"] for r in rooms if r["place_id"] == "home"}
        assert home_rooms == {
            "home_living",
            "home_kitchen",
            "home_bath",
            "home_my_bedroom",
            "home_char_a_bedroom",
            "home_char_b_bedroom",
        }

        assert SCHEMA_VERSION == 15
        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        wardrobe_cols = {
            str(r["name"]): r["dflt_value"]
            for r in await db.fetchall("PRAGMA table_info(wardrobe_items)")
        }
        assert "image_style" in wardrobe_cols
        assert wardrobe_cols["image_style"] == "''"

        routes = await db.fetchall("SELECT purpose FROM model_routes")
        assert len(routes) == 13
        route_purposes = {r["purpose"] for r in routes}
        assert {"chat_main", "decision_default", "chat_image_prompt"}.issubset(route_purposes)
        route_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(model_routes)")}
        assert {
            "fallback_provider_id",
            "fallback_provider_key_id",
            "fallback_model_id",
        }.issubset(route_cols)

        slots = await db.fetchall("SELECT slot_key FROM prompt_slots ORDER BY sort_order")
        assert [r["slot_key"] for r in slots] == [
            "persona",
            "user_persona",
            "char_core_card",
            "town_world",
            "wb_static",
            "custom_text",
            "history",
            "live_state",
            "wb_dynamic",
            "memory_briefing",
            "relevant_memories",
            "current_state_peer",
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fts5_triggers_sync_insert_update_delete(tmp_path: Path) -> None:
    db = Database(tmp_path / "fts.db")
    await db.connect()
    try:
        await run_migrations(db)
        now = utc_now_iso()
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("char_a", "角色A", "温柔人设", now, now),
        )
        mem_id = await db.execute_write(
            """
            INSERT INTO memories (character_id, tier, content, tokenized_content, created_at, updated_at)
            VALUES (?, 'atom', ?, ?, ?, ?)
            """,
            ("char_a", "喜欢橘子汽水", "喜欢 橘子 汽水", now, now),
        )

        hits = await db.fetchall(
            "SELECT m.id FROM memories_fts f JOIN memories m ON m.id = f.rowid WHERE m.character_id = ? AND memories_fts MATCH ?",
            ("char_a", "橘子"),
        )
        assert [r["id"] for r in hits] == [mem_id]

        await db.execute_write(
            "UPDATE memories SET content = ?, tokenized_content = ?, updated_at = ? WHERE id = ?",
            ("喜欢柠檬红茶", "喜欢 柠檬 红茶", utc_now_iso(), mem_id),
        )
        old_hits = await db.fetchall(
            "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?", ("橘子",)
        )
        new_hits = await db.fetchall(
            "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?", ("柠檬",)
        )
        assert old_hits == []
        assert [r["rowid"] for r in new_hits] == [mem_id]

        await db.execute_write("DELETE FROM memories WHERE id = ?", (mem_id,))
        after_del = await db.fetchall(
            "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?", ("柠檬",)
        )
        assert after_del == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_atomic_next_timeline_seq_under_concurrency(tmp_path: Path) -> None:
    db = Database(tmp_path / "seq.db")
    await db.connect()
    try:
        await run_migrations(db)

        async def insert_one(idx: int) -> int:
            async with db.write_transaction() as conn:
                seq = await db.next_timeline_seq(conn)
                await conn.execute(
                    """
                    INSERT INTO timeline_messages
                      (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, created_at)
                    VALUES (?, 'phone', 'phone:dm:char_a', 'user', 'user', '["char_a"]', ?, ?)
                    """,
                    (seq, f"msg-{idx}", utc_now_iso()),
                )
                return seq

        seqs = await asyncio.gather(*(insert_one(i) for i in range(25)))
        assert sorted(seqs) == list(range(1, 26))
    finally:
        await db.close()


def test_crypto_aes_gcm_roundtrip_and_tokens(tmp_path: Path) -> None:
    secret_path = tmp_path / "app.secret"
    sm = SecretManager(secret_path)
    assert secret_path.exists()
    if os.name == "posix":
        mode = stat.S_IMODE(os.stat(secret_path).st_mode)
        assert mode == 0o600

    plaintext = "sk-test-secret-9988"
    c1 = sm.encrypt(plaintext)
    c2 = sm.encrypt(plaintext)
    assert c1.startswith(ENC_PREFIX)
    assert c1 != c2
    assert plaintext not in c1
    assert sm.decrypt(c1) == plaintext

    sm2 = SecretManager(secret_path)
    assert sm2.decrypt(c2) == plaintext

    assert mask_secret_tail(plaintext) == "****9988"
    assert mask_secret_tail("abc") == "****"
    assert mask_secret_tail(None) is None

    for _ in range(100):
        tok = generate_base64url_token(32)
        assert len(tok) >= 32
        assert not is_pure_hex(tok), f"Token must not be pure hex: {tok}"

    pw_hash = hash_password("StrongPass!2026")
    assert verify_password("StrongPass!2026", pw_hash) is True
    assert verify_password("WrongPass", pw_hash) is False

    redacted = redact_headers({"Authorization": "Bearer secret", "X-Api-Key": "k", "Content-Type": "application/json"})
    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["X-Api-Key"] == "[REDACTED]"
    assert redacted["Content-Type"] == "application/json"
