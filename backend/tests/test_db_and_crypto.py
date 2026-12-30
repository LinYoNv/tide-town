from __future__ import annotations

import asyncio
import os
import sqlite3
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
    "directed_scenes",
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

        assert SCHEMA_VERSION == 16
        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        wardrobe_cols = {
            str(r["name"]): r["dflt_value"]
            for r in await db.fetchall("PRAGMA table_info(wardrobe_items)")
        }
        assert "image_style" in wardrobe_cols
        assert wardrobe_cols["image_style"] == "''"

        routes = await db.fetchall("SELECT purpose FROM model_routes")
        assert len(routes) == 14
        route_purposes = {r["purpose"] for r in routes}
        assert {"chat_main", "decision_default", "chat_image_prompt", "chat_assist"}.issubset(route_purposes)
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


@pytest.mark.asyncio
async def test_v16_directed_scenes_migration_and_cascade_delete(tmp_path: Path) -> None:
    db = Database(tmp_path / "v16_directed.db")
    await db.connect()
    try:
        await run_migrations(db)

        # Simulate v15 -> v16 upgrade path and confirm strict idempotency
        async with db.write_transaction() as conn:
            await conn.execute("DROP TABLE directed_scenes")
            await conn.execute("DELETE FROM schema_migrations WHERE version >= 16")
        await run_migrations(db)
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        idx_names = {
            str(r["name"])
            for r in await db.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'directed_scenes'"
            )
        }
        assert {"idx_directed_scenes_world_status", "idx_directed_scenes_source"}.issubset(idx_names)

        now = utc_now_iso()
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("char_init", "发起者", "温柔", now, now),
        )
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("char_tgt", "目标者", "沉静", now, now),
        )
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("char_third", "第三者", "开朗", now, now),
        )

        # Insert source timeline message
        src_msg_id = await db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, room_id, sender_type, sender_id, visible_char_ids_json, content, created_at)
            VALUES (1, 'in_person', 'room:home_living', 'home_living', 'user', 'user', '["char_init"]', '帮我问一下', ?)
            """,
            (now,),
        )

        # Insert valid directed_scenes rows (including multiple NULL source_message_id rows)
        await db.execute_write(
            """
            INSERT INTO directed_scenes
              (scene_id, world_id, initiator_id, target_id, transport, room_id, directive,
               status, report_status, report_policy, source_message_id, source_room_key,
               created_at, updated_at, expires_at)
            VALUES
              ('scene_1', 'tide_town', 'char_init', 'char_tgt', 'phone', 'home_living', '问问近况',
               'running', 'pending', 'auto', ?, 'room:home_living', ?, ?, ?)
            """,
            (src_msg_id, now, now, now),
        )
        await db.execute_write(
            """
            INSERT INTO directed_scenes
              (scene_id, world_id, initiator_id, target_id, transport, directive,
               status, created_at, updated_at)
            VALUES
              ('scene_null_1', 'tide_town', 'char_tgt', 'char_third', 'in_person', '聊一会',
               'waiting', ?, ?),
              ('scene_null_2', 'tide_town', 'char_tgt', 'char_third', 'move', '过去看看',
               'completed', ?, ?)
            """,
            (now, now, now, now),
        )

        # Partial unique index must reject duplicate non-NULL source_message_id
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, directive,
                   status, source_message_id, created_at, updated_at)
                VALUES
                  ('scene_dup', 'tide_town', 'char_init', 'char_tgt', 'phone', '重复',
                   'running', ?, ?, ?)
                """,
                (src_msg_id, now, now),
            )

        # CHECK constraint must reject invalid transport / status
        with pytest.raises(sqlite3.IntegrityError):
            await db.execute_write(
                """
                INSERT INTO directed_scenes
                  (scene_id, world_id, initiator_id, target_id, transport, directive,
                   status, created_at, updated_at)
                VALUES
                  ('scene_bad', 'tide_town', 'char_init', 'char_tgt', 'telepathy', '非法',
                   'running', ?, ?)
                """,
                (now, now),
            )

        # ON DELETE SET NULL on source_message_id
        await db.execute_write("DELETE FROM timeline_messages WHERE id = ?", (src_msg_id,))
        row_after_msg_del = await db.fetchone(
            "SELECT source_message_id FROM directed_scenes WHERE scene_id = 'scene_1'"
        )
        assert row_after_msg_del is not None and row_after_msg_del["source_message_id"] is None

        # ON DELETE CASCADE on initiator_id: deleting char_init removes scene_1 with zero FK errors
        await db.execute_write("DELETE FROM characters WHERE id = 'char_init'")
        assert await db.fetchone("SELECT scene_id FROM directed_scenes WHERE scene_id = 'scene_1'") is None
        assert await db.fetchall("PRAGMA foreign_key_check") == []

        # ON DELETE CASCADE on target_id: deleting char_third removes scene_null_1 & scene_null_2 cleanly
        await db.execute_write("DELETE FROM characters WHERE id = 'char_third'")
        remaining = await db.fetchall("SELECT scene_id FROM directed_scenes")
        assert remaining == []
        assert await db.fetchall("PRAGMA foreign_key_check") == []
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
