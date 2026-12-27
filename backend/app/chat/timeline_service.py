"""Unified timeline storage, strict character visibility isolation, and image upload handling."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from app.config import AppError, Settings
from app.db.crypto import atomic_write_bytes
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.world.rest_gate import is_sleep_gate_enabled

logger = logging.getLogger(__name__)

_SAFE_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_REPLY_EXCERPT_MAX_CHARS = 120
WAKEUP_PENDING_GROUP_SCOPE_KEY = "wakeup_pending:phone:group"
PHONE_READ_GROUP_SCOPE_KEY = "phone_read:phone:group"


def format_phone_channel_label(room_key: str | None) -> str:
    """Return an explicit Chinese label distinguishing phone group chat vs DM vs peer chat."""
    rk = str(room_key or "").strip()
    if rk == "phone:group":
        return "手机群聊"
    if rk.startswith("phone:dm:"):
        return "手机私聊"
    if rk.startswith("phone:peer:"):
        return "同伴手机私聊"
    return "手机消息"


async def get_unread_sleep_group_floor_seq(
    db: Database,
    character_id: str,
) -> int | None:
    """Return read floor seq in `phone:group` when `wakeup_pending:phone:group` is active, else None.

    Zero-coupling helper reading `character_read_cursors` and `timeline_messages` directly:
    - Returns `None` when `sleep_gate_enabled` is False (disabled sleep gate never hides group history).
    - Returns `None` if `(character_id, 'wakeup_pending:phone:group')` does not exist.
    - Otherwise returns:
      `max(COALESCE(phone_read:phone:group, 0), COALESCE(MAX(own unrecalled phone:group seq), 0))`.
    """
    if not await is_sleep_gate_enabled(db):
        logger.debug(
            "Skipped unread sleep group floor guard (sleep_gate_enabled=False): character_id=%s",
            character_id,
        )
        return None

    pending_row = await db.fetchone(
        """
        SELECT last_seen_seq
        FROM character_read_cursors
        WHERE character_id = ? AND scope_key = ?
        """,
        (character_id, WAKEUP_PENDING_GROUP_SCOPE_KEY),
    )
    if pending_row is None:
        return None

    read_row = await db.fetchone(
        """
        SELECT last_seen_seq
        FROM character_read_cursors
        WHERE character_id = ? AND scope_key = ?
        """,
        (character_id, PHONE_READ_GROUP_SCOPE_KEY),
    )
    phone_read_seq = (
        int(read_row["last_seen_seq"])
        if (read_row is not None and read_row["last_seen_seq"] is not None)
        else 0
    )

    own_row = await db.fetchone(
        """
        SELECT COALESCE(MAX(seq), 0) AS max_own_seq
        FROM timeline_messages
        WHERE room_key = 'phone:group'
          AND sender_type = 'character'
          AND sender_id = ?
          AND recalled_at IS NULL
        """,
        (character_id,),
    )
    own_seq = (
        int(own_row["max_own_seq"])
        if (own_row is not None and own_row["max_own_seq"] is not None)
        else 0
    )
    return max(0, phone_read_seq, own_seq)

_TIMELINE_SELECT_SQL = """
    SELECT tm.*,
           r.name AS room_name,
           tp.name AS place_name,
           c.name AS sender_name,
           rt.id AS rt_id,
           rt.seq AS rt_seq,
           rt.room_key AS rt_room_key,
           rt.sender_type AS rt_sender_type,
           rt.sender_id AS rt_sender_id,
           rt.visible_char_ids_json AS rt_visible_char_ids_json,
           rt.content AS rt_content,
           rt.attachments_json AS rt_attachments_json,
           rt.recalled_at AS rt_recalled_at,
           rt.created_at AS rt_created_at,
           rc.name AS rt_sender_name
    FROM timeline_messages tm
    LEFT JOIN rooms r ON r.id = tm.room_id
    LEFT JOIN town_places tp ON tp.id = r.place_id
    LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
    LEFT JOIN timeline_messages rt ON rt.id = tm.reply_to_message_id
    LEFT JOIN characters rc ON rt.sender_type = 'character' AND rc.id = rt.sender_id
"""

_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}


def detect_image_magic(data: bytes) -> tuple[str, str] | None:
    """Identify image (mime, ext) strictly from file header magic bytes."""
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png", "png"
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg", "jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    if len(data) >= 6 and data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif", "gif"
    return None


def validate_and_save_upload(
    settings: Settings,
    filename: str,
    content_bytes: bytes,
) -> dict[str, Any]:
    """Strictly validate image magic bytes & size limit, then atomically persist to uploads_dir."""
    if not content_bytes:
        logger.warning("Rejected empty image upload: filename=%r", filename)
        raise AppError(
            "ERR_INVALID_IMAGE",
            "图片文件为空",
            status_code=400,
            detail={"filename": filename},
        )

    if len(content_bytes) > settings.upload_max_bytes:
        logger.warning(
            "Rejected oversized image upload: filename=%r bytes=%d max=%d",
            filename,
            len(content_bytes),
            settings.upload_max_bytes,
        )
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片体积超过上限（最大 {settings.upload_max_bytes // (1024 * 1024)} MB）",
            status_code=400,
            detail={
                "filename": filename,
                "bytes": len(content_bytes),
                "max_bytes": settings.upload_max_bytes,
            },
        )

    detected = detect_image_magic(content_bytes)
    if detected is None:
        head_hex = content_bytes[:12].hex()
        logger.warning(
            "Rejected invalid image magic bytes: filename=%r bytes=%d head=%s",
            filename,
            len(content_bytes),
            head_hex,
        )
        raise AppError(
            "ERR_INVALID_IMAGE",
            "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WEBP/GIF）",
            status_code=400,
            detail={"filename": filename},
        )

    mime, ext = detected
    sha256 = hashlib.sha256(content_bytes).hexdigest()
    upload_id = f"img_{secrets.token_urlsafe(12)}"
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = settings.uploads_dir / f"{upload_id}.{ext}"

    atomic_write_bytes(file_path, content_bytes, mode=0o600)

    return {
        "id": upload_id,
        "path": str(file_path),
        "mime": mime,
        "bytes": len(content_bytes),
        "sha256": sha256,
        "filename": filename,
    }


def resolve_upload_file(settings: Settings, upload_id: str) -> tuple[Path, str]:
    """Safely resolve a stored upload_id inside settings.uploads_dir to (path, mime)."""
    if not _SAFE_UPLOAD_ID_RE.fullmatch(upload_id):
        raise AppError(
            "ERR_UPLOAD_NOT_FOUND",
            "无效的图片标识",
            status_code=404,
            detail={"upload_id": upload_id},
        )

    uploads_root = settings.uploads_dir.resolve()
    for ext, mime in _EXT_TO_MIME.items():
        candidate = (uploads_root / f"{upload_id}.{ext}").resolve()
        if candidate.parent == uploads_root and candidate.is_file():
            return candidate, mime

    raise AppError(
        "ERR_UPLOAD_NOT_FOUND",
        "图片附件不存在或已被清理",
        status_code=404,
        detail={"upload_id": upload_id},
    )


def load_attachments_by_ids(settings: Settings, attachment_ids: Iterable[str]) -> list[dict[str, Any]]:
    """Resolve attachment_ids to attachment metadata dicts; fail loudly on any missing file."""
    attachments: list[dict[str, Any]] = []
    for aid in attachment_ids:
        try:
            path, mime = resolve_upload_file(settings, aid)
            raw = path.read_bytes()
        except AppError:
            logger.error("Failed to resolve image attachment_id=%r", aid)
            raise
        except OSError as exc:
            logger.error("Failed to read image attachment_id=%r: %s", aid, exc)
            raise AppError(
                "ERR_IMAGE_READ_FAILED",
                f"读取图片附件失败：{aid}",
                status_code=500,
                detail={"attachment_id": aid},
            ) from exc

        attachments.append(
            {
                "id": aid,
                "path": str(path),
                "mime": mime,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "filename": path.name,
            }
        )
    return attachments


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return list(raw)
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return list(parsed) if isinstance(parsed, list) else []


def _parse_metadata_json(raw: Any, *, msg_id: Any = None) -> dict[str, Any] | None:
    """Safely deserialize timeline_messages.metadata_json into a dict or None (logs warning on invalid values)."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw) if raw else None
    if not isinstance(raw, str):
        logger.warning(
            "Ignored non-string metadata_json on message_id=%s (type=%s)",
            msg_id,
            type(raw).__name__,
        )
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Ignored malformed metadata_json on message_id=%s: %s",
            msg_id,
            exc,
        )
        return None
    if not isinstance(parsed, dict):
        logger.warning(
            "Ignored non-dict metadata_json on message_id=%s (got %s)",
            msg_id,
            type(parsed).__name__,
        )
        return None
    return parsed if parsed else None


def _make_reply_excerpt(content: Any, max_chars: int = _REPLY_EXCERPT_MAX_CHARS) -> str:
    """Create a deterministic single-line excerpt bounded to ``max_chars``."""
    compact = " ".join(str(content or "").split())
    if not compact:
        return ""
    if max_chars > 0 and len(compact) > max_chars:
        if max_chars == 1:
            return compact[:1]
        return compact[: max_chars - 1].rstrip() + "…"
    return compact


def _resolve_reply_sender_name(
    sender_type: str,
    sender_id: str,
    char_name: str | None,
    user_display_name: str,
) -> str:
    if sender_type == "user":
        return (user_display_name or "").strip() or "你"
    if sender_type == "character":
        return (str(char_name or "").strip()) or str(sender_id or "")
    if sender_type == "system_event":
        return "系统"
    return (str(char_name or "").strip()) or str(sender_id or "")


def _build_reply_to_summary(
    *,
    reply_to_message_id: int | None,
    msg_id: int | None,
    msg_room_key: str | None,
    rt_id: Any,
    rt_seq: Any,
    rt_room_key: Any,
    rt_sender_type: Any,
    rt_sender_id: Any,
    rt_sender_name: Any,
    rt_visible_char_ids_json: Any,
    rt_content: Any,
    rt_attachments_json: Any,
    rt_recalled_at: Any,
    rt_created_at: Any,
    user_display_name: str = "你",
    viewer_character_id: str | None = None,
) -> dict[str, Any] | None:
    """Build the standardized ``reply_to`` summary with strict recall & visibility privacy guards."""
    if reply_to_message_id is None:
        return None

    if rt_id is None:
        # Target row missing/deleted -> safely degrade as recalled with empty excerpt.
        return {
            "id": int(reply_to_message_id),
            "seq": None,
            "sender_type": "",
            "sender_id": "",
            "sender_name": "",
            "excerpt": "",
            "has_attachments": False,
            "attachment_count": 0,
            "recalled": True,
            "created_at": None,
        }

    # Defense-in-depth visibility isolation for character-scoped queries (never leak private quotes).
    if viewer_character_id is not None:
        rt_visible = [str(v) for v in _parse_json_list(rt_visible_char_ids_json) if v]
        cross_room = (
            rt_room_key is not None
            and msg_room_key is not None
            and str(rt_room_key) != str(msg_room_key)
        )
        if viewer_character_id not in rt_visible or cross_room:
            logger.critical(
                "Isolation safeguard blocked reply_to target_id=%s from leaking to character_id=%s "
                "(msg_id=%s msg_room=%s target_room=%s)",
                rt_id,
                viewer_character_id,
                msg_id,
                msg_room_key,
                rt_room_key,
            )
            return None

    recalled = rt_recalled_at is not None
    if recalled:
        # Privacy iron rule: never leak recalled text or attachment metadata.
        excerpt = ""
        att_count = 0
    else:
        excerpt = _make_reply_excerpt(rt_content, _REPLY_EXCERPT_MAX_CHARS)
        att_count = len(_parse_json_list(rt_attachments_json))

    sender_type_str = str(rt_sender_type or "")
    sender_id_str = str(rt_sender_id or "")
    return {
        "id": int(rt_id),
        "seq": int(rt_seq) if rt_seq is not None else None,
        "sender_type": sender_type_str,
        "sender_id": sender_id_str,
        "sender_name": _resolve_reply_sender_name(
            sender_type_str,
            sender_id_str,
            rt_sender_name,
            user_display_name,
        ),
        "excerpt": excerpt,
        "has_attachments": bool(att_count > 0),
        "attachment_count": att_count,
        "recalled": recalled,
        "created_at": rt_created_at,
    }


def _row_to_message(
    row: Any,
    *,
    user_display_name: str = "你",
    viewer_character_id: str | None = None,
) -> dict[str, Any]:
    keys = set(row.keys())
    visible_char_ids = json.loads(row["visible_char_ids_json"] or "[]")
    attachments = json.loads(row["attachments_json"] or "[]")
    raw_reply_id = row["reply_to_message_id"] if "reply_to_message_id" in keys else None
    reply_to_message_id = int(raw_reply_id) if raw_reply_id is not None else None
    raw_metadata_json = row["metadata_json"] if "metadata_json" in keys else None
    metadata = _parse_metadata_json(raw_metadata_json, msg_id=row["id"])

    reply_to: dict[str, Any] | None = None
    if reply_to_message_id is not None and "rt_id" in keys:
        reply_to = _build_reply_to_summary(
            reply_to_message_id=reply_to_message_id,
            msg_id=int(row["id"]),
            msg_room_key=row["room_key"],
            rt_id=row["rt_id"],
            rt_seq=row["rt_seq"],
            rt_room_key=row["rt_room_key"] if "rt_room_key" in keys else None,
            rt_sender_type=row["rt_sender_type"],
            rt_sender_id=row["rt_sender_id"],
            rt_sender_name=row["rt_sender_name"] if "rt_sender_name" in keys else None,
            rt_visible_char_ids_json=(
                row["rt_visible_char_ids_json"] if "rt_visible_char_ids_json" in keys else None
            ),
            rt_content=row["rt_content"],
            rt_attachments_json=row["rt_attachments_json"],
            rt_recalled_at=row["rt_recalled_at"],
            rt_created_at=row["rt_created_at"],
            user_display_name=user_display_name,
            viewer_character_id=viewer_character_id,
        )

    msg: dict[str, Any] = {
        "id": int(row["id"]),
        "seq": int(row["seq"]),
        "channel": row["channel"],
        "room_key": row["room_key"],
        "room_id": row["room_id"],
        "sender_type": row["sender_type"],
        "sender_id": row["sender_id"],
        "visible_char_ids": visible_char_ids,
        "content": row["content"],
        "attachments": attachments,
        "thought_content": row["thought_content"],
        "raw_reasoning": row["raw_reasoning"],
        "audio_asset_id": row["audio_asset_id"],
        "is_proactive": bool(row["is_proactive"]),
        "recalled_at": row["recalled_at"],
        "trace_id": row["trace_id"],
        "reply_to_message_id": reply_to_message_id,
        "reply_to": reply_to,
        "metadata": metadata,
        "created_at": row["created_at"],
    }
    if "room_name" in keys:
        msg["room_name"] = row["room_name"]
    if "place_name" in keys:
        msg["place_name"] = row["place_name"]
    if "sender_name" in keys:
        msg["sender_name"] = row["sender_name"]
    return msg


class TimelineService:
    """Manages unified timeline_messages with strict character visibility isolation."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        # In-memory fallback for character_window_anchors when running on legacy pre-v5 schemas.
        self._fallback_window_anchors: dict[str, int] = {}

    async def _get_window_anchor(self, character_id: str) -> int | None:
        """Read persisted KV-cache window anchor_seq for character_id (fallback to process dict)."""
        try:
            row = await self.db.fetchone(
                "SELECT anchor_seq FROM character_window_anchors WHERE character_id = ?",
                (character_id,),
            )
            if row is not None and row["anchor_seq"] is not None:
                val = int(row["anchor_seq"])
                self._fallback_window_anchors[character_id] = val
                return val
            return None
        except sqlite3.OperationalError as exc:
            logger.debug(
                "character_window_anchors unavailable on read for %s (%s); using process fallback",
                character_id,
                exc,
            )
            return self._fallback_window_anchors.get(character_id)

    async def _set_window_anchor(self, character_id: str, anchor_seq: int) -> None:
        """Persist KV-cache window anchor_seq for character_id (fallback to process dict)."""
        seq_val = int(anchor_seq)
        self._fallback_window_anchors[character_id] = seq_val
        now = utc_now_iso()
        try:
            await self.db.execute_write(
                """
                INSERT INTO character_window_anchors (character_id, anchor_seq, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(character_id) DO UPDATE SET
                  anchor_seq = excluded.anchor_seq,
                  updated_at = excluded.updated_at
                """,
                (character_id, seq_val, now),
            )
        except sqlite3.OperationalError as exc:
            logger.debug(
                "character_window_anchors unavailable on write for %s (%s); stored in process fallback",
                character_id,
                exc,
            )

    async def _clear_window_anchor(self, character_id: str) -> None:
        """Clear stale window anchor when all messages at or after anchor_seq were recalled."""
        self._fallback_window_anchors.pop(character_id, None)
        try:
            await self.db.execute_write(
                "DELETE FROM character_window_anchors WHERE character_id = ?",
                (character_id,),
            )
        except sqlite3.OperationalError:
            pass

    @staticmethod
    def _msg_char_len(msg: dict[str, Any]) -> int:
        return len(str(msg.get("content") or "")) + (8 * len(msg.get("attachments") or []))

    @staticmethod
    def _align_index_to_user_boundary(
        msgs: list[dict[str, Any]],
        start_idx: int,
        character_id: str,
    ) -> int:
        """Align a window cut index strictly to a `sender_type == 'user'` turn boundary.

        Ensures stepped windows never start with `role='assistant'` (self character message).
        """
        n = len(msgs)
        if n == 0:
            return 0
        idx = max(0, min(start_idx, n - 1))
        for i in range(idx, n):
            if msgs[i].get("sender_type") == "user":
                return i
        # Fallback if no user message exists at/after idx: avoid leading self-assistant message.
        for i in range(idx, n):
            if not (msgs[i].get("sender_type") == "character" and msgs[i].get("sender_id") == character_id):
                return i
        # Last resort: scan backward for the latest user turn if any exists.
        for i in range(idx - 1, -1, -1):
            if msgs[i].get("sender_type") == "user":
                return i
        return idx

    @staticmethod
    def _escape_like_query(text: str) -> str:
        return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    async def _load_user_display_name(self, conn: Any | None = None) -> str:
        if conn is not None:
            async with conn.execute(
                "SELECT value_json FROM system_config WHERE key = ?",
                ("user_persona",),
            ) as cur:
                row = await cur.fetchone()
            if row is not None and row["value_json"]:
                try:
                    user_persona = json.loads(row["value_json"])
                except (TypeError, ValueError):
                    user_persona = {"name": "你"}
            else:
                user_persona = {"name": "你"}
        else:
            user_persona = await self.db.get_config("user_persona", {"name": "你"})
        if isinstance(user_persona, dict):
            name = str(user_persona.get("name") or "").strip()
            return name or "你"
        return "你"

    async def append_message(
        self,
        *,
        channel: str,
        room_key: str,
        sender_type: str,
        sender_id: str,
        visible_char_ids: list[str],
        content: str,
        room_id: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        thought_content: str | None = None,
        raw_reasoning: str | None = None,
        audio_asset_id: str | None = None,
        is_proactive: bool = False,
        trace_id: str | None = None,
        reply_to_message_id: int | None = None,
        metadata: dict[str, Any] | None = None,
        bump_epoch_for: Iterable[str] | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Atomically assign next timeline seq and persist a message verbatim.

        When ``reply_to_message_id`` is provided, strictly validates inside the write
        transaction that the referenced message exists, is not recalled, and belongs
        to the exact same ``room_key`` (raising ``ValueError`` otherwise to prevent
        cross-room privacy leaks).

        When ``conn`` is provided, reuses the caller's active write transaction instead
        of opening a nested ``write_transaction()``.
        """
        validated_reply_id: int | None = None
        user_display_name = "你"
        if reply_to_message_id is not None:
            if isinstance(reply_to_message_id, bool):
                logger.warning(
                    "Rejected non-integer reply_to_message_id=%r in room_key=%s",
                    reply_to_message_id,
                    room_key,
                )
                raise ValueError("无效的引用消息 ID")
            try:
                validated_reply_id = int(reply_to_message_id)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Rejected unparseable reply_to_message_id=%r in room_key=%s",
                    reply_to_message_id,
                    room_key,
                )
                raise ValueError("无效的引用消息 ID") from exc
            if validated_reply_id <= 0:
                logger.warning(
                    "Rejected non-positive reply_to_message_id=%s in room_key=%s",
                    validated_reply_id,
                    room_key,
                )
                raise ValueError("无效的引用消息 ID")
            user_display_name = await self._load_user_display_name(conn=conn)

        deduped_visible = _dedupe_preserve_order(visible_char_ids)
        now = utc_now_iso()
        visible_json = json.dumps(deduped_visible, ensure_ascii=False)
        attachments_json = json.dumps(attachments or [], ensure_ascii=False)
        normalized_metadata: dict[str, Any] | None = None
        metadata_json: str | None = None
        if metadata is not None:
            if not isinstance(metadata, dict):
                logger.warning(
                    "Ignored non-dict metadata passed to append_message in room_key=%s (type=%s)",
                    room_key,
                    type(metadata).__name__,
                )
            elif metadata:
                normalized_metadata = dict(metadata)
                metadata_json = json.dumps(normalized_metadata, ensure_ascii=False)

        async def _persist_in_conn(tx_conn: Any) -> tuple[int, int, dict[str, Any] | None]:
            local_reply_summary: dict[str, Any] | None = None
            if validated_reply_id is not None:
                async with tx_conn.execute(
                    """
                    SELECT tm.id, tm.seq, tm.room_key, tm.sender_type, tm.sender_id,
                           tm.visible_char_ids_json, tm.content, tm.attachments_json,
                           tm.recalled_at, tm.created_at,
                           c.name AS sender_name
                    FROM timeline_messages tm
                    LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                    WHERE tm.id = ?
                    """,
                    (validated_reply_id,),
                ) as cur:
                    target_row = await cur.fetchone()

                if target_row is None:
                    logger.warning(
                        "Rejected reply_to_message_id=%s in room_key=%s: target message not found",
                        validated_reply_id,
                        room_key,
                    )
                    raise ValueError(f"被引用的消息不存在：{validated_reply_id}")

                if target_row["recalled_at"] is not None:
                    logger.warning(
                        "Rejected reply_to_message_id=%s in room_key=%s: target message already recalled",
                        validated_reply_id,
                        room_key,
                    )
                    raise ValueError("被引用的消息已撤回，无法引用")

                if str(target_row["room_key"]) != str(room_key):
                    logger.warning(
                        "Blocked cross-room reply quote: target_id=%s target_room=%s current_room=%s",
                        validated_reply_id,
                        target_row["room_key"],
                        room_key,
                    )
                    raise ValueError("不允许跨房间引用消息")

                local_reply_summary = _build_reply_to_summary(
                    reply_to_message_id=validated_reply_id,
                    msg_id=None,
                    msg_room_key=room_key,
                    rt_id=target_row["id"],
                    rt_seq=target_row["seq"],
                    rt_room_key=target_row["room_key"],
                    rt_sender_type=target_row["sender_type"],
                    rt_sender_id=target_row["sender_id"],
                    rt_sender_name=target_row["sender_name"],
                    rt_visible_char_ids_json=target_row["visible_char_ids_json"],
                    rt_content=target_row["content"],
                    rt_attachments_json=target_row["attachments_json"],
                    rt_recalled_at=target_row["recalled_at"],
                    rt_created_at=target_row["created_at"],
                    user_display_name=user_display_name,
                    viewer_character_id=None,
                )

            local_seq = await self.db.next_timeline_seq(tx_conn)
            cursor = await tx_conn.execute(
                """
                INSERT INTO timeline_messages (
                  seq, channel, room_key, room_id, sender_type, sender_id,
                  visible_char_ids_json, content, attachments_json,
                  thought_content, raw_reasoning, audio_asset_id,
                  is_proactive, recalled_at, trace_id, reply_to_message_id,
                  metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    local_seq,
                    channel,
                    room_key,
                    room_id,
                    sender_type,
                    sender_id,
                    visible_json,
                    content,
                    attachments_json,
                    thought_content,
                    raw_reasoning,
                    audio_asset_id,
                    1 if is_proactive else 0,
                    trace_id,
                    validated_reply_id,
                    metadata_json,
                    now,
                ),
            )
            local_msg_id = int(cursor.lastrowid or 0)

            if bump_epoch_for:
                for cid in _dedupe_preserve_order(bump_epoch_for):
                    await tx_conn.execute(
                        """
                        UPDATE character_states
                        SET input_epoch = input_epoch + 1, updated_at = ?
                        WHERE character_id = ?
                        """,
                        (now, cid),
                    )
            return local_msg_id, local_seq, local_reply_summary

        if conn is not None:
            msg_id, seq, reply_to_summary = await _persist_in_conn(conn)
        else:
            async with self.db.write_transaction() as tx_conn:
                msg_id, seq, reply_to_summary = await _persist_in_conn(tx_conn)

        return {
            "id": msg_id,
            "seq": seq,
            "channel": channel,
            "room_key": room_key,
            "room_id": room_id,
            "sender_type": sender_type,
            "sender_id": sender_id,
            "visible_char_ids": deduped_visible,
            "content": content,
            "attachments": attachments or [],
            "thought_content": thought_content,
            "raw_reasoning": raw_reasoning,
            "audio_asset_id": audio_asset_id,
            "is_proactive": is_proactive,
            "recalled_at": None,
            "trace_id": trace_id,
            "reply_to_message_id": validated_reply_id,
            "reply_to": reply_to_summary,
            "metadata": normalized_metadata,
            "created_at": now,
        }

    async def append_message_attachment(
        self,
        message_id: int,
        attachment: dict[str, Any],
    ) -> dict[str, Any]:
        """Atomically append an attachment (deduped by id) to a live message without bumping input_epoch."""
        if not isinstance(attachment, dict):
            raise AppError(
                "ERR_INVALID_ATTACHMENT",
                "附件数据格式无效，必须为对象",
                status_code=400,
            )

        mid = int(message_id)
        att_copy = dict(attachment)
        att_id = str(att_copy.get("id") or "").strip()

        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT id, recalled_at, attachments_json FROM timeline_messages WHERE id = ?",
                (mid,),
            ) as cur:
                row = await cur.fetchone()

            if row is None:
                raise AppError(
                    "ERR_MESSAGE_NOT_FOUND",
                    f"消息不存在：{mid}",
                    status_code=404,
                    detail={"message_id": mid},
                )

            if row["recalled_at"] is not None:
                logger.info(
                    "Skipped append_message_attachment on recalled message_id=%s att_id=%r",
                    mid,
                    att_id,
                )
                raise AppError(
                    "ERR_MESSAGE_RECALLED",
                    f"消息已撤回，无法附加图片：{mid}",
                    status_code=409,
                    detail={"message_id": mid},
                )

            try:
                parsed = json.loads(row["attachments_json"] or "[]")
                existing = parsed if isinstance(parsed, list) else []
            except (TypeError, ValueError):
                logger.warning(
                    "Corrupted attachments_json on message_id=%s; resetting to list before append",
                    mid,
                )
                existing = []

            already_present = bool(
                att_id
                and any(
                    isinstance(item, dict) and str(item.get("id") or "").strip() == att_id
                    for item in existing
                )
            )
            if already_present:
                logger.debug(
                    "Deduplicated existing attachment id=%r on message_id=%s",
                    att_id,
                    mid,
                )
            else:
                existing.append(att_copy)
                await conn.execute(
                    "UPDATE timeline_messages SET attachments_json = ? WHERE id = ?",
                    (json.dumps(existing, ensure_ascii=False), mid),
                )

        updated = await self.get_message(mid)
        if updated is None:
            raise AppError(
                "ERR_MESSAGE_NOT_FOUND",
                f"消息不存在：{mid}",
                status_code=404,
                detail={"message_id": mid},
            )
        return updated

    async def get_message(self, message_id: int) -> dict[str, Any] | None:
        user_display_name = await self._load_user_display_name()
        row = await self.db.fetchone(
            f"""
            {_TIMELINE_SELECT_SQL}
            WHERE tm.id = ?
            """,
            (message_id,),
        )
        return (
            _row_to_message(row, user_display_name=user_display_name)
            if row is not None
            else None
        )

    async def list_messages(
        self,
        *,
        room_key: str | None = None,
        channel: str | None = None,
        character_id: str | None = None,
        before_seq: int | None = None,
        limit: int = 50,
        include_peer_phone: bool = False,
    ) -> list[dict[str, Any]]:
        """List non-recalled messages in chronological seq ASC order, enforcing character visibility."""
        conditions = ["tm.recalled_at IS NULL"]
        params: list[Any] = []

        if not include_peer_phone:
            conditions.append("tm.room_key NOT LIKE 'phone:peer:%'")
        if room_key is not None:
            conditions.append("tm.room_key = ?")
            params.append(room_key)
        if channel is not None:
            conditions.append("tm.channel = ?")
            params.append(channel)
        if before_seq is not None:
            conditions.append("tm.seq < ?")
            params.append(before_seq)
        if character_id is not None:
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
            )
            params.append(character_id)

        where_sql = " AND ".join(conditions)
        safe_limit = max(1, min(int(limit), 500))
        params.append(safe_limit)
        user_display_name = await self._load_user_display_name()

        rows = await self.db.fetchall(
            f"""
            {_TIMELINE_SELECT_SQL}
            WHERE {where_sql}
            ORDER BY tm.seq DESC
            LIMIT ?
            """,
            params,
        )

        messages: list[dict[str, Any]] = []
        for row in reversed(rows):
            msg = _row_to_message(
                row,
                user_display_name=user_display_name,
                viewer_character_id=character_id,
            )
            if character_id is not None and character_id not in msg["visible_char_ids"]:
                logger.critical(
                    "Isolation safeguard filtered out message_id=%s not visible to character_id=%s",
                    msg["id"],
                    character_id,
                )
                continue
            messages.append(msg)
        return messages

    async def get_unread_sleep_group_floor_seq(self, character_id: str) -> int | None:
        """Return the character's `phone:group` read floor if unread sleep group messages are pending."""
        return await get_unread_sleep_group_floor_seq(self.db, character_id)

    async def get_visible_history_for_character(
        self,
        character_id: str,
        *,
        max_turns: int = 24,
        max_chars: int = 18000,
        exclude_backstage: bool = True,
        current_room_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return strictly isolated cross-channel history visible to `character_id` (seq ASC).

        Uses a hysteresis stepped-anchor sliding window (`character_window_anchors`) to keep
        `input[0..k]` byte-stable across pure-append growth in `[soft_min, hard_max]` for
        maximum KV-cache reuse, stepping forward ~20 messages aligned to a `user` turn boundary
        only when exceeding `hard_max` (or `max_chars * 1.25`).

        When `current_room_key != 'phone:group'` and `(character_id, 'wakeup_pending:phone:group')`
        exists, strictly excludes unread sleeping `phone:group` messages (`seq > group_read_floor`)
        so DM and in-person turns never leak unread sleep group chatter.
        """
        base_conditions = [
            "tm.recalled_at IS NULL",
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)",
        ]
        base_params: list[Any] = [character_id]
        if exclude_backstage:
            base_conditions.append("tm.channel != 'backstage'")

        normalized_room_key = str(current_room_key or "").strip()
        unread_group_floor: int | None = None
        if normalized_room_key != "phone:group":
            unread_group_floor = await get_unread_sleep_group_floor_seq(self.db, character_id)
            if unread_group_floor is not None:
                base_conditions.append("NOT (tm.room_key = 'phone:group' AND tm.seq > ?)")
                base_params.append(unread_group_floor)
                excluded_row = await self.db.fetchone(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM timeline_messages tm
                    WHERE tm.recalled_at IS NULL
                      AND tm.room_key = 'phone:group'
                      AND tm.seq > ?
                      AND EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)
                    """,
                    (unread_group_floor, character_id),
                )
                excluded_cnt = int(excluded_row["cnt"]) if excluded_row is not None else 0
                if excluded_cnt > 0:
                    logger.info(
                        "Excluded %d unread sleeping phone:group message(s) (seq > %d) from history "
                        "for character_id=%s (current_room_key=%r)",
                        excluded_cnt,
                        unread_group_floor,
                        character_id,
                        normalized_room_key or None,
                    )
                else:
                    logger.debug(
                        "Active wakeup_pending:phone:group guard (floor=%d) excluded 0 messages "
                        "for character_id=%s (current_room_key=%r)",
                        unread_group_floor,
                        character_id,
                        normalized_room_key or None,
                    )

        # Each turn corresponds to ~2 messages (user + assistant); default max_turns=24 -> 48 msgs.
        target_msgs = max(2, int(max_turns) * 2)
        if target_msgs >= 28:
            soft_min = max(20, target_msgs - 8)
            hard_max = target_msgs + 16
            step_size = 20
        else:
            soft_min = max(2, target_msgs - max(2, target_msgs // 4))
            hard_max = target_msgs + max(4, target_msgs // 2)
            step_size = max(2, hard_max - soft_min)

        hard_max_chars = int(max_chars * 1.25) if max_chars > 0 else 0
        user_display_name = await self._load_user_display_name()

        def _convert_rows_asc(raw_rows: list[Any]) -> list[dict[str, Any]]:
            result: list[dict[str, Any]] = []
            for row in reversed(raw_rows):
                msg = _row_to_message(
                    row,
                    user_display_name=user_display_name,
                    viewer_character_id=character_id,
                )
                if character_id not in msg["visible_char_ids"]:
                    logger.critical(
                        "Hard isolation blocked message_id=%s from leaking to character_id=%s",
                        msg["id"],
                        character_id,
                    )
                    continue
                if (
                    unread_group_floor is not None
                    and msg.get("room_key") == "phone:group"
                    and int(msg.get("seq") or 0) > unread_group_floor
                ):
                    logger.critical(
                        "Unread sleep-group safeguard blocked message_id=%s (seq=%s > floor=%d) "
                        "for character_id=%s (current_room_key=%r)",
                        msg["id"],
                        msg["seq"],
                        unread_group_floor,
                        character_id,
                        normalized_room_key or None,
                    )
                    continue
                result.append(msg)
            return result

        anchor_seq = await self._get_window_anchor(character_id)
        fetch_cap = max(hard_max * 2, 160)
        window: list[dict[str, Any]] = []
        used_anchor = False

        if anchor_seq is not None:
            anchor_conditions = [*base_conditions, "tm.seq >= ?"]
            rows = await self.db.fetchall(
                f"""
                {_TIMELINE_SELECT_SQL}
                WHERE {" AND ".join(anchor_conditions)}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                [*base_params, anchor_seq, fetch_cap],
            )
            window = _convert_rows_asc(rows)
            if window:
                used_anchor = True
            else:
                if unread_group_floor is None:
                    # Anchor became stale (e.g., all messages >= anchor_seq were recalled).
                    logger.info(
                        "Clearing stale history anchor_seq=%d for character_id=%s (no surviving rows)",
                        anchor_seq,
                        character_id,
                    )
                    await self._clear_window_anchor(character_id)
                else:
                    logger.info(
                        "Anchored window empty while wakeup_pending:phone:group guard (floor=%d) active "
                        "for character_id=%s; falling back to unanchored history without clearing anchor_seq=%d",
                        unread_group_floor,
                        character_id,
                        anchor_seq,
                    )
                anchor_seq = None

        if not used_anchor:
            rows = await self.db.fetchall(
                f"""
                {_TIMELINE_SELECT_SQL}
                WHERE {" AND ".join(base_conditions)}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                [*base_params, fetch_cap],
            )
            window = _convert_rows_asc(rows)

        if not window:
            return []

        # If anchored start message itself was recalled and exposed a dangling non-user message,
        # re-align forward to the next user boundary so history never opens with assistant.
        if used_anchor and anchor_seq is not None:
            first_seq = int(window[0]["seq"])
            if first_seq > anchor_seq and window[0].get("sender_type") != "user":
                realigned_idx = self._align_index_to_user_boundary(window, 0, character_id)
                if realigned_idx > 0:
                    window = window[realigned_idx:]
                    new_anchor = int(window[0]["seq"])
                    await self._set_window_anchor(character_id, new_anchor)
                    anchor_seq = new_anchor

        total_chars = sum(self._msg_char_len(m) for m in window)
        count_exceeded = len(window) > hard_max
        chars_exceeded = hard_max_chars > 0 and total_chars > hard_max_chars

        # Pure-append steady state: keep anchor locked & return window unchanged.
        if not count_exceeded and not chars_exceeded:
            # Initialize anchor once history reaches target_msgs (or soft_min) so subsequent
            # turns up to hard_max stay 100% prefix-locked.
            if anchor_seq is None and len(window) >= soft_min:
                init_anchor = int(window[0]["seq"])
                await self._set_window_anchor(character_id, init_anchor)
            return window

        # Window hit hard_max or hard_max_chars -> step forward in one clean jump (~20 msgs),
        # strictly aligned to a `sender_type == 'user'` boundary.
        target_keep = max(soft_min, hard_max - step_size)
        start_idx = 0
        if count_exceeded:
            start_idx = max(step_size, len(window) - target_keep)
            start_idx = min(start_idx, len(window) - 1)

        # Ensure char budget drops back to <= max_chars (giving 25% pure-append runway).
        if max_chars > 0:
            rem_chars = sum(self._msg_char_len(m) for m in window[start_idx:])
            if rem_chars > max_chars:
                # Advance start_idx until remaining chars fit within max_chars (keep >= 1 message).
                while start_idx < len(window) - 1 and rem_chars > max_chars:
                    rem_chars -= self._msg_char_len(window[start_idx])
                    start_idx += 1

        aligned_idx = self._align_index_to_user_boundary(window, start_idx, character_id)
        trimmed = window[aligned_idx:]
        if not trimmed:
            trimmed = window[-1:]

        new_anchor_seq = int(trimmed[0]["seq"])
        await self._set_window_anchor(character_id, new_anchor_seq)
        trimmed_chars = sum(self._msg_char_len(m) for m in trimmed)
        logger.info(
            "History anchor stepped forward for character_id=%s: prev_anchor=%s new_anchor=%d "
            "window=%d->%d chars=%d->%d (soft_min=%d hard_max=%d hard_max_chars=%d)",
            character_id,
            anchor_seq,
            new_anchor_seq,
            len(window),
            len(trimmed),
            total_chars,
            trimmed_chars,
            soft_min,
            hard_max,
            hard_max_chars,
        )
        return trimmed

    async def search_messages(
        self,
        q: str,
        room_key: str | None = None,
        character_id: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Search non-recalled timeline messages by literal substring (newest first)."""
        cleaned_q = str(q or "").strip()
        if not cleaned_q:
            return []

        escaped = self._escape_like_query(cleaned_q)
        conditions = [
            "tm.recalled_at IS NULL",
            "tm.channel != 'backstage'",
            "tm.room_key NOT LIKE 'phone:peer:%'",
            "tm.content LIKE ? ESCAPE '\\'",
        ]
        params: list[Any] = [f"%{escaped}%"]

        if room_key is not None and str(room_key).strip():
            conditions.append("tm.room_key = ?")
            params.append(str(room_key).strip())
        if character_id is not None and str(character_id).strip():
            cid = str(character_id).strip()
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
            )
            params.append(cid)
        else:
            cid = None

        safe_limit = max(1, min(int(limit), 200))
        params.append(safe_limit)
        user_display_name = await self._load_user_display_name()

        rows = await self.db.fetchall(
            f"""
            {_TIMELINE_SELECT_SQL}
            WHERE {" AND ".join(conditions)}
            ORDER BY tm.seq DESC
            LIMIT ?
            """,
            params,
        )

        results: list[dict[str, Any]] = []
        for row in rows:
            msg = _row_to_message(
                row,
                user_display_name=user_display_name,
                viewer_character_id=cid,
            )
            if cid is not None and cid not in msg["visible_char_ids"]:
                logger.critical(
                    "Isolation safeguard filtered search hit message_id=%s for character_id=%s",
                    msg["id"],
                    cid,
                )
                continue
            msg["sender_name"] = _resolve_reply_sender_name(
                msg["sender_type"],
                msg["sender_id"],
                msg.get("sender_name"),
                user_display_name,
            )
            results.append(msg)
        return results

    async def get_phone_channel_summaries(self) -> list[dict[str, Any]]:
        """Return latest non-recalled message summary for each enabled DM (`phone:dm:{id}`) and `phone:group`."""
        char_rows = await self.db.fetchall(
            """
            SELECT id, name, sort_order
            FROM characters
            WHERE enabled = 1
            ORDER BY sort_order ASC, id ASC
            """
        )
        user_display_name = await self._load_user_display_name()
        group_title = f"{BUILTIN_TIDE_TOWN_META.get('name') or '潮汐小镇'}群聊"
        try:
            raw_wid = await self.db.get_config("active_world_id", BUILTIN_TIDE_TOWN_WORLD_ID)
            active_wid = (
                str(raw_wid).strip()
                if isinstance(raw_wid, str) and raw_wid.strip()
                else BUILTIN_TIDE_TOWN_WORLD_ID
            )
            wrow = await self.db.fetchone("SELECT name FROM worlds WHERE id = ?", (active_wid,))
            if wrow is None and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
                wrow = await self.db.fetchone("SELECT name FROM worlds WHERE id = ?", (BUILTIN_TIDE_TOWN_WORLD_ID,))
            if wrow is not None and wrow["name"] and str(wrow["name"]).strip():
                group_title = f"{str(wrow['name']).strip()}群聊"
        except Exception:  # noqa: BLE001
            pass

        channels: list[tuple[str, str, str | None, str]] = [
            (f"phone:dm:{r['id']}", "dm", str(r["id"]), str(r["name"]))
            for r in char_rows
        ]
        if len(char_rows) >= 2:
            channels.append(("phone:group", "group", None, group_title))
        else:
            # Include phone:group if it already has non-recalled messages
            grp_exists = await self.db.fetchone(
                "SELECT 1 FROM timeline_messages WHERE room_key = 'phone:group' AND recalled_at IS NULL LIMIT 1"
            )
            if grp_exists is not None:
                channels.append(("phone:group", "group", None, group_title))

        if not channels:
            return []

        room_keys = [rk for rk, _, _, _ in channels]
        placeholders = ",".join("?" for _ in room_keys)
        latest_rows = await self.db.fetchall(
            f"""
            SELECT tm.id, tm.seq, tm.room_key, tm.channel, tm.sender_type, tm.sender_id,
                   tm.content, tm.attachments_json, tm.metadata_json, tm.created_at,
                   c.name AS sender_name
            FROM timeline_messages tm
            LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
            WHERE tm.id IN (
                SELECT id FROM (
                    SELECT id, ROW_NUMBER() OVER (PARTITION BY room_key ORDER BY seq DESC) AS rn
                    FROM timeline_messages
                    WHERE recalled_at IS NULL AND room_key IN ({placeholders})
                ) WHERE rn = 1
            )
            """,
            room_keys,
        )
        by_room_key = {str(r["room_key"]): r for r in latest_rows}

        summaries: list[dict[str, Any]] = []
        for rk, ch_type, cid, title in channels:
            row = by_room_key.get(rk)
            if row is None:
                summaries.append(
                    {
                        "room_key": rk,
                        "channel_type": ch_type,
                        "character_id": cid,
                        "title": title,
                        "has_messages": False,
                        "message_id": None,
                        "seq": None,
                        "sender_type": None,
                        "sender_id": None,
                        "sender_name": None,
                        "content": "",
                        "excerpt": "",
                        "metadata": None,
                        "created_at": None,
                    }
                )
                continue

            raw_content = str(row["content"] or "")
            att_count = len(_parse_json_list(row["attachments_json"]))
            row_keys = set(row.keys())
            msg_metadata = _parse_metadata_json(
                row["metadata_json"] if "metadata_json" in row_keys else None,
                msg_id=row["id"],
            )
            excerpt = _make_reply_excerpt(raw_content, 80)
            if not excerpt and att_count > 0:
                excerpt = "[图片]"
            elif not excerpt and isinstance(msg_metadata, dict) and isinstance(msg_metadata.get("tv_share"), dict):
                share_title = str(msg_metadata["tv_share"].get("title") or "").strip()
                excerpt = f"[视频分享] {share_title}" if share_title else "[视频分享]"
            sender_type = str(row["sender_type"] or "")
            sender_id = str(row["sender_id"] or "")
            sender_name = _resolve_reply_sender_name(
                sender_type,
                sender_id,
                row["sender_name"],
                user_display_name,
            )
            summaries.append(
                {
                    "room_key": rk,
                    "channel_type": ch_type,
                    "character_id": cid,
                    "title": title,
                    "has_messages": True,
                    "message_id": int(row["id"]),
                    "seq": int(row["seq"]),
                    "sender_type": sender_type,
                    "sender_id": sender_id,
                    "sender_name": sender_name,
                    "content": raw_content,
                    "excerpt": excerpt,
                    "metadata": msg_metadata,
                    "created_at": row["created_at"],
                }
            )
        return summaries

    async def toggle_bookmark(
        self,
        message_id: int,
        note: str = "",
        *,
        bookmarked: bool | None = None,
    ) -> dict[str, Any]:
        """Toggle (or idempotently set/unset via `bookmarked=True/False`) a message bookmark."""
        mid = int(message_id)
        msg_row = await self.db.fetchone(
            "SELECT id, recalled_at, room_key FROM timeline_messages WHERE id = ?",
            (mid,),
        )
        if msg_row is None:
            raise AppError(
                "ERR_MESSAGE_NOT_FOUND",
                f"消息不存在：{mid}",
                status_code=404,
                detail={"message_id": mid},
            )
        if str(msg_row["room_key"] or "").startswith("phone:peer:"):
            logger.info("Rejected toggle_bookmark on peer phone message_id=%s room_key=%s", mid, msg_row["room_key"])
            raise AppError(
                "ERR_BOOKMARK_FORBIDDEN",
                "同伴私聊消息不支持收藏",
                status_code=400,
                detail={"message_id": mid},
            )

        clean_note = str(note or "")[:500]
        now = utc_now_iso()

        try:
            async with self.db.write_transaction() as conn:
                async with conn.execute(
                    "SELECT id, message_id, note, created_at FROM message_bookmarks WHERE message_id = ?",
                    (mid,),
                ) as cur:
                    existing = await cur.fetchone()

                should_bookmark = (existing is None) if bookmarked is None else bool(bookmarked)
                if should_bookmark:
                    if msg_row["recalled_at"] is not None:
                        raise AppError(
                            "ERR_MESSAGE_RECALLED",
                            f"消息已撤回，无法收藏：{mid}",
                            status_code=409,
                            detail={"message_id": mid},
                        )
                    if existing is None:
                        cur_ins = await conn.execute(
                            """
                            INSERT INTO message_bookmarks (message_id, note, created_at)
                            VALUES (?, ?, ?)
                            """,
                            (mid, clean_note, now),
                        )
                        bm_id = int(cur_ins.lastrowid or 0)
                        created_at = now
                    else:
                        bm_id = int(existing["id"])
                        created_at = str(existing["created_at"])
                        await conn.execute(
                            "UPDATE message_bookmarks SET note = ? WHERE message_id = ?",
                            (clean_note, mid),
                        )
                    return {
                        "bookmarked": True,
                        "message_id": mid,
                        "bookmark": {
                            "id": bm_id,
                            "message_id": mid,
                            "note": clean_note,
                            "created_at": created_at,
                        },
                    }
                else:
                    if existing is not None:
                        await conn.execute(
                            "DELETE FROM message_bookmarks WHERE message_id = ?",
                            (mid,),
                        )
                    return {
                        "bookmarked": False,
                        "message_id": mid,
                        "bookmark": None,
                    }
        except sqlite3.OperationalError as exc:
            logger.warning("message_bookmarks table unavailable for toggle_bookmark(%s): %s", mid, exc)
            raise AppError(
                "ERR_BOOKMARK_UNAVAILABLE",
                "收藏表尚未初始化（请先完成数据库迁移）",
                status_code=503,
            ) from exc

    async def list_bookmarks(
        self,
        *,
        character_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List bookmarked non-recalled timeline messages joined with room and sender metadata."""
        conditions = ["tm.recalled_at IS NULL", "tm.room_key NOT LIKE 'phone:peer:%'"]
        params: list[Any] = []
        if character_id is not None and str(character_id).strip():
            cid = str(character_id).strip()
            conditions.append(
                "(tm.sender_id = ? OR EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?))"
            )
            params.extend([cid, cid])

        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, int(offset))
        params.extend([safe_limit, safe_offset])
        user_display_name = await self._load_user_display_name()

        try:
            rows = await self.db.fetchall(
                f"""
                SELECT mb.id AS bookmark_id,
                       mb.message_id AS bm_message_id,
                       mb.note AS bookmark_note,
                       mb.created_at AS bookmarked_at,
                       tm.id, tm.seq, tm.channel, tm.room_key, tm.room_id,
                       tm.sender_type, tm.sender_id, tm.visible_char_ids_json,
                       tm.content, tm.attachments_json, tm.metadata_json, tm.created_at,
                       r.name AS room_name,
                       tp.name AS place_name,
                       c.name AS sender_name
                FROM message_bookmarks mb
                JOIN timeline_messages tm ON tm.id = mb.message_id
                LEFT JOIN rooms r ON r.id = tm.room_id
                LEFT JOIN town_places tp ON tp.id = r.place_id
                LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                WHERE {" AND ".join(conditions)}
                ORDER BY mb.created_at DESC, mb.id DESC
                LIMIT ? OFFSET ?
                """,
                params,
            )
        except sqlite3.OperationalError as exc:
            logger.debug("message_bookmarks table unavailable for list_bookmarks: %s", exc)
            return []

        items: list[dict[str, Any]] = []
        for row in rows:
            sender_type = str(row["sender_type"] or "")
            sender_id = str(row["sender_id"] or "")
            row_keys = set(row.keys())
            bm_metadata = _parse_metadata_json(
                row["metadata_json"] if "metadata_json" in row_keys else None,
                msg_id=row["bm_message_id"],
            )
            items.append(
                {
                    "id": int(row["bookmark_id"]),
                    "bookmark_id": int(row["bookmark_id"]),
                    "message_id": int(row["bm_message_id"]),
                    "note": str(row["bookmark_note"] or ""),
                    "bookmarked_at": row["bookmarked_at"],
                    "seq": int(row["seq"]),
                    "channel": str(row["channel"] or ""),
                    "room_key": str(row["room_key"] or ""),
                    "room_id": row["room_id"],
                    "room_name": row["room_name"],
                    "place_name": row["place_name"],
                    "sender_type": sender_type,
                    "sender_id": sender_id,
                    "sender_name": _resolve_reply_sender_name(
                        sender_type,
                        sender_id,
                        row["sender_name"],
                        user_display_name,
                    ),
                    "visible_char_ids": _parse_json_list(row["visible_char_ids_json"]),
                    "content": str(row["content"] or ""),
                    "attachments": _parse_json_list(row["attachments_json"]),
                    "metadata": bm_metadata,
                    "created_at": row["created_at"],
                }
            )
        return items

    async def recall_message(
        self,
        message_id: int,
        *,
        recall_pair: bool = True,
    ) -> dict[str, Any]:
        """Soft-recall a message (and optionally its following AI reply pair) and bump input_epoch."""
        now = utc_now_iso()

        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT * FROM timeline_messages WHERE id = ?",
                (message_id,),
            ) as cur:
                target = await cur.fetchone()

            if target is None:
                raise AppError(
                    "ERR_MESSAGE_NOT_FOUND",
                    f"消息不存在：{message_id}",
                    status_code=404,
                    detail={"message_id": message_id},
                )

            if target["recalled_at"] is not None:
                return {
                    "room_key": target["room_key"],
                    "recalled_ids": [],
                    "affected_character_ids": [],
                    "recalled_at": target["recalled_at"],
                }

            to_recall_rows = [target]

            if target["sender_type"] == "user" and recall_pair:
                async with conn.execute(
                    """
                    SELECT * FROM timeline_messages
                    WHERE room_key = ? AND seq > ? AND recalled_at IS NULL
                    ORDER BY seq ASC
                    """,
                    (target["room_key"], int(target["seq"])),
                ) as cur:
                    following = await cur.fetchall()

                following_char_rows = []
                for frow in following:
                    if frow["sender_type"] == "user":
                        break
                    if frow["sender_type"] == "character":
                        following_char_rows.append(frow)

                disabled_cids: set[str] = set()
                if following_char_rows:
                    f_cids = sorted(
                        {
                            str(r["sender_id"]).strip()
                            for r in following_char_rows
                            if r["sender_id"]
                        }
                    )
                    if f_cids:
                        ph = ",".join("?" for _ in f_cids)
                        async with conn.execute(
                            f"SELECT id, enabled FROM characters WHERE id IN ({ph})",
                            tuple(f_cids),
                        ) as ccur:
                            crows = await ccur.fetchall()
                        disabled_cids = {
                            str(cr["id"]) for cr in crows if not bool(cr["enabled"])
                        }

                for frow in following_char_rows:
                    fcid = str(frow["sender_id"] or "").strip()
                    if fcid and fcid in disabled_cids:
                        logger.info(
                            "Preserved archived character reply during recall_pair: "
                            "user_message_id=%s skipped_reply_id=%s character_id=%s room_key=%s",
                            message_id,
                            frow["id"],
                            fcid,
                            target["room_key"],
                        )
                        continue
                    to_recall_rows.append(frow)

            recalled_ids: list[int] = []
            affected_chars: set[str] = set()
            for r in to_recall_rows:
                mid = int(r["id"])
                recalled_ids.append(mid)
                await conn.execute(
                    "UPDATE timeline_messages SET recalled_at = ? WHERE id = ?",
                    (now, mid),
                )
                for cid in json.loads(r["visible_char_ids_json"] or "[]"):
                    if cid:
                        affected_chars.add(cid)
                if r["sender_type"] == "character" and r["sender_id"]:
                    affected_chars.add(r["sender_id"])

            if recalled_ids:
                placeholders = ",".join("?" for _ in recalled_ids)
                await conn.execute(
                    f"UPDATE generated_images SET message_id = NULL WHERE message_id IN ({placeholders})",
                    tuple(recalled_ids),
                )

            if affected_chars:
                sorted_affected = sorted(affected_chars)
                ph_a = ",".join("?" for _ in sorted_affected)
                async with conn.execute(
                    f"SELECT id FROM characters WHERE id IN ({ph_a}) AND enabled = 0",
                    tuple(sorted_affected),
                ) as dcur:
                    disabled_affected = {str(dr["id"]) for dr in await dcur.fetchall()}
                affected_chars.difference_update(disabled_affected)

            for cid in sorted(affected_chars):
                await conn.execute(
                    """
                    UPDATE character_states
                    SET input_epoch = input_epoch + 1, updated_at = ?
                    WHERE character_id = ?
                    """,
                    (now, cid),
                )

        logger.info(
            "Recalled timeline messages %s; bumped input_epoch for characters %s",
            recalled_ids,
            sorted(affected_chars),
        )
        return {
            "room_key": target["room_key"],
            "recalled_ids": recalled_ids,
            "affected_character_ids": sorted(affected_chars),
            "recalled_at": now,
        }

    async def bump_input_epoch(self, character_ids: Iterable[str]) -> None:
        """Atomically increment character_states.input_epoch for the given characters."""
        targets = _dedupe_preserve_order(character_ids)
        if not targets:
            return
        now = utc_now_iso()
        async with self.db.write_transaction() as conn:
            for cid in targets:
                await conn.execute(
                    """
                    UPDATE character_states
                    SET input_epoch = input_epoch + 1, updated_at = ?
                    WHERE character_id = ?
                    """,
                    (now, cid),
                )

    async def update_read_cursor(
        self,
        character_id: str,
        scope_key: str,
        last_seen_seq: int,
        *,
        spoke: bool = False,
    ) -> None:
        now = utc_now_iso()
        last_spoke_at = now if spoke else None
        await self.db.execute_write(
            """
            INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(character_id, scope_key) DO UPDATE SET
              last_seen_seq = MAX(character_read_cursors.last_seen_seq, excluded.last_seen_seq),
              last_spoke_at = COALESCE(excluded.last_spoke_at, character_read_cursors.last_spoke_at)
            """,
            (character_id, scope_key, last_seen_seq, last_spoke_at),
        )
