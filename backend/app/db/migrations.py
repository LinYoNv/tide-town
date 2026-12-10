from __future__ import annotations

import json
import logging
import re
import secrets as py_secrets
from typing import Any

from app.db.database import Database, utc_now_iso

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 10

BUILTIN_TIDE_TOWN_WORLD_ID = "tide_town"
BUILTIN_TIDE_TOWN_META: dict[str, Any] = {
    "id": BUILTIN_TIDE_TOWN_WORLD_ID,
    "name": "潮汐小镇",
    "badge_char": "潮",
    "subtitle": "温暖透明的陪伴空间",
    "genre_style": "slice_of_life",
    "theme_key": "warm_paper",
    "default_spawn_room_id": "home_living",
    "user_bedroom_room_id": "home_my_bedroom",
    "home_place_id": "home",
    "is_builtin": 1,
    "sort_order": 0,
}

_BASEMENT_FLOOR_RE = re.compile(r"^b\d+f?$", re.IGNORECASE)

SCHEMA_SQL = """
-- 0. 迁移版本表
CREATE TABLE IF NOT EXISTS schema_migrations (
  version     INTEGER PRIMARY KEY,
  applied_at  TEXT NOT NULL
);

-- 1. 系统配置
CREATE TABLE IF NOT EXISTS system_config (
  key         TEXT PRIMARY KEY,
  value_json  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);

-- 2. 模型供应商
CREATE TABLE IF NOT EXISTS providers (
  id                  TEXT PRIMARY KEY,
  name                TEXT NOT NULL,
  protocol            TEXT NOT NULL CHECK (protocol IN ('openai_chat', 'openai_responses', 'gemini_native')),
  base_url            TEXT NOT NULL,
  api_key_enc         TEXT,
  is_aether_tunnel    INTEGER NOT NULL DEFAULT 0,
  extra_headers_json  TEXT NOT NULL DEFAULT '{}',
  models_json         TEXT NOT NULL DEFAULT '[]',
  enabled             INTEGER NOT NULL DEFAULT 1,
  created_at          TEXT NOT NULL,
  updated_at          TEXT NOT NULL
);

-- 2b. 同供应商多 Key 分组表
CREATE TABLE IF NOT EXISTS provider_keys (
  id           TEXT PRIMARY KEY,
  provider_id  TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
  name         TEXT NOT NULL,
  api_key_enc  TEXT,
  models_json  TEXT NOT NULL DEFAULT '[]',
  sort_order   INTEGER NOT NULL DEFAULT 0,
  enabled      INTEGER NOT NULL DEFAULT 1,
  created_at   TEXT NOT NULL,
  updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_provider_keys_provider ON provider_keys(provider_id, sort_order, id);

-- 3. 分用途模型路由
CREATE TABLE IF NOT EXISTS model_routes (
  purpose                   TEXT PRIMARY KEY CHECK (purpose IN (
                              'chat_main', 'utility_default',
                              'air_judge_a', 'air_judge_b',
                              'schedule_planner', 'schedule_revisor',
                              'memory_summarizer', 'embedding', 'rerank',
                              'persona_judge', 'backstage',
                              'chat_image_prompt'
                            )),
  provider_id               TEXT REFERENCES providers(id) ON DELETE SET NULL,
  provider_key_id           TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
  model_id                  TEXT,
  params_json               TEXT NOT NULL DEFAULT '{}',
  updated_at                TEXT NOT NULL,
  fallback_provider_id      TEXT REFERENCES providers(id) ON DELETE SET NULL,
  fallback_provider_key_id  TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
  fallback_model_id         TEXT
);

-- 4. 角色表
CREATE TABLE IF NOT EXISTS characters (
  id                     TEXT PRIMARY KEY,
  name                   TEXT NOT NULL,
  aliases_json           TEXT NOT NULL DEFAULT '[]',
  avatar_url             TEXT,
  ref_image_asset_id     TEXT,
  ref_image_etag         TEXT,
  appearance_tags        TEXT NOT NULL DEFAULT '',
  short_bio              TEXT NOT NULL DEFAULT '',
  persona_text           TEXT NOT NULL,
  default_routine_json   TEXT NOT NULL DEFAULT '{}',
  tts_provider           TEXT NOT NULL DEFAULT 'fish_audio',
  tts_voice_id           TEXT,
  tts_config_json        TEXT NOT NULL DEFAULT '{}',
  sort_order             INTEGER NOT NULL DEFAULT 0,
  enabled                INTEGER NOT NULL DEFAULT 1,
  created_at             TEXT NOT NULL,
  updated_at             TEXT NOT NULL
);

-- 5. 小镇一级地点表
CREATE TABLE IF NOT EXISTS town_places (
  id              TEXT PRIMARY KEY,
  name            TEXT NOT NULL,
  description     TEXT NOT NULL DEFAULT '',
  category        TEXT NOT NULL DEFAULT 'residential',
  map_x           REAL NOT NULL DEFAULT 50.0,
  map_y           REAL NOT NULL DEFAULT 50.0,
  cover_image_url TEXT,
  icon            TEXT,
  sort_order      INTEGER NOT NULL DEFAULT 0,
  enabled         INTEGER NOT NULL DEFAULT 1,
  created_at      TEXT NOT NULL,
  floors_json     TEXT NOT NULL DEFAULT '[]',
  world_id        TEXT NOT NULL DEFAULT 'tide_town',
  cover_prompt    TEXT NOT NULL DEFAULT ''
);

-- 6. 地点内部二级房间表
CREATE TABLE IF NOT EXISTS rooms (
  id                      TEXT PRIMARY KEY,
  place_id                TEXT NOT NULL REFERENCES town_places(id) ON DELETE CASCADE,
  name                    TEXT NOT NULL,
  description             TEXT NOT NULL DEFAULT '',
  room_x                  REAL NOT NULL DEFAULT 50.0,
  room_y                  REAL NOT NULL DEFAULT 50.0,
  bg_image_url            TEXT,
  icon                    TEXT,
  sort_order              INTEGER NOT NULL DEFAULT 0,
  enabled                 INTEGER NOT NULL DEFAULT 1,
  created_at              TEXT NOT NULL,
  floor_id                TEXT NOT NULL DEFAULT '1f',
  room_role               TEXT NOT NULL DEFAULT 'general',
  auto_schedule_excluded  INTEGER NOT NULL DEFAULT 0,
  bg_prompt               TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_rooms_place ON rooms(place_id, sort_order);

-- 7. 角色实时状态表
CREATE TABLE IF NOT EXISTS character_states (
  character_id        TEXT PRIMARY KEY REFERENCES characters(id) ON DELETE CASCADE,
  room_id             TEXT REFERENCES rooms(id) ON DELETE SET NULL,
  activity_text       TEXT NOT NULL DEFAULT '',
  activity_basis      TEXT NOT NULL DEFAULT 'planned' CHECK (activity_basis IN ('planned', 'observed', 'confirmed')),
  energy              INTEGER NOT NULL DEFAULT 80 CHECK (energy BETWEEN 0 AND 100),
  mood_joy            REAL NOT NULL DEFAULT 6.0,
  mood_anger          REAL NOT NULL DEFAULT 6.0,
  mood_sorrow         REAL NOT NULL DEFAULT 6.0,
  mood_fear           REAL NOT NULL DEFAULT 6.0,
  mood_updated_at     TEXT NOT NULL,
  sleep_state         TEXT NOT NULL DEFAULT 'awake' CHECK (sleep_state IN ('awake', 'drowsy', 'asleep')),
  busy_until          TEXT,
  conditions_json     TEXT NOT NULL DEFAULT '[]',
  input_epoch         INTEGER NOT NULL DEFAULT 0,
  current_outfit_json TEXT NOT NULL DEFAULT '{}',
  updated_at          TEXT NOT NULL
);

-- 8. 按小时/15分钟子时段日程槽位表
CREATE TABLE IF NOT EXISTS schedule_slots (
  id                    INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id          TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  local_date            TEXT NOT NULL,
  hour                  INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
  start_minute          INTEGER NOT NULL DEFAULT 0 CHECK (start_minute IN (0, 15, 30, 45)),
  duration_minutes      INTEGER NOT NULL DEFAULT 60 CHECK (duration_minutes IN (15, 30, 45, 60)),
  room_id               TEXT REFERENCES rooms(id) ON DELETE SET NULL,
  activity              TEXT NOT NULL,
  detail_note           TEXT NOT NULL DEFAULT '',
  companion_with_json   TEXT NOT NULL DEFAULT '[]',
  status                TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'in_progress', 'completed', 'modified', 'skipped')),
  execution_receipt     TEXT,
  source                TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen', 'user_interaction', 'peer_interaction', 'manual', 'manual_override', 'fallback')),
  locked_by_user        INTEGER NOT NULL DEFAULT 0,
  updated_at            TEXT NOT NULL,
  CHECK (start_minute + duration_minutes <= 60),
  UNIQUE(character_id, local_date, hour, start_minute)
);

-- 9. 日程修订审计表
CREATE TABLE IF NOT EXISTS schedule_revisions (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  local_date          TEXT NOT NULL,
  hour                INTEGER NOT NULL,
  start_minute        INTEGER NOT NULL DEFAULT 0 CHECK (start_minute IN (0, 15, 30, 45)),
  duration_minutes    INTEGER NOT NULL DEFAULT 60 CHECK (duration_minutes IN (15, 30, 45, 60)),
  before_json         TEXT NOT NULL,
  after_json          TEXT NOT NULL,
  reason              TEXT NOT NULL,
  trigger_type        TEXT NOT NULL CHECK (trigger_type IN ('user_interaction', 'peer_interaction', 'manual', 'daily_regen')),
  trigger_message_id  INTEGER,
  trace_id            TEXT,
  created_at          TEXT NOT NULL,
  CHECK (start_minute + duration_minutes <= 60)
);
CREATE INDEX IF NOT EXISTS idx_sched_rev_char_date ON schedule_revisions(character_id, local_date, created_at);

-- 10. TTS 音频资产与内容哈希去重表
CREATE TABLE IF NOT EXISTS audio_assets (
  id                  TEXT PRIMARY KEY,
  content_hash        TEXT NOT NULL UNIQUE,
  character_id        TEXT REFERENCES characters(id) ON DELETE SET NULL,
  provider            TEXT NOT NULL,
  model_id            TEXT NOT NULL,
  voice_id            TEXT,
  format              TEXT NOT NULL,
  file_path           TEXT NOT NULL,
  byte_size           INTEGER NOT NULL,
  duration_ms         INTEGER,
  created_at          TEXT NOT NULL
);

-- 11. 统一时间线消息表
CREATE TABLE IF NOT EXISTS timeline_messages (
  id                     INTEGER PRIMARY KEY AUTOINCREMENT,
  seq                    INTEGER NOT NULL UNIQUE,
  channel                TEXT NOT NULL CHECK (channel IN ('in_person', 'phone', 'backstage')),
  room_key               TEXT NOT NULL,
  room_id                TEXT REFERENCES rooms(id) ON DELETE SET NULL,
  sender_type            TEXT NOT NULL CHECK (sender_type IN ('user', 'character', 'system_event')),
  sender_id              TEXT NOT NULL,
  visible_char_ids_json  TEXT NOT NULL DEFAULT '[]',
  content                TEXT NOT NULL,
  attachments_json       TEXT NOT NULL DEFAULT '[]',
  reply_to_message_id    INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL,
  thought_content        TEXT,
  raw_reasoning          TEXT,
  audio_asset_id         TEXT REFERENCES audio_assets(id) ON DELETE SET NULL,
  is_proactive           INTEGER NOT NULL DEFAULT 0,
  recalled_at            TEXT,
  trace_id               TEXT,
  created_at             TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_timeline_seq ON timeline_messages(seq DESC);
CREATE INDEX IF NOT EXISTS idx_timeline_room_seq ON timeline_messages(room_key, seq DESC);
CREATE INDEX IF NOT EXISTS idx_timeline_room_recalled_seq ON timeline_messages(room_key, recalled_at, seq DESC);
CREATE INDEX IF NOT EXISTS idx_timeline_channel ON timeline_messages(channel, seq DESC);

-- 12. 角色已读游标表
CREATE TABLE IF NOT EXISTS character_read_cursors (
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  scope_key           TEXT NOT NULL,
  last_seen_seq       INTEGER NOT NULL DEFAULT 0,
  last_spoke_at       TEXT,
  PRIMARY KEY (character_id, scope_key)
);

-- 13. 世界书词条表
CREATE TABLE IF NOT EXISTS worldbook_entries (
  id                  TEXT PRIMARY KEY,
  name                TEXT NOT NULL,
  content             TEXT NOT NULL,
  enabled             INTEGER NOT NULL DEFAULT 1,
  trigger_mode        TEXT NOT NULL DEFAULT 'keyword' CHECK (trigger_mode IN ('constant', 'keyword', 'regex')),
  keywords_json       TEXT NOT NULL DEFAULT '[]',
  secondary_keys_json TEXT NOT NULL DEFAULT '[]',
  secondary_logic     TEXT NOT NULL DEFAULT 'and_any' CHECK (secondary_logic IN ('and_any', 'and_all', 'not_any')),
  scan_depth          INTEGER NOT NULL DEFAULT 6,
  insertion_slot      TEXT NOT NULL DEFAULT 'dynamic_tail' CHECK (insertion_slot IN ('static_prefix', 'dynamic_tail')),
  priority            INTEGER NOT NULL DEFAULT 100,
  scope_character_id  TEXT REFERENCES characters(id) ON DELETE CASCADE,
  scope_place_id      TEXT REFERENCES town_places(id) ON DELETE CASCADE,
  scope_room_id       TEXT REFERENCES rooms(id) ON DELETE CASCADE,
  updated_at          TEXT NOT NULL,
  scope_world_id      TEXT DEFAULT NULL
);

-- 14. 角色专属核心人物卡表
CREATE TABLE IF NOT EXISTS character_core_cards (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  label               TEXT NOT NULL,
  kind                TEXT NOT NULL CHECK (kind IN ('address', 'profile', 'boundary', 'relationship', 'promise', 'rule')),
  content             TEXT NOT NULL,
  priority            INTEGER NOT NULL DEFAULT 50 CHECK (priority BETWEEN 0 AND 100),
  enabled             INTEGER NOT NULL DEFAULT 1,
  updated_by          TEXT NOT NULL DEFAULT 'user' CHECK (updated_by IN ('user', 'auto_accepted', 'curator')),
  updated_at          TEXT NOT NULL,
  UNIQUE(character_id, label)
);
CREATE INDEX IF NOT EXISTS idx_core_cards_char_enabled ON character_core_cards(character_id, enabled, priority DESC);

-- 15. 长期记忆主表
CREATE TABLE IF NOT EXISTS memories (
  id                   INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id         TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  tier                 TEXT NOT NULL CHECK (tier IN ('pinned', 'atom', 'episodic', 'self_experience', 'diary')),
  atom_type            TEXT NOT NULL DEFAULT 'unknown' CHECK (atom_type IN ('planned', 'episodic', 'preference', 'relational', 'factual', 'unknown')),
  durability           TEXT NOT NULL DEFAULT 'normal' CHECK (durability IN ('ephemeral', 'short', 'normal', 'durable', 'pinned')),
  imprint_level        TEXT NOT NULL DEFAULT 'normal' CHECK (imprint_level IN ('normal', 'important', 'imprint')),
  diary_date           TEXT,
  subject              TEXT NOT NULL DEFAULT '',
  polarity             TEXT NOT NULL DEFAULT 'affirm' CHECK (polarity IN ('affirm', 'negate')),
  content              TEXT NOT NULL,
  evidence_excerpt     TEXT,
  tokenized_content    TEXT NOT NULL,
  topics_json          TEXT NOT NULL DEFAULT '[]',
  importance           REAL NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0.0 AND 1.0),
  salience             REAL NOT NULL DEFAULT 0.5,
  reinforcement_count  INTEGER NOT NULL DEFAULT 0,
  mention_policy       TEXT NOT NULL DEFAULT 'direct' CHECK (mention_policy IN ('direct', 'soft_echo', 'tone_only', 'avoid_unless_asked')),
  event_time           TEXT,
  valid_from           TEXT,
  valid_to             TEXT,
  superseded_by        INTEGER REFERENCES memories(id) ON DELETE SET NULL,
  mention_feedback_json TEXT NOT NULL DEFAULT '{}',
  source_msg_ids_json  TEXT NOT NULL DEFAULT '[]',
  status               TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'expired', 'archived', 'forgotten')),
  last_accessed_at     TEXT,
  created_at           TEXT NOT NULL,
  updated_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_char_status ON memories(character_id, status, tier);
CREATE INDEX IF NOT EXISTS idx_memories_char_time ON memories(character_id, status, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_diary_unique
  ON memories(character_id, diary_date) WHERE tier = 'diary' AND diary_date IS NOT NULL;

-- 15b. 长期记忆 FTS5 外部内容虚表 + 自动同步触发器
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  tokenized_content,
  content='memories',
  content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS trg_memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, tokenized_content) VALUES (new.id, new.tokenized_content);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, tokenized_content) VALUES ('delete', old.id, old.tokenized_content);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_au AFTER UPDATE OF tokenized_content ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, tokenized_content) VALUES ('delete', old.id, old.tokenized_content);
  INSERT INTO memories_fts(rowid, tokenized_content) VALUES (new.id, new.tokenized_content);
END;

-- 16. 长期记忆向量表
CREATE TABLE IF NOT EXISTS memory_embeddings (
  memory_id           INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  model_id            TEXT NOT NULL,
  dim                 INTEGER NOT NULL,
  vector_blob         BLOB NOT NULL,
  updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_emb_char_model ON memory_embeddings(character_id, model_id, dim);

-- 17. 长期记忆轻量实体图谱边表
CREATE TABLE IF NOT EXISTS memory_graph_edges (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  source_entity       TEXT NOT NULL,
  relation            TEXT NOT NULL,
  target_entity       TEXT NOT NULL,
  memory_id           INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  weight              REAL NOT NULL DEFAULT 1.0,
  created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_graph_char_src ON memory_graph_edges(character_id, source_entity);
CREATE INDEX IF NOT EXISTS idx_graph_char_tgt ON memory_graph_edges(character_id, target_entity);

-- 18. 提示词槽位编排表
CREATE TABLE IF NOT EXISTS prompt_slots (
  id                  TEXT PRIMARY KEY,
  slot_key            TEXT NOT NULL UNIQUE,
  display_name        TEXT NOT NULL,
  section             TEXT NOT NULL CHECK (section IN ('static_prefix', 'history', 'dynamic_tail')),
  sort_order          INTEGER NOT NULL,
  enabled             INTEGER NOT NULL DEFAULT 1,
  template_text       TEXT,
  max_chars           INTEGER,
  updated_at          TEXT NOT NULL
);

-- 19. 两层观测抓包表
CREATE TABLE IF NOT EXISTS llm_call_traces (
  id                  TEXT PRIMARY KEY,
  purpose             TEXT NOT NULL CHECK (purpose IN (
                        'chat_main', 'utility_default',
                        'air_judge_a', 'air_judge_b',
                        'schedule_planner', 'schedule_revisor',
                        'memory_summarizer', 'embedding', 'rerank',
                        'persona_judge', 'backstage',
                        'chat_image_prompt'
                      )),
  character_id        TEXT,
  provider_id         TEXT,
  model_id            TEXT,
  manifest_json       TEXT NOT NULL,
  wire_request_json   TEXT NOT NULL,
  wire_response_meta  TEXT NOT NULL DEFAULT '{}',
  status              TEXT NOT NULL CHECK (status IN ('ok', 'error', 'aborted')),
  created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON llm_call_traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_purpose_created ON llm_call_traces(purpose, created_at DESC);

-- 20. 主动消息机会、质检与交付流水表
CREATE TABLE IF NOT EXISTS proactive_records (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  intent              TEXT NOT NULL,
  dedupe_key          TEXT NOT NULL,
  status              TEXT NOT NULL CHECK (status IN ('pending', 'judged_drop', 'dispatched', 'acked', 'fallback_sent', 'failed')),
  judge_result_json   TEXT,
  message_id          INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL,
  delivery_channel    TEXT,
  fallback_used       INTEGER NOT NULL DEFAULT 0,
  error_text          TEXT,
  created_at          TEXT NOT NULL,
  updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proactive_char_time ON proactive_records(character_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_proactive_dedupe ON proactive_records(dedupe_key, created_at DESC);

-- 21. 认证设备会话表
CREATE TABLE IF NOT EXISTS auth_sessions (
  token_hash          TEXT PRIMARY KEY,
  device_name         TEXT NOT NULL DEFAULT 'web',
  device_type         TEXT NOT NULL DEFAULT 'web' CHECK (device_type IN ('web', 'android_apk')),
  created_at          TEXT NOT NULL,
  expires_at          TEXT NOT NULL,
  last_seen_at        TEXT NOT NULL
);

-- 22. 角色衣橱服饰表（按 character_id 严格硬隔离）
CREATE TABLE IF NOT EXISTS wardrobe_items (
  id                 TEXT PRIMARY KEY,
  character_id       TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  name               TEXT NOT NULL,
  category           TEXT NOT NULL DEFAULT 'outdoor' CHECK (category IN ('outdoor','homewear','sleepwear','formal','special','accessory')),
  description        TEXT NOT NULL,
  visual_tags        TEXT NOT NULL DEFAULT '',
  seasons_json       TEXT NOT NULL DEFAULT '[]',
  weather_tags_json  TEXT NOT NULL DEFAULT '[]',
  image_asset_id     TEXT,
  image_etag         TEXT,
  image_style        TEXT NOT NULL DEFAULT '',
  source             TEXT NOT NULL DEFAULT 'user' CHECK (source IN ('preset','user','gift','ai')),
  source_message_id  INTEGER,
  is_favorite        INTEGER NOT NULL DEFAULT 0,
  wear_count         INTEGER NOT NULL DEFAULT 0,
  last_worn_date     TEXT,
  archived           INTEGER NOT NULL DEFAULT 0,
  created_at         TEXT NOT NULL,
  updated_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wardrobe_items_char_cat
  ON wardrobe_items(character_id, archived, category);

-- 23. 角色换装与每日穿搭日志表
CREATE TABLE IF NOT EXISTS character_outfit_logs (
  id                  TEXT PRIMARY KEY,
  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  local_date          TEXT NOT NULL,
  hour                INTEGER,
  wardrobe_item_id    TEXT REFERENCES wardrobe_items(id) ON DELETE SET NULL,
  outfit_name         TEXT NOT NULL DEFAULT '',
  outfit_description  TEXT NOT NULL,
  visual_tags         TEXT NOT NULL DEFAULT '',
  accessories_text    TEXT NOT NULL DEFAULT '',
  state_note          TEXT NOT NULL DEFAULT '',
  image_asset_id      TEXT,
  source              TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen','manual','chat_change','chat_gift','fallback')),
  locked_by_user      INTEGER NOT NULL DEFAULT 0,
  trigger_message_id  INTEGER,
  created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outfit_logs_char_date
  ON character_outfit_logs(character_id, local_date, created_at DESC);

-- 24. 聊天赠衣模糊归属待确认表（方案 B，刷新不丢）
CREATE TABLE IF NOT EXISTS wardrobe_pending_gifts (
  id                       TEXT PRIMARY KEY,
  room_key                 TEXT NOT NULL,
  trigger_message_id       INTEGER NOT NULL,
  source_upload_id         TEXT,
  image_asset_id           TEXT,
  image_etag               TEXT,
  item_json                TEXT NOT NULL,
  candidate_char_ids_json  TEXT NOT NULL DEFAULT '[]',
  wear_immediately         INTEGER NOT NULL DEFAULT 0,
  status                   TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','claimed','dismissed')),
  created_at               TEXT NOT NULL,
  updated_at               TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wardrobe_pending_room
  ON wardrobe_pending_gifts(room_key, status, created_at DESC);

-- 25. 生图引擎产物记录表
CREATE TABLE IF NOT EXISTS generated_images (
  id              TEXT PRIMARY KEY,
  character_id    TEXT REFERENCES characters(id) ON DELETE SET NULL,
  message_id      INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL,
  kind            TEXT NOT NULL DEFAULT 'unknown',
  backend_type    TEXT NOT NULL,
  model_id        TEXT NOT NULL DEFAULT '',
  prompt          TEXT NOT NULL,
  negative_prompt TEXT NOT NULL DEFAULT '',
  params_json     TEXT NOT NULL DEFAULT '{}',
  file_ext        TEXT NOT NULL DEFAULT 'png',
  mime            TEXT NOT NULL DEFAULT 'image/png',
  byte_size       INTEGER NOT NULL DEFAULT 0,
  etag            TEXT NOT NULL DEFAULT '',
  width           INTEGER,
  height          INTEGER,
  seed            INTEGER,
  pinned          INTEGER NOT NULL DEFAULT 0,
  created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_generated_images_created ON generated_images(created_at DESC);

-- 26. 角色滞后步进滑窗锚点表（KV Cache 稳定前缀）
CREATE TABLE IF NOT EXISTS character_window_anchors (
  character_id        TEXT PRIMARY KEY,
  anchor_seq          INTEGER NOT NULL,
  updated_at          TEXT NOT NULL
);

-- 27. 金句收藏书签表
CREATE TABLE IF NOT EXISTS message_bookmarks (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  message_id          INTEGER NOT NULL UNIQUE REFERENCES timeline_messages(id) ON DELETE CASCADE,
  note                TEXT NOT NULL DEFAULT '',
  created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_message_bookmarks_created ON message_bookmarks(created_at DESC);

-- 28. 多世界观与地图定义表
CREATE TABLE IF NOT EXISTS worlds (
  id                    TEXT PRIMARY KEY,
  name                  TEXT NOT NULL,
  badge_char            TEXT NOT NULL DEFAULT '潮',
  subtitle              TEXT NOT NULL DEFAULT '',
  genre_style           TEXT NOT NULL DEFAULT 'slice_of_life',
  theme_key             TEXT NOT NULL DEFAULT 'warm_paper',
  world_prompt          TEXT NOT NULL DEFAULT '',
  visual_style_prompt   TEXT NOT NULL DEFAULT '',
  map_negative_prompt   TEXT NOT NULL DEFAULT '',
  map_config_json       TEXT NOT NULL DEFAULT '{}',
  default_spawn_room_id TEXT DEFAULT NULL,
  user_bedroom_room_id  TEXT DEFAULT NULL,
  home_place_id         TEXT DEFAULT NULL,
  rules_json            TEXT NOT NULL DEFAULT '{}',
  is_builtin            INTEGER NOT NULL DEFAULT 0,
  sort_order            INTEGER NOT NULL DEFAULT 0,
  created_at            TEXT NOT NULL,
  updated_at            TEXT NOT NULL
);

-- 29. 角色跨世界位置与卧室归属档案表
CREATE TABLE IF NOT EXISTS character_world_profiles (
  character_id          TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
  world_id              TEXT NOT NULL REFERENCES worlds(id) ON DELETE CASCADE,
  room_id               TEXT DEFAULT NULL REFERENCES rooms(id) ON DELETE SET NULL,
  bedroom_room_id       TEXT DEFAULT NULL REFERENCES rooms(id) ON DELETE SET NULL,
  favorite_rooms_json   TEXT NOT NULL DEFAULT '[]',
  updated_at            TEXT NOT NULL,
  PRIMARY KEY (character_id, world_id)
);
CREATE INDEX IF NOT EXISTS idx_char_world_profiles_world ON character_world_profiles(world_id);
"""

DEFAULT_PLACES: list[tuple[str, str, str, str, float, float, str, int]] = [
    ("home", "主角的家", "温暖明亮的两层小镇住宅，窗外能看见树影与斜阳。", "residential", 10.5, 22.0, "home", 1),
    ("cafe", "街角咖啡馆", "转角处的木质门面咖啡馆，空气里飘着烘焙豆与黄油吐司香。", "commercial", 89.5, 21.0, "coffee", 2),
    ("park", "中心公园", "小镇中央环湖绿地，有鹅卵石步道与随风轻响的梧桐树。", "outdoor", 83.5, 52.0, "trees", 3),
    ("bookstore", "小镇书店", "安静的独立书店，二楼有能眺望街景的小露台。", "public", 44.5, 80.0, "book-open", 4),
]

DEFAULT_PLACE_FLOORS: dict[str, list[dict[str, Any]]] = {
    "home": [
        {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
        {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2, "bg_cleared": False},
    ],
    "cafe": [
        {"id": "1f", "name": "一楼 · 咖啡馆", "sort_order": 1, "bg_cleared": False},
    ],
    "park": [
        {"id": "1f", "name": "公园全景", "sort_order": 1, "bg_cleared": False},
    ],
    "bookstore": [
        {"id": "1f", "name": "书店平面图", "sort_order": 1, "bg_cleared": False},
    ],
}

DEFAULT_FALLBACK_FLOORS: list[dict[str, Any]] = [
    {"id": "1f", "name": "一楼", "sort_order": 1, "bg_cleared": False},
]

# room_id -> (expected_place_id, floor_id, room_x, room_y) matching v7 top-down floorplan presets
DEFAULT_ROOM_FLOORPLAN_LAYOUT: dict[str, tuple[str, str, float, float]] = {
    "home_living": ("home", "1f", 27.0, 52.0),
    "home_kitchen": ("home", "1f", 73.0, 30.0),
    "home_bath": ("home", "1f", 73.0, 74.0),
    "home_my_bedroom": ("home", "2f", 34.0, 28.0),
    "home_char_a_bedroom": ("home", "2f", 73.0, 28.0),
    "home_char_b_bedroom": ("home", "2f", 74.0, 70.0),
    "cafe_bar": ("cafe", "1f", 31.0, 54.0),
    "cafe_window": ("cafe", "1f", 71.0, 52.0),
    "park_path": ("park", "1f", 25.0, 50.0),
    "park_lake": ("park", "1f", 73.0, 52.0),
    "bookstore_reading": ("bookstore", "1f", 29.0, 50.0),
    "bookstore_terrace": ("bookstore", "1f", 72.0, 50.0),
}

DEFAULT_ROOMS: list[tuple[str, str, str, str, float, float, str, int]] = [
    ("home_living", "home", "客厅", "摆着柔软布艺沙发、原木茶几与落地窗的公共起居室。", 27.0, 52.0, "sofa", 1),
    ("home_kitchen", "home", "厨房", "开放式小厨房，流理台整洁，常备茶壶与日常食材。", 73.0, 30.0, "utensils", 2),
    ("home_bath", "home", "浴室", "干湿分离的洁净浴室，有暖风与淡淡皂香。", 73.0, 74.0, "bath", 3),
    ("home_my_bedroom", "home", "我的卧室", "属于你自己的独立卧室，书桌靠窗，安静自在。", 34.0, 28.0, "bed", 4),
    ("home_char_a_bedroom", "home", "角色A的卧室", "采光柔和的独立卧室，陈设带着主人细腻的生活气息。", 73.0, 28.0, "bed-double", 5),
    ("home_char_b_bedroom", "home", "角色B的卧室", "靠花园一侧的独立卧室，窗台摆着小物件与绿植。", 74.0, 70.0, "bed-double", 6),
    ("cafe_bar", "cafe", "吧台座位", "靠近意式咖啡机的高脚凳吧台，能听见蒸汽与瓷杯轻碰。", 31.0, 54.0, "cup-soda", 1),
    ("cafe_window", "cafe", "窗边卡座", "临街落地窗旁的木质卡座，阳光会斜斜照在桌面。", 71.0, 52.0, "armchair", 2),
    ("park_lake", "park", "湖边长椅", "面朝湖面的木质长椅，水面常有微风吹皱波纹。", 73.0, 52.0, "waves", 1),
    ("park_path", "park", "树荫步道", "两旁种满梧桐树的林荫小路，适合慢慢散步聊天。", 25.0, 50.0, "footprints", 2),
    ("bookstore_reading", "bookstore", "静读区", "木质书架围起的柔和灯光阅读角，安安静静。", 29.0, 50.0, "book-open", 1),
    ("bookstore_terrace", "bookstore", "二楼露台", "书店二楼的露天小阳台，摆着两把藤椅与小圆桌。", 72.0, 50.0, "sun", 2),
]

DEFAULT_ROOM_ROLES: dict[str, tuple[str, int]] = {
    "home_living": ("living", 0),
    "home_kitchen": ("kitchen", 0),
    "home_bath": ("bath", 0),
    "home_my_bedroom": ("user_bedroom", 0),
    "home_char_a_bedroom": ("char_bedroom", 0),
    "home_char_b_bedroom": ("char_bedroom", 0),
    "cafe_bar": ("public", 0),
    "cafe_window": ("public", 0),
    "park_lake": ("public", 0),
    "park_path": ("public", 0),
    "bookstore_reading": ("public", 0),
    "bookstore_terrace": ("public", 0),
}

DEFAULT_PROMPT_SLOTS: list[tuple[str, str, str, str, int, int, str | None, int | None]] = [
    ("slot_persona", "persona", "角色人格原文", "static_prefix", 10, 1, None, None),
    ("slot_user_persona", "user_persona", "用户自己的人设", "static_prefix", 20, 1, None, 1200),
    ("slot_char_core_card", "char_core_card", "角色专属核心人物卡", "static_prefix", 30, 1, None, 600),
    ("slot_town_world", "town_world", "小镇全局场景", "static_prefix", 40, 1, None, 1200),
    ("slot_wb_static", "wb_static", "常驻世界书", "static_prefix", 50, 1, None, 2500),
    ("slot_custom_text", "custom_text", "自定义提示词块", "static_prefix", 60, 1, "", 1500),
    ("slot_history", "history", "近期统一时间线历史", "history", 70, 1, None, 18000),
    ("slot_live_state", "live_state", "实时场景与日程 (<live_state>)", "dynamic_tail", 80, 1, None, 1500),
    ("slot_wb_dynamic", "wb_dynamic", "动态世界书 (<system_note>)", "dynamic_tail", 90, 1, None, 2500),
    ("slot_memory_briefing", "memory_briefing", "记忆简报与氛围 (<memory_briefing>)", "dynamic_tail", 100, 1, None, 800),
    ("slot_relevant_memories", "relevant_memories", "角色独立长期记忆 (<relevant_memories>)", "dynamic_tail", 110, 1, None, 1800),
    ("slot_current_state_peer", "current_state_peer", "同伴未读动态与时间线 (<current_state>)", "dynamic_tail", 120, 1, None, 1200),
]

DEFAULT_MODEL_PURPOSES: list[str] = [
    "chat_main",
    "utility_default",
    "air_judge_a",
    "air_judge_b",
    "schedule_planner",
    "schedule_revisor",
    "memory_summarizer",
    "embedding",
    "rerank",
    "persona_judge",
    "backstage",
    "chat_image_prompt",
]

DEFAULT_SYSTEM_CONFIG: dict[str, Any] = {
    "active_world_id": BUILTIN_TIDE_TOWN_WORLD_ID,
    "system_timezone": "Asia/Shanghai",
    "user_persona": {"name": "你", "description": ""},
    "town_world_prompt": "",
    "user_room_id": "home_living",
    "history_max_turns": 24,
    "history_max_chars": 18000,
    "vision_recent_turns": 3,
    "phone_debounce_enabled": True,
    "phone_debounce_ms": 1800,
    "aether_filter_english_cot": True,
    "trace_max_rows": 300,
    "trace_max_bytes": 50 * 1024 * 1024,
    "sleep_gate_enabled": False,
    "multi_char_reply_mode": "serial",
    "air_max_bot_chain": 2,
    "air_allow_banter": True,
    "air_followup_mode": "judge",
    "important_dates": [],
    "holiday_overrides": {},
}


def _infer_generated_image_kind_from_attachments(
    asset_id: str,
    attachments_raw: Any,
    *,
    message_id: int,
) -> str:
    """Infer 'chat_selfie' vs 'chat_scene' from timeline_messages.attachments_json."""
    if attachments_raw is None:
        logger.warning(
            "v4 backfill: attachments_json is NULL for generated_image=%s message_id=%s; defaulting to 'chat_scene'",
            asset_id,
            message_id,
        )
        return "chat_scene"

    if isinstance(attachments_raw, str):
        raw_str = attachments_raw.strip()
        if not raw_str:
            return "chat_scene"
        try:
            parsed = json.loads(raw_str)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "v4 backfill: malformed attachments_json for generated_image=%s message_id=%s (%r); defaulting to 'chat_scene'",
                asset_id,
                message_id,
                exc,
            )
            return "chat_scene"
    elif isinstance(attachments_raw, list):
        parsed = attachments_raw
    else:
        logger.warning(
            "v4 backfill: unexpected attachments_json type=%s for generated_image=%s message_id=%s; defaulting to 'chat_scene'",
            type(attachments_raw).__name__,
            asset_id,
            message_id,
        )
        return "chat_scene"

    if not isinstance(parsed, list):
        logger.warning(
            "v4 backfill: attachments_json is not a JSON array for generated_image=%s message_id=%s; defaulting to 'chat_scene'",
            asset_id,
            message_id,
        )
        return "chat_scene"

    for item in parsed:
        if not isinstance(item, dict):
            continue
        item_asset_id = str(item.get("asset_id") or "").strip()
        item_id = str(item.get("id") or "").strip()
        if item_asset_id == asset_id or item_id == asset_id:
            mode = str(item.get("mode") or "").strip().lower()
            return "chat_selfie" if mode == "selfie" else "chat_scene"

    return "chat_scene"


async def _upgrade_v4(conn: Any) -> None:
    """Idempotent v3 -> v4 schema upgrades, indexes, and generated_images.kind backfill."""
    # 1. timeline_messages.reply_to_message_id + index
    async with conn.execute("PRAGMA table_info(timeline_messages)") as cur:
        tm_cols = {str(r["name"]) for r in await cur.fetchall()}
    if "reply_to_message_id" not in tm_cols:
        await conn.execute(
            "ALTER TABLE timeline_messages ADD COLUMN reply_to_message_id INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL"
        )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_timeline_reply_to ON timeline_messages(reply_to_message_id)"
    )

    # 2. characters.ref_image_asset_id, ref_image_etag, appearance_tags
    async with conn.execute("PRAGMA table_info(characters)") as cur:
        char_cols = {str(r["name"]) for r in await cur.fetchall()}
    if "ref_image_asset_id" not in char_cols:
        await conn.execute("ALTER TABLE characters ADD COLUMN ref_image_asset_id TEXT")
    if "ref_image_etag" not in char_cols:
        await conn.execute("ALTER TABLE characters ADD COLUMN ref_image_etag TEXT")
    if "appearance_tags" not in char_cols:
        await conn.execute(
            "ALTER TABLE characters ADD COLUMN appearance_tags TEXT NOT NULL DEFAULT ''"
        )

    # 3. generated_images.kind + gallery/character indexes
    async with conn.execute("PRAGMA table_info(generated_images)") as cur:
        gi_cols = {str(r["name"]) for r in await cur.fetchall()}
    if "kind" not in gi_cols:
        await conn.execute(
            "ALTER TABLE generated_images ADD COLUMN kind TEXT NOT NULL DEFAULT 'unknown'"
        )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_generated_images_kind_created ON generated_images(kind, created_at DESC)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_generated_images_char_created ON generated_images(character_id, created_at DESC)"
    )

    # 4. Idempotent backfill for legacy generated_images rows with kind = 'unknown'
    async with conn.execute(
        """
        SELECT g.id, g.message_id, tm.attachments_json
        FROM generated_images g
        LEFT JOIN timeline_messages tm ON tm.id = g.message_id
        WHERE g.kind = 'unknown'
        """
    ) as cur:
        unknown_rows = await cur.fetchall()

    for img in unknown_rows:
        img_id = str(img["id"])
        msg_id = img["message_id"]
        if msg_id is None:
            inferred_kind = "test"
        else:
            inferred_kind = _infer_generated_image_kind_from_attachments(
                img_id,
                img["attachments_json"],
                message_id=int(msg_id),
            )
        await conn.execute(
            "UPDATE generated_images SET kind = ? WHERE id = ? AND kind = 'unknown'",
            (inferred_kind, img_id),
        )


async def _get_table_ddl(conn: Any, table_name: str) -> str:
    async with conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ) as cur:
        row = await cur.fetchone()
    return str(row["sql"]) if row is not None and row["sql"] else ""


async def _get_index_ddl(conn: Any, index_name: str) -> str:
    async with conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
        (index_name,),
    ) as cur:
        row = await cur.fetchone()
    return str(row["sql"]) if row is not None and row["sql"] else ""


async def _upgrade_v5(conn: Any) -> None:
    """Idempotent v4 -> v5 upgrades: window anchors, bookmarks, timeline index, and expanded CHECK constraints."""
    # 1. Ensure v5 tables & indexes exist on upgraded legacy DBs
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS character_window_anchors (
          character_id        TEXT PRIMARY KEY,
          anchor_seq          INTEGER NOT NULL,
          updated_at          TEXT NOT NULL
        )
        """
    )
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS message_bookmarks (
          id                  INTEGER PRIMARY KEY AUTOINCREMENT,
          message_id          INTEGER NOT NULL UNIQUE REFERENCES timeline_messages(id) ON DELETE CASCADE,
          note                TEXT NOT NULL DEFAULT '',
          created_at          TEXT NOT NULL
        )
        """
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_message_bookmarks_created ON message_bookmarks(created_at DESC)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_timeline_room_recalled_seq ON timeline_messages(room_key, recalled_at, seq DESC)"
    )

    # 2. Expand model_routes.purpose CHECK to allow 'chat_image_prompt' (legacy table rebuild if needed)
    mr_sql = await _get_table_ddl(conn, "model_routes")
    if mr_sql and "check" in mr_sql.lower() and "'chat_image_prompt'" not in mr_sql:
        logger.info("v5 migration: rebuilding model_routes to allow purpose='chat_image_prompt'")
        await conn.execute("DROP TABLE IF EXISTS model_routes__v5_new")
        await conn.execute(
            """
            CREATE TABLE model_routes__v5_new (
              purpose             TEXT PRIMARY KEY CHECK (purpose IN (
                                    'chat_main', 'utility_default',
                                    'air_judge_a', 'air_judge_b',
                                    'schedule_planner', 'schedule_revisor',
                                    'memory_summarizer', 'embedding', 'rerank',
                                    'persona_judge', 'backstage',
                                    'chat_image_prompt'
                                  )),
              provider_id         TEXT REFERENCES providers(id) ON DELETE SET NULL,
              provider_key_id     TEXT REFERENCES provider_keys(id) ON DELETE SET NULL,
              model_id            TEXT,
              params_json         TEXT NOT NULL DEFAULT '{}',
              updated_at          TEXT NOT NULL
            )
            """
        )
        await conn.execute(
            """
            INSERT INTO model_routes__v5_new
              (purpose, provider_id, provider_key_id, model_id, params_json, updated_at)
            SELECT purpose, provider_id, provider_key_id, model_id, params_json, updated_at
            FROM model_routes
            """
        )
        await conn.execute("DROP TABLE model_routes")
        await conn.execute("ALTER TABLE model_routes__v5_new RENAME TO model_routes")

    # 3. Expand schedule_slots.source CHECK to allow 'fallback' (legacy table rebuild if needed)
    ss_sql = await _get_table_ddl(conn, "schedule_slots")
    if ss_sql and "check" in ss_sql.lower() and "'fallback'" not in ss_sql:
        logger.info("v5 migration: rebuilding schedule_slots to allow source='fallback'")
        await conn.execute("DROP TABLE IF EXISTS schedule_slots__v5_new")
        await conn.execute(
            """
            CREATE TABLE schedule_slots__v5_new (
              id                    INTEGER PRIMARY KEY AUTOINCREMENT,
              character_id          TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              local_date            TEXT NOT NULL,
              hour                  INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
              room_id               TEXT REFERENCES rooms(id) ON DELETE SET NULL,
              activity              TEXT NOT NULL,
              detail_note           TEXT NOT NULL DEFAULT '',
              companion_with_json   TEXT NOT NULL DEFAULT '[]',
              status                TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'in_progress', 'completed', 'modified', 'skipped')),
              execution_receipt     TEXT,
              source                TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen', 'user_interaction', 'peer_interaction', 'manual', 'fallback')),
              locked_by_user        INTEGER NOT NULL DEFAULT 0,
              updated_at            TEXT NOT NULL,
              UNIQUE(character_id, local_date, hour)
            )
            """
        )
        await conn.execute(
            """
            INSERT INTO schedule_slots__v5_new
              (id, character_id, local_date, hour, room_id, activity, detail_note,
               companion_with_json, status, execution_receipt, source, locked_by_user, updated_at)
            SELECT id, character_id, local_date, hour, room_id, activity, detail_note,
                   companion_with_json, status, execution_receipt, source, locked_by_user, updated_at
            FROM schedule_slots
            """
        )
        await conn.execute("DROP TABLE schedule_slots")
        await conn.execute("ALTER TABLE schedule_slots__v5_new RENAME TO schedule_slots")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_schedule_char_date ON schedule_slots(character_id, local_date, hour)"
        )

    # 4. Expand llm_call_traces.purpose CHECK to allow 'utility_default' & 'chat_image_prompt'
    lt_sql = await _get_table_ddl(conn, "llm_call_traces")
    if lt_sql and "check" in lt_sql.lower() and (
        "'utility_default'" not in lt_sql or "'chat_image_prompt'" not in lt_sql
    ):
        logger.info("v5 migration: rebuilding llm_call_traces to allow 'utility_default' & 'chat_image_prompt'")
        await conn.execute("DROP TABLE IF EXISTS llm_call_traces__v5_new")
        await conn.execute(
            """
            CREATE TABLE llm_call_traces__v5_new (
              id                  TEXT PRIMARY KEY,
              purpose             TEXT NOT NULL CHECK (purpose IN (
                                    'chat_main', 'utility_default',
                                    'air_judge_a', 'air_judge_b',
                                    'schedule_planner', 'schedule_revisor',
                                    'memory_summarizer', 'embedding', 'rerank',
                                    'persona_judge', 'backstage',
                                    'chat_image_prompt'
                                  )),
              character_id        TEXT,
              provider_id         TEXT,
              model_id            TEXT,
              manifest_json       TEXT NOT NULL,
              wire_request_json   TEXT NOT NULL,
              wire_response_meta  TEXT NOT NULL DEFAULT '{}',
              status              TEXT NOT NULL CHECK (status IN ('ok', 'error', 'aborted')),
              created_at          TEXT NOT NULL
            )
            """
        )
        await conn.execute(
            """
            INSERT INTO llm_call_traces__v5_new
              (id, purpose, character_id, provider_id, model_id,
               manifest_json, wire_request_json, wire_response_meta, status, created_at)
            SELECT id, purpose, character_id, provider_id, model_id,
                   manifest_json, wire_request_json, wire_response_meta, status, created_at
            FROM llm_call_traces
            """
        )
        await conn.execute("DROP TABLE llm_call_traces")
        await conn.execute("ALTER TABLE llm_call_traces__v5_new RENAME TO llm_call_traces")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_traces_created ON llm_call_traces(created_at DESC)"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_traces_purpose_created ON llm_call_traces(purpose, created_at DESC)"
        )


async def _upgrade_v6(conn: Any) -> None:
    """Idempotent v5 -> v6 upgrades: 15-minute sub-hour schedule_slots & schedule_revisions."""
    # 1. Upgrade schedule_slots with start_minute, duration_minutes, <= 60 CHECK, and 4-column UNIQUE
    async with conn.execute("PRAGMA table_info(schedule_slots)") as cur:
        ss_cols = {str(r["name"]) for r in await cur.fetchall()}
    ss_sql = await _get_table_ddl(conn, "schedule_slots")
    ss_sql_norm = " ".join(ss_sql.lower().split())

    needs_ss_rebuild = (
        "start_minute" not in ss_cols
        or "duration_minutes" not in ss_cols
        or "start_minute + duration_minutes <= 60" not in ss_sql_norm
        or "unique(character_id, local_date, hour, start_minute)" not in ss_sql_norm
        or "'fallback'" not in ss_sql
        or "'manual_override'" not in ss_sql
    )
    if needs_ss_rebuild:
        logger.info("v6 migration: rebuilding schedule_slots for 15-minute sub-hour segments")
        await conn.execute("DROP TABLE IF EXISTS schedule_slots__v6_new")
        await conn.execute(
            """
            CREATE TABLE schedule_slots__v6_new (
              id                    INTEGER PRIMARY KEY AUTOINCREMENT,
              character_id          TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              local_date            TEXT NOT NULL,
              hour                  INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
              start_minute          INTEGER NOT NULL DEFAULT 0 CHECK (start_minute IN (0, 15, 30, 45)),
              duration_minutes      INTEGER NOT NULL DEFAULT 60 CHECK (duration_minutes IN (15, 30, 45, 60)),
              room_id               TEXT REFERENCES rooms(id) ON DELETE SET NULL,
              activity              TEXT NOT NULL,
              detail_note           TEXT NOT NULL DEFAULT '',
              companion_with_json   TEXT NOT NULL DEFAULT '[]',
              status                TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'in_progress', 'completed', 'modified', 'skipped')),
              execution_receipt     TEXT,
              source                TEXT NOT NULL DEFAULT 'daily_gen' CHECK (source IN ('daily_gen', 'user_interaction', 'peer_interaction', 'manual', 'manual_override', 'fallback')),
              locked_by_user        INTEGER NOT NULL DEFAULT 0,
              updated_at            TEXT NOT NULL,
              CHECK (start_minute + duration_minutes <= 60),
              UNIQUE(character_id, local_date, hour, start_minute)
            )
            """
        )
        start_expr = "COALESCE(start_minute, 0)" if "start_minute" in ss_cols else "0"
        dur_expr = "COALESCE(duration_minutes, 60)" if "duration_minutes" in ss_cols else "60"
        await conn.execute(
            f"""
            INSERT INTO schedule_slots__v6_new
              (id, character_id, local_date, hour, start_minute, duration_minutes,
               room_id, activity, detail_note, companion_with_json,
               status, execution_receipt, source, locked_by_user, updated_at)
            SELECT id, character_id, local_date, hour, {start_expr}, {dur_expr},
                   room_id, activity, detail_note, companion_with_json,
                   status, execution_receipt, source, locked_by_user, updated_at
            FROM schedule_slots
            """
        )
        await conn.execute("DROP TABLE schedule_slots")
        await conn.execute("ALTER TABLE schedule_slots__v6_new RENAME TO schedule_slots")

    # Ensure idx_schedule_char_date includes start_minute (rebuild index if legacy 3-column index exists)
    idx_sql = await _get_index_ddl(conn, "idx_schedule_char_date")
    if idx_sql and "start_minute" not in idx_sql.lower():
        logger.info("v6 migration: recreating idx_schedule_char_date with start_minute")
        await conn.execute("DROP INDEX IF EXISTS idx_schedule_char_date")
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_schedule_char_date ON schedule_slots(character_id, local_date, hour, start_minute)"
    )

    # 2. Upgrade schedule_revisions with start_minute, duration_minutes, and <= 60 CHECK
    async with conn.execute("PRAGMA table_info(schedule_revisions)") as cur:
        sr_cols = {str(r["name"]) for r in await cur.fetchall()}
    sr_sql = await _get_table_ddl(conn, "schedule_revisions")
    sr_sql_norm = " ".join(sr_sql.lower().split())

    needs_sr_rebuild = (
        "start_minute" not in sr_cols
        or "duration_minutes" not in sr_cols
        or "start_minute + duration_minutes <= 60" not in sr_sql_norm
    )
    if needs_sr_rebuild:
        logger.info("v6 migration: rebuilding schedule_revisions for 15-minute sub-hour audit")
        await conn.execute("DROP TABLE IF EXISTS schedule_revisions__v6_new")
        await conn.execute(
            """
            CREATE TABLE schedule_revisions__v6_new (
              id                  INTEGER PRIMARY KEY AUTOINCREMENT,
              character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
              local_date          TEXT NOT NULL,
              hour                INTEGER NOT NULL,
              start_minute        INTEGER NOT NULL DEFAULT 0 CHECK (start_minute IN (0, 15, 30, 45)),
              duration_minutes    INTEGER NOT NULL DEFAULT 60 CHECK (duration_minutes IN (15, 30, 45, 60)),
              before_json         TEXT NOT NULL,
              after_json          TEXT NOT NULL,
              reason              TEXT NOT NULL,
              trigger_type        TEXT NOT NULL CHECK (trigger_type IN ('user_interaction', 'peer_interaction', 'manual', 'daily_regen')),
              trigger_message_id  INTEGER,
              trace_id            TEXT,
              created_at          TEXT NOT NULL,
              CHECK (start_minute + duration_minutes <= 60)
            )
            """
        )
        sr_start_expr = "COALESCE(start_minute, 0)" if "start_minute" in sr_cols else "0"
        sr_dur_expr = "COALESCE(duration_minutes, 60)" if "duration_minutes" in sr_cols else "60"
        await conn.execute(
            f"""
            INSERT INTO schedule_revisions__v6_new
              (id, character_id, local_date, hour, start_minute, duration_minutes,
               before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at)
            SELECT id, character_id, local_date, hour, {sr_start_expr}, {sr_dur_expr},
                   before_json, after_json, reason, trigger_type, trigger_message_id, trace_id, created_at
            FROM schedule_revisions
            """
        )
        await conn.execute("DROP TABLE schedule_revisions")
        await conn.execute("ALTER TABLE schedule_revisions__v6_new RENAME TO schedule_revisions")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sched_rev_char_date ON schedule_revisions(character_id, local_date, created_at)"
        )


async def _upgrade_v7(conn: Any, *, v7_applied: bool = False) -> None:
    """Idempotent v6 -> v7 upgrades: town_places.floors_json & rooms.floor_id + floorplan default layout."""
    # 1. Add town_places.floors_json without rebuilding table
    async with conn.execute("PRAGMA table_info(town_places)") as cur:
        tp_cols = {str(r["name"]) for r in await cur.fetchall()}
    if "floors_json" not in tp_cols:
        logger.info("v7 migration: adding town_places.floors_json column")
        await conn.execute(
            "ALTER TABLE town_places ADD COLUMN floors_json TEXT NOT NULL DEFAULT '[]'"
        )

    # 2. Add rooms.floor_id without rebuilding table
    async with conn.execute("PRAGMA table_info(rooms)") as cur:
        rm_cols = {str(r["name"]) for r in await cur.fetchall()}
    added_floor_id_col = False
    if "floor_id" not in rm_cols:
        logger.info("v7 migration: adding rooms.floor_id column")
        await conn.execute(
            "ALTER TABLE rooms ADD COLUMN floor_id TEXT NOT NULL DEFAULT '1f'"
        )
        added_floor_id_col = True

    # 3. Backfill empty floors_json on existing places (never overwrite customized floors_json)
    async with conn.execute("SELECT id, floors_json FROM town_places") as cur:
        place_rows = await cur.fetchall()
    for p_row in place_rows:
        pid = str(p_row["id"])
        raw_floors = p_row["floors_json"]
        if raw_floors is None or str(raw_floors).strip() in ("", "[]"):
            default_floors = DEFAULT_PLACE_FLOORS.get(pid, DEFAULT_FALLBACK_FLOORS)
            await conn.execute(
                "UPDATE town_places SET floors_json = ? WHERE id = ?",
                (json.dumps(default_floors, ensure_ascii=False), pid),
            )

    # 4. Ensure no room has NULL/blank floor_id
    await conn.execute(
        "UPDATE rooms SET floor_id = '1f' WHERE floor_id IS NULL OR TRIM(floor_id) = ''"
    )

    # 5. One-time v6 -> v7 default floor_id & floorplan coordinate layout for the 12 built-in room IDs.
    #    Never touches name / description / bg_image_url / custom rooms, and never re-runs after v7 is applied.
    if not v7_applied or added_floor_id_col:
        for rid, (expected_pid, floor_id, rx, ry) in DEFAULT_ROOM_FLOORPLAN_LAYOUT.items():
            await conn.execute(
                """
                UPDATE rooms
                SET floor_id = ?, room_x = ?, room_y = ?
                WHERE id = ? AND place_id = ?
                """,
                (floor_id, rx, ry, rid, expected_pid),
            )


async def _migrate_v7_to_v8(conn: Any) -> None:
    """Idempotent v7 -> v8 upgrade: add optional fallback model columns to model_routes without table rebuild."""
    async with conn.execute("PRAGMA table_info(model_routes)") as cur:
        mr_cols = {str(r["name"]) for r in await cur.fetchall()}

    if "fallback_provider_id" not in mr_cols:
        logger.info("v8 migration: adding model_routes.fallback_provider_id column")
        await conn.execute(
            "ALTER TABLE model_routes ADD COLUMN fallback_provider_id TEXT REFERENCES providers(id) ON DELETE SET NULL"
        )
    if "fallback_provider_key_id" not in mr_cols:
        logger.info("v8 migration: adding model_routes.fallback_provider_key_id column")
        await conn.execute(
            "ALTER TABLE model_routes ADD COLUMN fallback_provider_key_id TEXT REFERENCES provider_keys(id) ON DELETE SET NULL"
        )
    if "fallback_model_id" not in mr_cols:
        logger.info("v8 migration: adding model_routes.fallback_model_id column")
        await conn.execute(
            "ALTER TABLE model_routes ADD COLUMN fallback_model_id TEXT"
        )


async def _migrate_v8_to_v9(conn: Any) -> None:
    """Idempotent v8 -> v9 upgrade: add wardrobe_items.image_style without table rebuild."""
    async with conn.execute("PRAGMA table_info(wardrobe_items)") as cur:
        wi_cols = {str(r["name"]) for r in await cur.fetchall()}

    if "image_style" not in wi_cols:
        logger.info("v9 migration: adding wardrobe_items.image_style column")
        await conn.execute(
            "ALTER TABLE wardrobe_items ADD COLUMN image_style TEXT NOT NULL DEFAULT ''"
        )


def _infer_legacy_room_role(
    room_id: str,
    place_id: str,
    floor_id: str,
    name: str,
) -> tuple[str, int]:
    """Infer semantic (room_role, auto_schedule_excluded) for legacy Tide Town rooms during v9 -> v10."""
    if room_id in DEFAULT_ROOM_ROLES:
        return DEFAULT_ROOM_ROLES[room_id]

    rid_low = (room_id or "").strip().lower()
    fid_low = (floor_id or "").strip().lower()
    name_str = name or ""

    if (
        rid_low == "home_secret_basement"
        or "secret_basement" in rid_low
        or "basement" in rid_low
        or bool(_BASEMENT_FLOOR_RE.fullmatch(fid_low))
        or "地下室" in name_str
        or "密室" in name_str
    ):
        return ("private_excluded", 1)

    if rid_low == "home_my_bedroom" or "我的卧室" in name_str:
        return ("user_bedroom", 0)
    if "bedroom" in rid_low or "卧室" in name_str:
        return ("char_bedroom", 0)
    if rid_low == "home_living":
        return ("living", 0)
    if rid_low == "home_kitchen":
        return ("kitchen", 0)
    if rid_low == "home_bath":
        return ("bath", 0)
    if (place_id or "").strip() != "home":
        return ("public", 0)
    return ("general", 0)


def _is_seeded_flag(raw_value_json: Any) -> bool:
    if raw_value_json is None:
        return False
    if isinstance(raw_value_json, bool):
        return raw_value_json
    if isinstance(raw_value_json, int):
        return raw_value_json == 1
    text = str(raw_value_json).strip()
    if text in ("1", "true", "True"):
        return True
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return False
    return parsed in ("1", 1, True)


async def _migrate_v9_to_v10(conn: Any, now: str, *, v10_applied: bool = False) -> None:
    """Idempotent v9 -> v10 multi-world upgrade: worlds, character_world_profiles, semantic room roles, and backfill."""
    # 1. Ensure v10 tables exist on upgraded legacy DBs
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS worlds (
          id                    TEXT PRIMARY KEY,
          name                  TEXT NOT NULL,
          badge_char            TEXT NOT NULL DEFAULT '潮',
          subtitle              TEXT NOT NULL DEFAULT '',
          genre_style           TEXT NOT NULL DEFAULT 'slice_of_life',
          theme_key             TEXT NOT NULL DEFAULT 'warm_paper',
          world_prompt          TEXT NOT NULL DEFAULT '',
          visual_style_prompt   TEXT NOT NULL DEFAULT '',
          map_negative_prompt   TEXT NOT NULL DEFAULT '',
          map_config_json       TEXT NOT NULL DEFAULT '{}',
          default_spawn_room_id TEXT DEFAULT NULL,
          user_bedroom_room_id  TEXT DEFAULT NULL,
          home_place_id         TEXT DEFAULT NULL,
          rules_json            TEXT NOT NULL DEFAULT '{}',
          is_builtin            INTEGER NOT NULL DEFAULT 0,
          sort_order            INTEGER NOT NULL DEFAULT 0,
          created_at            TEXT NOT NULL,
          updated_at            TEXT NOT NULL
        )
        """
    )
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS character_world_profiles (
          character_id          TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
          world_id              TEXT NOT NULL REFERENCES worlds(id) ON DELETE CASCADE,
          room_id               TEXT DEFAULT NULL REFERENCES rooms(id) ON DELETE SET NULL,
          bedroom_room_id       TEXT DEFAULT NULL REFERENCES rooms(id) ON DELETE SET NULL,
          favorite_rooms_json   TEXT NOT NULL DEFAULT '[]',
          updated_at            TEXT NOT NULL,
          PRIMARY KEY (character_id, world_id)
        )
        """
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_char_world_profiles_world ON character_world_profiles(world_id)"
    )

    # 2. Idempotent ALTER TABLE columns on town_places, rooms, worldbook_entries
    #    (column order strictly matches fresh SCHEMA_SQL for 100% PRAGMA table_info parity)
    async with conn.execute("PRAGMA table_info(town_places)") as cur:
        tp_cols = {str(r["name"]) for r in await cur.fetchall()}
    if "world_id" not in tp_cols:
        logger.info("v10 migration: adding town_places.world_id column")
        await conn.execute(
            "ALTER TABLE town_places ADD COLUMN world_id TEXT NOT NULL DEFAULT 'tide_town'"
        )
    if "cover_prompt" not in tp_cols:
        logger.info("v10 migration: adding town_places.cover_prompt column")
        await conn.execute(
            "ALTER TABLE town_places ADD COLUMN cover_prompt TEXT NOT NULL DEFAULT ''"
        )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_town_places_world_id ON town_places(world_id)"
    )

    async with conn.execute("PRAGMA table_info(rooms)") as cur:
        rm_cols = {str(r["name"]) for r in await cur.fetchall()}
    added_room_role_col = False
    if "room_role" not in rm_cols:
        logger.info("v10 migration: adding rooms.room_role column")
        await conn.execute(
            "ALTER TABLE rooms ADD COLUMN room_role TEXT NOT NULL DEFAULT 'general'"
        )
        added_room_role_col = True
    if "auto_schedule_excluded" not in rm_cols:
        logger.info("v10 migration: adding rooms.auto_schedule_excluded column")
        await conn.execute(
            "ALTER TABLE rooms ADD COLUMN auto_schedule_excluded INTEGER NOT NULL DEFAULT 0"
        )
    if "bg_prompt" not in rm_cols:
        logger.info("v10 migration: adding rooms.bg_prompt column")
        await conn.execute(
            "ALTER TABLE rooms ADD COLUMN bg_prompt TEXT NOT NULL DEFAULT ''"
        )

    async with conn.execute("PRAGMA table_info(worldbook_entries)") as cur:
        wb_cols = {str(r["name"]) for r in await cur.fetchall()}
    if "scope_world_id" not in wb_cols:
        logger.info("v10 migration: adding worldbook_entries.scope_world_id column")
        await conn.execute(
            "ALTER TABLE worldbook_entries ADD COLUMN scope_world_id TEXT DEFAULT NULL"
        )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_worldbook_scope_world ON worldbook_entries(scope_world_id)"
    )

    # 3. Read existing system_config values for lossless Tide Town world row creation
    existing_world_prompt = ""
    async with conn.execute(
        "SELECT value_json FROM system_config WHERE key = 'town_world_prompt'"
    ) as cur:
        wp_row = await cur.fetchone()
    if wp_row is not None and wp_row["value_json"]:
        try:
            parsed_wp = json.loads(wp_row["value_json"])
            if isinstance(parsed_wp, str):
                existing_world_prompt = parsed_wp
        except (TypeError, ValueError):
            logger.warning("v10 migration: malformed town_world_prompt in system_config; defaulting to empty string")

    existing_map_config_json = "{}"
    async with conn.execute(
        "SELECT value_json FROM system_config WHERE key = 'town_map_config'"
    ) as cur:
        mc_row = await cur.fetchone()
    if mc_row is not None and mc_row["value_json"]:
        try:
            parsed_mc = json.loads(mc_row["value_json"])
            if isinstance(parsed_mc, dict):
                existing_map_config_json = json.dumps(parsed_mc, ensure_ascii=False)
        except (TypeError, ValueError):
            logger.warning("v10 migration: malformed town_map_config in system_config; defaulting to '{}'")

    # 4. Insert built-in 'tide_town' world row idempotently
    await conn.execute(
        """
        INSERT OR IGNORE INTO worlds (
          id, name, badge_char, subtitle, genre_style, theme_key,
          world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
          default_spawn_room_id, user_bedroom_room_id, home_place_id,
          rules_json, is_builtin, sort_order, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, '', '', ?, ?, ?, ?, '{}', ?, ?, ?, ?)
        """,
        (
            BUILTIN_TIDE_TOWN_META["id"],
            BUILTIN_TIDE_TOWN_META["name"],
            BUILTIN_TIDE_TOWN_META["badge_char"],
            BUILTIN_TIDE_TOWN_META["subtitle"],
            BUILTIN_TIDE_TOWN_META["genre_style"],
            BUILTIN_TIDE_TOWN_META["theme_key"],
            existing_world_prompt,
            existing_map_config_json,
            BUILTIN_TIDE_TOWN_META["default_spawn_room_id"],
            BUILTIN_TIDE_TOWN_META["user_bedroom_room_id"],
            BUILTIN_TIDE_TOWN_META["home_place_id"],
            BUILTIN_TIDE_TOWN_META["is_builtin"],
            BUILTIN_TIDE_TOWN_META["sort_order"],
            now,
            now,
        ),
    )

    # 5. Backfill town_places.world_id -> 'tide_town' where empty/NULL
    await conn.execute(
        "UPDATE town_places SET world_id = ? WHERE world_id IS NULL OR TRIM(world_id) = ''",
        (BUILTIN_TIDE_TOWN_WORLD_ID,),
    )

    # 6. One-time semantic backfill for rooms.room_role & rooms.auto_schedule_excluded on legacy DBs
    if not v10_applied or added_room_role_col:
        async with conn.execute(
            "SELECT id, place_id, floor_id, name, room_role, auto_schedule_excluded FROM rooms"
        ) as cur:
            existing_rooms = await cur.fetchall()
        for r in existing_rooms:
            rid = str(r["id"])
            pid = str(r["place_id"])
            fid = str(r["floor_id"] or "1f")
            rname = str(r["name"] or "")
            inferred_role, inferred_excluded = _infer_legacy_room_role(rid, pid, fid, rname)
            cur_role = str(r["room_role"] or "general")
            cur_excluded = int(r["auto_schedule_excluded"] or 0)
            if cur_role == "general" and (inferred_role != "general" or inferred_excluded != cur_excluded):
                await conn.execute(
                    "UPDATE rooms SET room_role = ?, auto_schedule_excluded = ? WHERE id = ?",
                    (inferred_role, inferred_excluded, rid),
                )

    # 7. Backfill character_world_profiles for all existing characters (world_id='tide_town')
    async with conn.execute("SELECT id FROM rooms") as cur:
        valid_room_ids = {str(r["id"]) for r in await cur.fetchall()}

    async with conn.execute(
        """
        SELECT c.id AS character_id, c.default_routine_json, cs.room_id
        FROM characters c
        LEFT JOIN character_states cs ON cs.character_id = c.id
        """
    ) as cur:
        char_rows = await cur.fetchall()

    for crow in char_rows:
        char_id = str(crow["character_id"])
        raw_cur_room = crow["room_id"]
        cur_room_id = (
            str(raw_cur_room).strip()
            if isinstance(raw_cur_room, str) and raw_cur_room.strip() in valid_room_ids
            else None
        )
        bedroom_room_id: str | None = None
        favorite_rooms: list[str] = []
        raw_routine = crow["default_routine_json"]
        if isinstance(raw_routine, str) and raw_routine.strip():
            try:
                routine = json.loads(raw_routine)
            except (TypeError, ValueError):
                routine = {}
            if isinstance(routine, dict):
                raw_bed = routine.get("bedroom_room_id")
                if isinstance(raw_bed, str) and raw_bed.strip() in valid_room_ids:
                    bedroom_room_id = raw_bed.strip()
                raw_favs = routine.get("favorite_rooms")
                if isinstance(raw_favs, list):
                    seen_favs: set[str] = set()
                    for item in raw_favs:
                        if isinstance(item, str):
                            clean_fav = item.strip()
                            if clean_fav in valid_room_ids and clean_fav not in seen_favs:
                                seen_favs.add(clean_fav)
                                favorite_rooms.append(clean_fav)

        await conn.execute(
            """
            INSERT OR IGNORE INTO character_world_profiles (
              character_id, world_id, room_id, bedroom_room_id, favorite_rooms_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                char_id,
                BUILTIN_TIDE_TOWN_WORLD_ID,
                cur_room_id,
                bedroom_room_id,
                json.dumps(favorite_rooms, ensure_ascii=False),
                now,
            ),
        )


async def run_migrations(db: Database) -> None:
    """Idempotently initialize all business tables + FTS5 + triggers + v2..v10 upgrades + defaults."""
    now = utc_now_iso()
    async with db._write_lock:
        await db.conn.executescript(SCHEMA_SQL)
        await db.conn.execute("PRAGMA foreign_keys=ON;")

    async with db.write_transaction() as conn:
        async with conn.execute("SELECT 1 FROM schema_migrations WHERE version >= 3 LIMIT 1") as cur:
            v3_applied = (await cur.fetchone()) is not None
        async with conn.execute("SELECT 1 FROM schema_migrations WHERE version >= 7 LIMIT 1") as cur:
            v7_applied = (await cur.fetchone()) is not None
        async with conn.execute("SELECT 1 FROM schema_migrations WHERE version >= 10 LIMIT 1") as cur:
            v10_applied = (await cur.fetchone()) is not None

        # Idempotent v1 -> v2 upgrade: add character_states.current_outfit_json if missing
        async with conn.execute("PRAGMA table_info(character_states)") as cur:
            cs_cols = {str(r["name"]) for r in await cur.fetchall()}
        if "current_outfit_json" not in cs_cols:
            await conn.execute(
                "ALTER TABLE character_states ADD COLUMN current_outfit_json TEXT NOT NULL DEFAULT '{}'"
            )

        # Idempotent v2 -> v3 upgrade: add model_routes.provider_key_id if missing
        async with conn.execute("PRAGMA table_info(model_routes)") as cur:
            mr_cols = {str(r["name"]) for r in await cur.fetchall()}
        if "provider_key_id" not in mr_cols:
            await conn.execute(
                "ALTER TABLE model_routes ADD COLUMN provider_key_id TEXT REFERENCES provider_keys(id) ON DELETE SET NULL"
            )

        # Idempotent v2 -> v3 backfill: ensure legacy providers have a default key group in provider_keys
        if not v3_applied:
            legacy_sql = """
                SELECT p.id, p.api_key_enc, p.models_json, p.created_at, p.updated_at
                FROM providers p
                WHERE NOT EXISTS (
                  SELECT 1 FROM provider_keys pk WHERE pk.provider_id = p.id
                )
            """
        else:
            legacy_sql = """
                SELECT p.id, p.api_key_enc, p.models_json, p.created_at, p.updated_at
                FROM providers p
                WHERE NOT EXISTS (
                  SELECT 1 FROM provider_keys pk WHERE pk.provider_id = p.id
                )
                  AND (p.api_key_enc IS NOT NULL OR (p.models_json IS NOT NULL AND p.models_json != '[]'))
            """

        async with conn.execute(legacy_sql) as cur:
            legacy_providers = await cur.fetchall()

        for prov in legacy_providers:
            prov_id = str(prov["id"])
            candidate_key_id = f"pkey_{prov_id}"
            async with conn.execute(
                "SELECT 1 FROM provider_keys WHERE id = ? LIMIT 1",
                (candidate_key_id,),
            ) as kcur:
                if await kcur.fetchone() is not None:
                    candidate_key_id = f"pkey_{prov_id}_{py_secrets.token_hex(4)}"

            created_ts = prov["created_at"] or now
            updated_ts = prov["updated_at"] or now
            models_raw = prov["models_json"] if prov["models_json"] else "[]"
            await conn.execute(
                """
                INSERT INTO provider_keys
                  (id, provider_id, name, api_key_enc, models_json, sort_order, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, 1, ?, ?)
                """,
                (
                    candidate_key_id,
                    prov_id,
                    "默认分组",
                    prov["api_key_enc"],
                    models_raw,
                    created_ts,
                    updated_ts,
                ),
            )

        # Idempotent v3 -> v4 upgrade: reply_to_message_id, character reference/appearance, generated_images.kind + backfill
        await _upgrade_v4(conn)

        # Idempotent v4 -> v5 upgrade: window anchors, bookmarks, search index, expanded CHECK constraints
        await _upgrade_v5(conn)

        # Idempotent v5 -> v6 upgrade: 15-minute sub-hour schedule_slots & schedule_revisions
        await _upgrade_v6(conn)

        # Idempotent v6 -> v7 upgrade: multi-floor top-down floorplans (town_places.floors_json & rooms.floor_id)
        await _upgrade_v7(conn, v7_applied=v7_applied)

        # Idempotent v7 -> v8 upgrade: optional fallback model columns on model_routes
        await _migrate_v7_to_v8(conn)

        # Idempotent v8 -> v9 upgrade: wardrobe_items.image_style column
        await _migrate_v8_to_v9(conn)

        # Idempotent v9 -> v10 upgrade: multi-world architecture, semantic room roles, profile backfill
        await _migrate_v9_to_v10(conn, now, v10_applied=v10_applied)

        for version in range(1, SCHEMA_VERSION + 1):
            await conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (version, now),
            )

        for key, value in DEFAULT_SYSTEM_CONFIG.items():
            await conn.execute(
                "INSERT OR IGNORE INTO system_config (key, value_json, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), now),
            )

        for purpose in DEFAULT_MODEL_PURPOSES:
            await conn.execute(
                "INSERT OR IGNORE INTO model_routes (purpose, provider_id, provider_key_id, model_id, params_json, updated_at) VALUES (?, NULL, NULL, NULL, '{}', ?)",
                (purpose, now),
            )

        # Anti-resurrection guard: seed default Tide Town 4 places + 12 rooms ONLY on genuine fresh cold start.
        # If legacy DB already has tide_town places, mark seeded='1' immediately so user-deleted defaults never resurrect.
        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = 'builtin_tide_town_seeded'"
        ) as cur:
            seeded_row = await cur.fetchone()
        already_seeded = _is_seeded_flag(seeded_row["value_json"]) if seeded_row is not None else False

        if not already_seeded:
            async with conn.execute(
                "SELECT COUNT(*) AS cnt FROM town_places WHERE world_id = ?",
                (BUILTIN_TIDE_TOWN_WORLD_ID,),
            ) as cur:
                cnt_row = await cur.fetchone()
                existing_tide_places = int(cnt_row["cnt"]) if cnt_row is not None else 0

            if existing_tide_places == 0:
                for pid, name, desc, cat, mx, my, icon, sort_order in DEFAULT_PLACES:
                    default_floors_json = json.dumps(
                        DEFAULT_PLACE_FLOORS.get(pid, DEFAULT_FALLBACK_FLOORS),
                        ensure_ascii=False,
                    )
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO town_places
                          (id, name, description, category, map_x, map_y, icon, sort_order, enabled, created_at, floors_json, world_id, cover_prompt)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, '')
                        """,
                        (
                            pid,
                            name,
                            desc,
                            cat,
                            mx,
                            my,
                            icon,
                            sort_order,
                            now,
                            default_floors_json,
                            BUILTIN_TIDE_TOWN_WORLD_ID,
                        ),
                    )

                for rid, pid, name, desc, rx, ry, icon, sort_order in DEFAULT_ROOMS:
                    layout = DEFAULT_ROOM_FLOORPLAN_LAYOUT.get(rid)
                    default_floor_id = layout[1] if layout is not None else "1f"
                    role, excluded = DEFAULT_ROOM_ROLES.get(rid, ("general", 0))
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO rooms
                          (id, place_id, name, description, room_x, room_y, icon, sort_order, enabled, created_at, floor_id, room_role, auto_schedule_excluded, bg_prompt)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, '')
                        """,
                        (
                            rid,
                            pid,
                            name,
                            desc,
                            rx,
                            ry,
                            icon,
                            sort_order,
                            now,
                            default_floor_id,
                            role,
                            excluded,
                        ),
                    )

            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('builtin_tide_town_seeded', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps("1"), now),
            )

        for sid, skey, dname, section, sorder, enabled, tpl, max_chars in DEFAULT_PROMPT_SLOTS:
            await conn.execute(
                """
                INSERT OR IGNORE INTO prompt_slots
                  (id, slot_key, display_name, section, sort_order, enabled, template_text, max_chars, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, skey, dname, section, sorder, enabled, tpl, max_chars, now),
            )
