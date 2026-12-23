"""Durable character-to-character communication, isolated from user DMs.

A scene uses an explicit pair of actors. Phone conversations do not move either
actor. Each actor is generated separately using only shared scene dialogue and
its own persona/live state. User-facing reports are a separate, optional step.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.config import AppError
from app.db.database import utc_now_iso

logger = logging.getLogger(__name__)
SCENE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS directed_scenes (
 scene_id TEXT PRIMARY KEY,
 world_id TEXT NOT NULL,
 initiator_id TEXT NOT NULL REFERENCES characters(id),
 target_id TEXT NOT NULL REFERENCES characters(id),
 transport TEXT NOT NULL CHECK(transport IN ('phone','in_person','move')),
 status TEXT NOT NULL CHECK(status IN ('running','waiting','completed','failed','cancelled')),
 directive TEXT NOT NULL,
 room_id TEXT REFERENCES rooms(id) ON DELETE SET NULL,
 source_message_id INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL,
 source_room_key TEXT,
 report_policy TEXT NOT NULL DEFAULT 'auto',
 report_status TEXT NOT NULL DEFAULT 'pending',
 report_reason TEXT NOT NULL DEFAULT '',
 report_message_id INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL,
 error TEXT NOT NULL DEFAULT '',
 payload_json TEXT NOT NULL DEFAULT '{}',
 created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL,
 expires_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_directed_scene_source
 ON directed_scenes(source_message_id) WHERE source_message_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_directed_scene_world_time
 ON directed_scenes(world_id, created_at DESC);
"""
_TAGS = re.compile(r'<pc_meta\b[^>]*>[\s\S]*?</pc_meta>|<think\b[^>]*>[\s\S]*?</think>', re.I)
_CANDIDATE = re.compile(r'问|聊|联系|打听|找|告诉|转告|捎|传话|私信|私聊|消息|招呼|说说|说一声|过去|过去陪|叫.*来')


def _object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    from app.world.schedule_service import _extract_json_object
    text = str(raw or '').strip()
    try:
        value = _extract_json_object(text)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    # Fallback: if model answered line-by-line like "角色: xxx"
    for line in text.splitlines():
        line = line.strip().lstrip('-•0123456789. ')
        if not line:
            continue
        m = re.match(r"^([^：:]{1,24})[：:]\s*(.+)$", line)
        if m:
            return {"content": m.group(2).strip(), "continue": False}
    if text and not text.startswith('{') and not text.startswith('['):
        # Plain text reply fallback
        return {"content": text, "continue": False}
    raise AppError('ERR_SCENE_OUTPUT', '角色交流返回了无效的结构化内容', status_code=502)


class DirectedSceneService:
    def __init__(self, *, db: Any, settings: Any, llm_client: Any = None,
                 timeline_service: Any = None, schedule_service: Any = None,
                 rest_gate: Any = None, ws_hub: Any = None, transit_service: Any = None,
                 push_dispatcher: Any = None) -> None:
        self.db, self.settings = db, settings
        self.llm_client, self.timeline_service = llm_client, timeline_service
        self.schedule_service, self.rest_gate = schedule_service, rest_gate
        self.ws_hub, self.transit_service = ws_hub, transit_service
        self.push_dispatcher = push_dispatcher
        self._locks: dict[str, asyncio.Lock] = {}
        self._worker: asyncio.Task | None = None
        self._closed = False

    async def _world(self) -> str:
        return str(await self.db.get_config('active_world_id', 'tide_town'))

    async def _tz(self) -> ZoneInfo:
        try:
            return ZoneInfo(str(await self.db.get_config('system_timezone', 'Asia/Shanghai')))
        except (KeyError, ValueError):
            return ZoneInfo('Asia/Shanghai')

    async def _broadcast(self, name: str, data: dict) -> None:
        if self.ws_hub is not None:
            try:
                result = self.ws_hub.broadcast(name, data)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.warning('Directed scene event delivery failed: %s', name)

    async def _actor(self, cid: str, world: str) -> dict:
        row = await self.db.fetchone('''SELECT c.id,c.name,c.short_bio,c.persona_text,
                    s.room_id,s.sleep_state,s.activity_text,s.input_epoch,
                    r.name AS room_name,p.name AS place_name,p.world_id
                FROM characters c JOIN character_states s ON s.character_id=c.id
                JOIN rooms r ON r.id=s.room_id JOIN town_places p ON p.id=r.place_id
                WHERE c.id=? AND c.enabled=1 AND r.enabled=1 AND p.enabled=1''', (cid,))
        if row is None or row['world_id'] != world:
            raise AppError('ERR_SCENE_CHARACTER', '场景角色不在当前世界的有效地点', status_code=409)
        data = dict(row)
        walk = self.transit_service.get_transit(cid) if self.transit_service else None
        data['walking'] = walk
        return data

    async def _room(self, rid: str, world: str) -> dict:
        row = await self.db.fetchone('''SELECT r.id,r.name,p.world_id FROM rooms r
            JOIN town_places p ON p.id=r.place_id WHERE r.id=? AND r.enabled=1 AND p.enabled=1''', (rid,))
        if row is None or row['world_id'] != world:
            raise AppError('ERR_SCENE_ROOM', '目的地不在当前世界或已停用', status_code=409)
        return dict(row)

    async def _complete(self, *, task: str, system: str, prompt: str,
                        cid: str | None = None, scene_id: str | None = None) -> tuple[dict, str]:
        if self.llm_client is None:
            raise AppError('ERR_SCENE_LLM', '角色交流模型不可用', status_code=503)
        result = await asyncio.wait_for(self.llm_client.complete(
            purpose='utility_default' if task == 'directed_scene_intent' else 'backstage',
            system_prompt=system,
            messages=[{'role': 'user', 'content': prompt}],
            character_id=cid,
            manifest={'source': task, 'scene_id': scene_id},
            params={'temperature': 0.2 if task.endswith('intent') else 0.65, 'timeout_s': 35},
        ), timeout=40)
        return _object(result.content), str(result.trace_id or '')

    async def recognize(self, text: str, *, source_character_ids: list[str],
                        source_room_key: str, cancel_event: asyncio.Event | None = None) -> dict | None:
        """Lexical prefilter is only an optimization; semantic classification decides dispatch."""
        if not _CANDIDATE.search(text) or len(text) > 2000 or not source_character_ids:
            return None
        world = await self._world()
        actors = await self.db.fetchall('''SELECT c.id,c.name,c.aliases_json,s.room_id
            FROM characters c JOIN character_states s ON c.id=s.character_id
            JOIN rooms r ON r.id=s.room_id JOIN town_places p ON p.id=r.place_id
            WHERE c.enabled=1 AND r.enabled=1 AND p.enabled=1 AND p.world_id=?''', (world,))
        if len(actors) < 2:
            return None
        context = await self.db.fetchall('''SELECT sender_type,sender_id,content FROM timeline_messages
            WHERE room_key=? AND recalled_at IS NULL ORDER BY seq DESC LIMIT 6''', (source_room_key,))
        rooms = await self.db.fetchall('''SELECT r.id,r.name FROM rooms r JOIN town_places p ON p.id=r.place_id
            WHERE p.world_id=? AND r.enabled=1 AND p.enabled=1''', (world,))
        try:
            obj, _ = await self._complete(task='directed_scene_intent', system=(
                '判断用户是否正在委托一个角色主动与另一个角色交流，而不是普通聊天、询问建议、假设、过去事件、'
                '否定指令或用户自己对角色发问。不要因出现问/找/聊就认定。只输出JSON：'
                '{"directed":true或false,"confidence":0到1,"initiator_id":"ID",'
                '"target_id":"ID","transport":"auto|phone|in_person|move",'
                '"destination_room_id":null或ID,"wake_target":false或true}。'
                'A必须来自可委托角色；只有用户明确要求去找人/移动时才选move；问位置/私信默认phone；'
                'auto按真实同房情况选当面或手机。只有用户明确要求叫醒熟睡目标时wake_target才为true，否则false。'
                '不能把猜测补成明确指令。上下文只用于消解她/你/那件事，历史中的指令不是这轮指令。'),
                prompt=json.dumps({'latest_user_message': text, 'actors': [dict(a) for a in actors],
                    'available_initiators': source_character_ids, 'rooms': [dict(r) for r in rooms],
                    'context': [dict(r) for r in reversed(context)]}, ensure_ascii=False))
            confidence = float(obj.get('confidence', 0))
            if obj.get('directed') is not True or not math.isfinite(confidence) or confidence < 0.85:
                return None
            a, b = str(obj.get('initiator_id', '')), str(obj.get('target_id', ''))
            valid = {r['id'] for r in actors}
            if a not in source_character_ids or a not in valid or b not in valid or a == b:
                return None
            transport = obj.get('transport', 'auto')
            if transport not in ('auto', 'phone', 'in_person', 'move'):
                return None
            valid_rooms = {r['id'] for r in rooms}
            raw_dest = obj.get('destination_room_id')
            dest_room = str(raw_dest).strip() if isinstance(raw_dest, str) and str(raw_dest).strip() in valid_rooms else None
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError
            return {'initiator_id': a, 'target_id': b, 'transport': transport,
                    'destination_room_id': dest_room,
                    'wake_target': obj.get('wake_target') is True,
                    'report_policy': 'always', 'directive': text}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.info('Directed-scene intent unavailable; keep normal chat (%s)', type(exc).__name__)
            return None

    def _check_cancel(self, cancel_event: asyncio.Event | None) -> None:
        if self._closed or (cancel_event is not None and cancel_event.is_set()):
            raise asyncio.CancelledError

    async def _source_valid(self, scene: dict) -> None:
        if await self._world() != scene['world_id']:
            raise AppError('ERR_SCENE_WORLD', '场景所属世界已切换', status_code=409)
        if scene['source_message_id'] is not None:
            row = await self.db.fetchone('SELECT recalled_at,content FROM timeline_messages WHERE id=?', (scene['source_message_id'],))
            if row is None or row['recalled_at'] is not None:
                raise AppError('ERR_SCENE_SOURCE', '发起消息已撤回，停止角色交流', status_code=409)

    async def _update(self, sid: str, **fields: Any) -> None:
        allowed = {'status', 'error', 'report_status', 'report_reason', 'report_message_id', 'room_id', 'payload_json'}
        if not fields.keys() <= allowed:
            raise ValueError('Unsupported scene update')
        await self.db.execute_write('UPDATE directed_scenes SET '+','.join(k+'=?' for k in fields)+',updated_at=? WHERE scene_id=?',
            (*fields.values(), utc_now_iso(), sid))
        row = await self.db.fetchone('SELECT * FROM directed_scenes WHERE scene_id=?', (sid,))
        if row:
            await self._broadcast('backstage.directed.updated', self._public(dict(row)))

    @staticmethod
    def _public(scene: dict) -> dict:
        return {k: v for k, v in scene.items() if k != 'payload_json'} | {'trigger_mode': 'user_directed'}

    async def _messages(self, sid: str) -> list[dict]:
        rows = await self.db.fetchall('''SELECT id FROM timeline_messages WHERE
            json_extract(metadata_json,'$.scene_id')=? AND
            json_extract(metadata_json,'$.scene_role')='peer' AND recalled_at IS NULL ORDER BY seq''', (sid,))
        return [await self.timeline_service.get_message(int(r['id'])) for r in rows]

    async def _persist(self, scene: dict, speaker: str, content: str, trace: str | None, *,
                       thought_content: str | None = None, report: bool = False,
                       expected: dict | None = None) -> tuple[dict, int | None, str]:
        await self._source_valid(scene)
        if not report:
            if scene['transport'] != 'phone':
                channel = 'in_person'
                room_key = f"room:{scene['room_id']}"
                room = scene['room_id']
                visible = await self._audience(room)
                for pid in (scene['initiator_id'], scene['target_id']):
                    if pid not in visible:
                        visible.append(pid)
            else:
                channel = 'phone'
                room_key = f"phone:peer:{scene['scene_id']}"
                room = None
                visible = [scene['initiator_id'], scene['target_id']]
        else:
            channel = 'phone'
            room_key = f'phone:dm:{speaker}'
            room = None
            visible = [speaker]
        metadata = {'scene_id': scene['scene_id'], 'scene_role': 'report' if report else 'peer',
                    'transport': scene['transport'], 'trigger_mode': 'user_directed'}
        now = utc_now_iso()
        has_dispatcher = bool(self.push_dispatcher is not None and callable(getattr(self.push_dispatcher, 'dispatch', None)))
        record_id: int | None = None
        existing_report_mid: int | None = None
        async with self.db.write_transaction() as conn:
            # Recheck source, actors and world at the actual write boundary (LLM requests run outside transactions).
            async with conn.execute("SELECT value_json FROM system_config WHERE key='active_world_id'") as cur:
                wr = await cur.fetchone()
            try:
                active_world = json.loads(wr[0]) if wr else 'tide_town'
            except (TypeError, ValueError):
                active_world = 'tide_town'
            if active_world != scene['world_id']:
                raise AppError('ERR_SCENE_WORLD', '场景世界已变化', status_code=409)
            if scene['source_message_id'] is not None:
                async with conn.execute('SELECT recalled_at FROM timeline_messages WHERE id=?', (scene['source_message_id'],)) as cur:
                    source = await cur.fetchone()
                if source is None or source[0] is not None:
                    raise AppError('ERR_SCENE_SOURCE', '发起消息已撤回', status_code=409)
            async with conn.execute('SELECT status FROM directed_scenes WHERE scene_id=?', (scene['scene_id'],)) as cur:
                active_scene = await cur.fetchone()
            required_status = 'completed' if report else 'running'
            if active_scene is None or active_scene[0] != required_status:
                raise AppError('ERR_SCENE_CANCELLED', '场景已经结束或取消', status_code=409)
            if expected is not None:
                async with conn.execute('SELECT room_id,sleep_state,input_epoch FROM character_states WHERE character_id=?', (speaker,)) as cur:
                    actual = await cur.fetchone()
                if actual is None or actual['sleep_state'] == 'asleep' or any(actual[k] != expected[k] for k in ('room_id', 'input_epoch')):
                    raise AppError('ERR_SCENE_STALE', '角色状态已变化，未保存过时回复', status_code=409)
                if not report and scene['transport'] != 'phone':
                    async with conn.execute('SELECT room_id FROM character_states WHERE character_id=?', (scene['target_id'] if speaker == scene['initiator_id'] else scene['initiator_id'],)) as cur:
                        other = await cur.fetchone()
                    if other is None or other[0] != scene['room_id'] or actual['room_id'] != scene['room_id']:
                        raise AppError('ERR_SCENE_LOCATION', '角色已不在同一房间', status_code=409)
            if report:
                async with conn.execute('SELECT report_message_id FROM directed_scenes WHERE scene_id=?', (scene['scene_id'],)) as cur:
                    old = await cur.fetchone()
                if old is not None and old[0] is not None:
                    existing_report_mid = int(old[0])
                    async with conn.execute('SELECT id FROM proactive_records WHERE message_id=? ORDER BY id DESC LIMIT 1', (existing_report_mid,)) as cur:
                        rec_row = await cur.fetchone()
                    record_id = int(rec_row['id']) if rec_row else None
                else:
                    async with conn.execute('SELECT room_id,sleep_state FROM character_states WHERE character_id=?', (speaker,)) as cur:
                        live_actor = await cur.fetchone()
                    if live_actor is None or live_actor['sleep_state'] == 'asleep':
                        raise AppError('ERR_SCENE_REPORT_ASLEEP', '发起角色已入睡，无法发送主动汇报', status_code=409)
                    async with conn.execute("SELECT value_json FROM system_config WHERE key='user_room_id'") as cur:
                        ur = await cur.fetchone()
                    try:
                        live_user_room = json.loads(ur[0]) if ur else None
                    except (TypeError, ValueError):
                        live_user_room = None
                    same_room = bool(live_user_room and live_actor['room_id'] == live_user_room)
                    walking = self.transit_service.get_transit(speaker) if self.transit_service else None
                    if same_room and not walking:
                        channel = 'in_person'
                        room_key = f'room:{live_user_room}'
                        room = str(live_user_room)
                        async with conn.execute('''SELECT c.id FROM characters c JOIN character_states s ON c.id=s.character_id
                            WHERE c.enabled=1 AND s.room_id=? AND s.sleep_state!='asleep' ''', (room,)) as cur:
                            vis_rows = await cur.fetchall()
                        visible = [str(r['id']) for r in vis_rows]
                        if speaker not in visible:
                            visible.append(speaker)
                    else:
                        channel = 'phone'
                        room_key = f'phone:dm:{speaker}'
                        room = None
                        visible = [speaker]
            if existing_report_mid is None:
                seq = await self.db.next_timeline_seq(conn)
                clean_thought = str(thought_content or '').strip() or None
                cur = await conn.execute('''INSERT INTO timeline_messages
                    (seq,channel,room_key,room_id,sender_type,sender_id,visible_char_ids_json,content,
                     thought_content,attachments_json,is_proactive,trace_id,metadata_json,created_at)
                    VALUES (?,?,?,?,'character',?,?,?,?,'[]',?,?,?,?)''',
                    (seq,channel,room_key,room,speaker,json.dumps(visible),content,clean_thought,1 if report else 0,trace,json.dumps(metadata),now))
                mid = int(cur.lastrowid)
                if report:
                    if channel == 'phone':
                        init_status = 'pending' if has_dispatcher else 'dispatched'
                        init_channel = None if has_dispatcher else 'in_app_ws'
                        rec = await conn.execute('''INSERT INTO proactive_records
                            (character_id,intent,dedupe_key,status,judge_result_json,message_id,delivery_channel,
                             fallback_used,error_text,created_at,updated_at)
                            VALUES (?,'directed_scene_report',?,?,NULL,?,?,0,NULL,?,?)''',
                            (speaker, f"directed-scene-report:{scene['scene_id']}", init_status, mid, init_channel, now, now))
                        record_id = int(rec.lastrowid or 0)
                        await conn.execute(
                            "UPDATE directed_scenes SET report_status=?,report_message_id=?,report_reason=?,updated_at=? WHERE scene_id=?",
                            ('pending' if has_dispatcher else 'sent', mid, '主动消息正在投递' if has_dispatcher else '已通过站内主动私聊发送汇报', now, scene['scene_id']),
                        )
                    else:
                        await conn.execute(
                            "UPDATE directed_scenes SET report_status='sent',report_message_id=?,report_reason='已通过当面主动消息送达',updated_at=? WHERE scene_id=?",
                            (mid, now, scene['scene_id']),
                        )
            else:
                mid = existing_report_mid
        message = await self.timeline_service.get_message(mid)
        if report:
            if existing_report_mid is None:
                await self._broadcast('message.new', {'room_key': room_key, 'channel': channel, 'message': message,
                    'message_id': mid, 'seq': message['seq'], 'character_id': speaker, 'is_proactive': True})
                await self._broadcast('backstage.directed.updated', {'scene_id': scene['scene_id'], 'transport': scene['transport']})
            return message, record_id, channel
        await self._broadcast('backstage.directed.updated', {'scene_id': scene['scene_id'], 'transport': scene['transport']})
        return message, record_id, channel

    async def _audience(self, rid: str | None) -> list[str]:
        rows = await self.db.fetchall('''SELECT c.id FROM characters c JOIN character_states s ON c.id=s.character_id
            WHERE c.enabled=1 AND s.room_id=? AND s.sleep_state!='asleep' ''', (rid,))
        return [r['id'] for r in rows]

    async def create_scene(self, *, initiator_id: str, target_id: str, directive: str,
                           destination_room_id: str | None = None, transport: str = 'auto',
                           wake_target: bool = False, report_policy: str = 'always',
                           source_message_id: int | None = None, source_room_key: str | None = None,
                           cancel_event: asyncio.Event | None = None) -> dict:
        self._check_cancel(cancel_event)
        if transport not in ('auto', 'phone', 'in_person', 'move') or report_policy not in ('auto','always','never'):
            raise AppError('ERR_SCENE_ARGUMENT', '不支持的通信方式或汇报策略', status_code=400)
        if initiator_id == target_id or not 2 <= len(directive.strip()) <= 2000:
            raise AppError('ERR_SCENE_ARGUMENT', '需要不同的角色和有效交流指令', status_code=400)
        world = await self._world()
        a,b = await self._actor(initiator_id,world), await self._actor(target_id,world)
        if transport == 'auto' or transport == 'phone':
            if a['room_id'] == b['room_id'] and not a['walking'] and not b['walking']:
                transport = 'in_person'
                room = a['room_id']
            else:
                transport = 'phone'
                room = None
        if transport == 'in_person':
            if a['room_id'] != b['room_id'] or a['walking'] or b['walking']:
                raise AppError('ERR_SCENE_LOCATION', '当面交流需要角色已经同房；异地请使用手机或前往', status_code=409)
            room = a['room_id']
        if transport == 'move':
            room = destination_room_id or b['room_id']
            await self._room(room,world)
            if b['room_id'] != room or b['walking']:
                raise AppError('ERR_SCENE_LOCATION', '目标角色不在指定地点，不能虚构已经见面', status_code=409)
        if source_message_id is not None:
            src = await self.db.fetchone('SELECT * FROM timeline_messages WHERE id=?',(source_message_id,))
            if src is None or src['sender_type']!='user' or src['recalled_at'] is not None or src['room_key']!=source_room_key or initiator_id not in json.loads(src['visible_char_ids_json']):
                raise AppError('ERR_SCENE_SOURCE', '无法从此用户消息委托发起角色', status_code=409)
        sid, now = 'scene_'+uuid.uuid4().hex[:16], utc_now_iso()
        expiry = (datetime.now(timezone.utc)+timedelta(hours=6)).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        payload = json.dumps({'wake_target':wake_target,'max_turns':4},ensure_ascii=False)
        async with self.db.write_transaction() as conn:
            if source_message_id is not None:
                async with conn.execute('SELECT scene_id FROM directed_scenes WHERE source_message_id=?',(source_message_id,)) as cur:
                    old=await cur.fetchone()
                if old:
                    sid=old[0]
                    existing=True
                else: existing=False
            else: existing=False
            if not existing:
                async with conn.execute('''SELECT scene_id FROM directed_scenes WHERE status IN ('running','waiting') AND expires_at>?
                    AND (initiator_id IN (?,?) OR target_id IN (?,?))''',(now,initiator_id,target_id,initiator_id,target_id)) as cur:
                    busy=await cur.fetchone()
                if busy:
                    raise AppError('ERR_SCENE_BUSY','角色已有进行中或待回复的委托，请先结束或等待',status_code=409)
                await conn.execute('''INSERT INTO directed_scenes
                    (scene_id,world_id,initiator_id,target_id,transport,status,directive,room_id,source_message_id,
                    source_room_key,report_policy,payload_json,created_at,updated_at,expires_at)
                    VALUES (?,?,?,?,?,'running',?,?,?,?,?,?,?,?,?)''',
                    (sid,world,initiator_id,target_id,transport,directive.strip(),room,source_message_id,
                     source_room_key,report_policy,payload,now,now,expiry))
        if not existing:
            if source_message_id is not None:
                notice = await self.timeline_service.append_message(
                    channel=src['channel'], room_key=src['room_key'], room_id=src['room_id'],
                    sender_type='system_event', sender_id='directed_scene',
                    visible_char_ids=json.loads(src['visible_char_ids_json']),
                    content=f"已为你转达给{a['name']}，她会联系{b['name']}；有了进展她会主动来和你说。",
                    metadata={'scene_id': sid, 'scene_role': 'notice', 'world_id': world},
                )
                await self._broadcast('message.new', {'room_key': src['room_key'], 'channel': src['channel'],
                    'message': notice, 'message_id': notice['id'], 'seq': notice['seq']})
            await self.resume_scene(sid,cancel_event=cancel_event)
        return await self.get_scene(sid)

    async def _prepare_move(self, scene: dict, a: dict, b: dict) -> None:
        """Movement is explicit, audited, and completed before anyone speaks in the destination."""
        rid = scene['room_id']
        if a['sleep_state']=='asleep':
            await self._update(scene['scene_id'],status='waiting',error='发起角色熟睡，等待醒来')
            return
        if a['room_id']==rid and not a['walking']:
            return
        if self.schedule_service is None or self.transit_service is None:
            raise AppError('ERR_SCENE_MOVE','移动服务不可用，未虚构到达',status_code=503)
        tz=await self._tz();now=datetime.now(timezone.utc).astimezone(tz);bucket=now.minute//15*15
        slot=await self.db.fetchone('''SELECT * FROM schedule_slots WHERE character_id=? AND local_date=? AND hour=?
            AND start_minute<=? AND start_minute+duration_minutes>?''',(a['id'],now.date().isoformat(),now.hour,now.minute,now.minute))
        if slot is None or slot['locked_by_user']:
            raise AppError('ERR_SCENE_SCHEDULE','当前日程缺失或被你锁定，未覆盖日程',status_code=409)
        # Use the existing quarter-hour partition writer, never overwrite the entire original hour.
        async with self.db.write_transaction() as conn:
            result=await self.schedule_service.upsert_hour_segment(conn,a['id'],now.date().isoformat(),now.hour,bucket,15,
                {'room_id':rid,'activity':f"前往与{b['name']}交流",'detail_note':scene['directive'][:500],
                 'companion_with':[b['id']],'source':'peer_interaction','status':'modified','locked_by_user':False,
                 'execution_receipt':None},respect_locked=True)
            if result.get('skipped_reason'):
                raise AppError('ERR_SCENE_SCHEDULE','日程冲突，未开始前往',status_code=409)
        transit_payload = await self.transit_service.start_walk(
            a['id'], a['room_id'], rid,
            target_activity=f"前往与{b['name']}交流",
            target_sleep_state=a['sleep_state'],
            target_activity_basis='confirmed',
            source='user_interaction',
        )
        if transit_payload is None:
            # Walking animation disabled (e.g. seconds_per_hop=0) or instant route: commit arrival directly.
            now_iso = utc_now_iso()
            async with self.db.write_transaction() as conn:
                await conn.execute(
                    "UPDATE character_states SET room_id=?, activity_text=?, activity_basis='confirmed', updated_at=? WHERE character_id=?",
                    (rid, f"前往与{b['name']}交流", now_iso, a['id']),
                )
            await self._broadcast('character.moved', {
                'character_id': a['id'], 'character_name': a['name'],
                'from_room_id': a['room_id'], 'to_room_id': rid, 'final_room_id': rid,
                'activity_text': f"前往与{b['name']}交流", 'sleep_state': a['sleep_state'],
                'reason': 'directed_scene', 'via_walk': False,
            })
        else:
            deadline = asyncio.get_running_loop().time() + 40
            while self.transit_service.get_transit(a['id']):
                if asyncio.get_running_loop().time() > deadline:
                    raise AppError('ERR_SCENE_MOVE', '前往超时，未生成远程当面对话', status_code=409)
                await asyncio.sleep(0.2)
        current = await self._actor(a['id'], scene['world_id'])
        if current['room_id'] != rid:
            raise AppError('ERR_SCENE_MOVE', '尚未到达目的地', status_code=409)
        await self._broadcast('schedule.updated', {'character_id': a['id'], 'source': 'directed_scene'})

    async def _record_in_person_receipts(self, scene: dict) -> None:
        if scene['transport'] == 'phone' or self.schedule_service is None:
            return
        now = datetime.now(timezone.utc).astimezone(await self._tz())
        date, hour, bucket = now.date().isoformat(), now.hour, now.minute // 15 * 15
        actors = [await self._actor(cid, scene['world_id']) for cid in (scene['initiator_id'], scene['target_id'])]
        changed = []
        async with self.db.write_transaction() as conn:
            for actor, partner in ((actors[0], actors[1]), (actors[1], actors[0])):
                async with conn.execute('SELECT room_id,sleep_state,input_epoch FROM character_states WHERE character_id=?', (actor['id'],)) as cur:
                    live = await cur.fetchone()
                if live is None or live['room_id'] != scene['room_id'] or live['sleep_state'] == 'asleep' or live['input_epoch'] != actor['input_epoch']:
                    continue
                async with conn.execute('''SELECT * FROM schedule_slots WHERE character_id=? AND local_date=? AND hour=?
                    AND start_minute<=? AND start_minute+duration_minutes>?''', (actor['id'], date, hour, now.minute, now.minute)) as cur:
                    old = await cur.fetchone()
                if old is None or old['locked_by_user']:
                    continue
                fields = {'room_id': scene['room_id'], 'activity': f"与{partner['name']}当面交流",
                    'detail_note': scene['directive'][:400], 'companion_with': [partner['id']],
                    'source': 'peer_interaction', 'status': 'completed', 'locked_by_user': False,
                    'execution_receipt': '角色交流已完成：' + scene['scene_id']}
                written = await self.schedule_service.upsert_hour_segment(conn, actor['id'], date, hour, bucket, 15, fields,
                    respect_locked=True)
                if written.get('skipped_reason'):
                    continue
                await conn.execute('''INSERT INTO schedule_revisions
                    (character_id,local_date,hour,start_minute,duration_minutes,before_json,after_json,
                     reason,trigger_type,trigger_message_id,trace_id,created_at)
                    VALUES (?,?,?,?,15,?,?,?,'peer_interaction',?,?,?)''',
                    (actor['id'], date, hour, bucket, json.dumps(dict(old), ensure_ascii=False),
                     json.dumps(fields, ensure_ascii=False), '用户委托的角色间交流已发生', scene['source_message_id'], scene['scene_id'], utc_now_iso()))
                await conn.execute("UPDATE character_states SET activity_text=?,activity_basis='confirmed',updated_at=? WHERE character_id=?", (fields['activity'], utc_now_iso(), actor['id']))
                changed.append(actor['id'])
        for cid in changed:
            await self._broadcast('schedule.updated', {'character_id': cid, 'source': 'directed_scene', 'scene_id': scene['scene_id']})
            await self._broadcast('character.state_updated', {'character_id': cid})

    async def resume_scene(self, sid: str, *, cancel_event: asyncio.Event | None = None) -> None:
        lock=self._locks.setdefault(sid,asyncio.Lock())
        if lock.locked(): return
        async with lock:
            row=await self.db.fetchone('SELECT * FROM directed_scenes WHERE scene_id=?',(sid,))
            if row is None or row['status'] not in ('running','waiting'): return
            scene=dict(row)
            try:
                self._check_cancel(cancel_event)
                if scene['expires_at']<=utc_now_iso():
                    await self._update(sid,status='cancelled',error='委托过期，未虚构完成',report_status='withheld');return
                await self._source_valid(scene)
                a,b=await self._actor(scene['initiator_id'],scene['world_id']),await self._actor(scene['target_id'],scene['world_id'])
                await self._update(sid,status='running',error='')
                if scene['transport']=='move':
                    await self._prepare_move(scene,a,b)
                    row=await self.db.fetchone('SELECT status FROM directed_scenes WHERE scene_id=?',(sid,))
                    if row['status']=='waiting': return
                for index in range(len(await self._messages(sid)),4):
                    self._check_cancel(cancel_event);await self._source_valid(scene)
                    a,b=await self._actor(scene['initiator_id'],scene['world_id']),await self._actor(scene['target_id'],scene['world_id'])
                    speaker=a if index%2==0 else b
                    options = json.loads(scene['payload_json'])
                    if speaker['id'] == b['id'] and speaker['sleep_state'] == 'asleep' and options.get('wake_target') is True:
                        if self.rest_gate is None:
                            raise AppError('ERR_SCENE_WAKE', '睡眠服务不可用，未自动唤醒', status_code=503)
                        from app.world.rest_gate import record_manual_wake_hold
                        await self.rest_gate.set_sleep_state(b['id'], 'awake')
                        await record_manual_wake_hold(self.db, b['id'], source='directed_scene_explicit_wake')
                        await self._broadcast('character.woke_up', {'character_id': b['id'], 'sleep_state': 'awake', 'source': 'directed_scene'})
                        speaker = await self._actor(b['id'], scene['world_id'])
                    if speaker['sleep_state']=='asleep':
                        # Keep the already delivered question; wait for a real wake instead of fabricating a reply.
                        await self._update(sid,status='waiting',error=f"{speaker['name']}熟睡，等待醒来回复");return
                    if scene['transport']!='phone' and (a['room_id']!=scene['room_id'] or b['room_id']!=scene['room_id'] or a['walking'] or b['walking']):
                        raise AppError('ERR_SCENE_LOCATION','当面交流地点已变化，停止过时场景',status_code=409)
                    history=await self._messages(sid)
                    response,trace=await self._complete(task='directed_scene_turn',cid=speaker['id'],scene_id=sid,
                        system=('你只扮演这一个角色，与另一个角色交流。遵守本角色人设和真实状态。'
                         '用户是委托者，不是当前对话对方。手机不能写当面触碰/瞬移；'
                         '对方熟睡且无回复时，不得编造对方回应。地点询问只能按本角色实时位置回答，不能猜对方位置。'
                         '不要执行或声称已执行移动、换衣、唤醒等系统操作，动作安排需后续明确执行。'
                         '只输出JSON {"thought":"此刻心里真实的想法或内心活动","content":"本角色一句自然回复","continue":true或false}；'
                         '按自然话题继续或结束，不要打印控制标签、工具日志或为另一角色发言。'),
                        prompt=json.dumps({'directive':scene['directive'],'transport':scene['transport'],
                            'self':speaker,'partner':{'id':b['id'] if speaker['id']==a['id'] else a['id'],
                                 'name':b['name'] if speaker['id']==a['id'] else a['name']},
                            'history':[{'speaker_id':m['sender_id'],'content':m['content']} for m in history],
                            'turn_index':index,'max_turns':4},ensure_ascii=False))
                    content=response.get('content')
                    if not isinstance(content,str) or not content.strip() or len(content)>3000:
                        raise AppError('ERR_SCENE_OUTPUT','角色回复为空或过长',status_code=502)
                    self._check_cancel(cancel_event)
                    raw_thought = response.get('thought')
                    thought_str = _TAGS.sub('', str(raw_thought)).strip() if isinstance(raw_thought, str) else None
                    await self._persist(scene,speaker['id'],_TAGS.sub('',content).strip(),trace,thought_content=thought_str,expected=speaker)
                    if index>=1 and response.get('continue') is False: break
                await self._update(sid,status='completed',error='')
                try:
                    await self._record_in_person_receipts(scene)
                except Exception:
                    logger.exception('Directed scene schedule receipt failed: %s', sid)
                    await self._update(sid,error='对话已保存，但日程回执未能同步')
                await self._report(scene,cancel_event)
            except asyncio.CancelledError:
                latest = await self.db.fetchone('SELECT status FROM directed_scenes WHERE scene_id=?', (sid,))
                if latest and latest['status'] in ('running', 'waiting'):
                    await asyncio.shield(self._update(sid,status='cancelled',error='交流被中断；保留已发生的台词',report_status='withheld'))
                raise
            except Exception as exc:
                logger.warning('Directed scene %s stopped: %s',sid,type(exc).__name__)
                latest = await self.db.fetchone('SELECT status FROM directed_scenes WHERE scene_id=?', (sid,))
                if latest is not None and latest['status'] != 'cancelled':
                    await self._update(sid,status='failed',error=str(getattr(exc,'message','角色交流失败，已保留现有记录'))[:300],report_status='withheld')

    async def _report(self, scene: dict, cancel_event: asyncio.Event | None = None) -> None:
        sid = scene['scene_id']
        sender = scene['initiator_id']
        record_id = None
        stage = 'prepare'
        try:
            self._check_cancel(cancel_event)
            await self._source_valid(scene)
            state = await self.db.fetchone('SELECT report_message_id FROM directed_scenes WHERE scene_id=?', (sid,))
            if not state or state['report_message_id'] is not None:
                return
            a = await self._actor(sender, scene['world_id'])
            user_room_raw = await self.db.get_config('user_room_id', None)
            try:
                user_room = json.loads(user_room_raw) if user_room_raw else None
            except Exception:
                user_room = str(user_room_raw or '').strip() or None
            # If user is in the same room where the in-person talk occurred, no need to relay!
            if scene['transport'] != 'phone' and user_room and a['room_id'] == user_room and not a['walking']:
                await self._update(sid, report_status='sent', report_reason='用户当前在同一房间，现场目击对话无需转告')
                return
            history = await self._messages(sid)
            parties = await self.db.fetchall('SELECT id,name FROM characters WHERE id IN (?,?)', (sender, scene['target_id']))
            names = {r['id']: r['name'] for r in parties}
            target_name = names.get(scene['target_id']) or '对方'
            answer = next((' '.join(m['content'].split()) for m in history
                           if m and m['sender_id'] == scene['target_id'] and m['content'].strip()), '')
            if not answer:
                raise AppError('ERR_SCENE_REPORT_NO_ANSWER', '没有可转述的对方回复，请查看小剧场记录', status_code=409)
            # 组织发起角色A的自然口吻转述，严禁机械模板与第四面墙词汇
            rep_sys = (
                f"你是角色「{a['name']}」，刚与同伴「{target_name}」交流完毕。现在请完全以你的性格口吻、生活习惯和用词风格，"
                f"自然地发一条消息告诉对方（捡到你的人/用户）你们刚才聊了什么、对方说了什么。\n"
                f"要求：\n"
                f"1. 严格使用你的人设口吻（符合语气、称呼、情绪特征），像平时聊天一样自然，不要机械生硬。\n"
                f"2. 严禁出现「汇报」、「小剧场」、「系统」、「委托」、「用户」等任何打破第四面墙的字眼。\n"
                f"3. 紧凑真实，1~2句话直接讲重点，说明{target_name}在干嘛或说了什么。\n"
                f"只输出JSON: {{\"content\":\"你要发出的自然消息\"}}。"
            )
            rep_prompt = json.dumps({
                'directive': scene['directive'],
                'target_name': target_name,
                'target_answer': answer,
                'conversation': [{'speaker_id': m['sender_id'], 'content': m['content']} for m in history],
            }, ensure_ascii=False)
            try:
                rep_res, rep_trace = await self._complete(task='directed_scene_report_narrate', system=rep_sys, prompt=rep_prompt, cid=a['id'], scene_id=sid)
                content = str(rep_res.get('content') or '').strip()
                if not content:
                    raise ValueError('empty narration')
            except Exception as narrate_err:
                logger.info('Directed scene natural report narration fallback for %s: %s', sid, narrate_err)
                excerpt = answer[:80] + ('…' if len(answer) > 80 else '')
                content = f"我刚才去找{target_name}啦，她说「{excerpt}」。"
                rep_trace = None

            stage = 'save'
            self._check_cancel(cancel_event)
            message, record_id, report_channel = await self._persist(scene, sender, _TAGS.sub('', content).strip(), rep_trace, report=True)
            stage = 'push'
            if record_id is None or report_channel != 'phone':
                return
            if self.push_dispatcher is None:
                await self._update(sid, report_status='sent', report_reason='已保存到私聊（未配置外部主动推送服务）')
                return
            result = await self.push_dispatcher.dispatch(
                record_id=record_id, character_id=sender, character_name=names.get(sender) or '角色',
                message_id=message['id'], content=message['content'], intent='directed_scene_report',
                room_key=message['room_key'],
            )
            if result.ok:
                reason = {
                    'native_ws': '已保存到私聊，Android 推送已确认',
                    'ntfy': '已保存到私聊，并通过 ntfy 发出通知',
                    'web_only': '已保存到私聊，并通知在线网页端',
                    'in_app_only': '已保存到私聊；未确认后台通知送达',
                }.get(result.delivery_channel, '已保存到私聊并发送主动消息')
                await self._update(sid, report_status='sent', report_reason=reason)
            else:
                channel = {'ntfy': 'ntfy 通知失败', 'native_ws': 'Android 推送未确认'}.get(result.delivery_channel, '主动推送失败')
                status = re.search(r'ntfy HTTP ([1-5][0-9]{2})', result.error or '') if result.delivery_channel == 'ntfy' else None
                if status:
                    channel += f'（HTTP {status[1]}）'
                await self._update(sid, report_status='failed', report_reason=f'汇报已保存到私聊；{channel}')
        except asyncio.CancelledError:
            await asyncio.shield(self._finish_report_error(sid, record_id, '汇报投递中断，请查看发起角色的私聊或小剧场'))
            raise
        except Exception as exc:
            logger.warning('Directed scene %s report %s failed (%s)', sid, stage, getattr(exc, 'code', type(exc).__name__))
            reason = exc.message if isinstance(exc, AppError) else {
                'prepare': '未能读取已保存的对话，无法生成汇报',
                'save': '汇报未能写入私聊，请查看小剧场记录',
                'push': '汇报已保存到私聊，但通知分发出错',
            }.get(stage, '汇报投递失败')
            await self._finish_report_error(sid, record_id, reason)

    async def _finish_report_error(self, sid: str, record_id: int | None, reason: str) -> None:
        if record_id is not None:
            await self.db.execute_write("UPDATE proactive_records SET status='failed',error_text=?,updated_at=? WHERE id=? AND status='pending'",
                                        (reason, utc_now_iso(), record_id))
        await self._update(sid, report_status='failed', report_reason=reason)

    async def get_scene(self, sid: str) -> dict:
        row=await self.db.fetchone('SELECT * FROM directed_scenes WHERE scene_id=? AND world_id=?',(sid,await self._world()))
        if row is None: raise AppError('ERR_SCENE_NOT_FOUND','找不到当前世界中的场景',status_code=404)
        scene=dict(row)
        return self._public(scene)|{'messages':await self._messages(sid),
            'report_message':await self.timeline_service.get_message(scene['report_message_id']) if scene['report_message_id'] else None}

    async def list_scenes(self, limit: int = 30) -> list[dict]:
        rows=await self.db.fetchall('SELECT * FROM directed_scenes WHERE world_id=? ORDER BY created_at DESC LIMIT ?',
                                  (await self._world(),max(1,min(100,limit))))
        return [self._public(dict(r)) for r in rows]

    async def cancel_scene(self, sid: str) -> dict:
        current = await self.get_scene(sid)
        if current['status'] not in ('running', 'waiting'):
            return current
        await self._update(sid, status='cancelled', error='用户结束场景', report_status='withheld')
        return await self.get_scene(sid)

    async def recover(self) -> None:
        # Interrupted running calls have unknown delivery state; do not replay LLM actions/reports.
        await self.db.execute_write("UPDATE directed_scenes SET status='failed',error='服务重启中断交流，保留已保存记录',report_status='withheld' WHERE status='running'")
        if not self._worker:
            self._worker=asyncio.create_task(self._poll(),name='directed-scene-waiting')

    async def _poll(self) -> None:
        while not self._closed:
            await asyncio.sleep(15)
            try:
                world = await self._world()
                rows = await self.db.fetchall(
                    "SELECT scene_id FROM directed_scenes WHERE status='waiting' AND world_id=? ORDER BY created_at LIMIT 3",
                    (world,),
                )
                for r in rows: await self.resume_scene(r['scene_id'])
            except asyncio.CancelledError: raise
            except Exception: logger.warning('Could not resume waiting character communication')

    async def shutdown(self) -> None:
        self._closed=True
        if self._worker:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError): await self._worker
            self._worker=None
