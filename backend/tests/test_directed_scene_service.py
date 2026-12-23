"""Character communication integration tests: real SQLite/migrations/timeline, only model output stubbed."""
from __future__ import annotations
import asyncio
import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from app.chat.timeline_service import TimelineService
from app.config import AppError
from app.world.directed_scene_service import DirectedSceneService
from test_v110_world_immersion import _init_world_db


class Model:
    def __init__(self, *, fail_at=None, during=None):
        self.calls=[];self.fail_at=fail_at;self.during=during
    async def complete(self, **kw):
        self.calls.append(kw)
        if self.during: await self.during(kw,len(self.calls))
        if self.fail_at==len(self.calls): raise RuntimeError('offline')
        task=kw['manifest']['source']
        if task=='directed_scene_intent':
            obj={'directed':True,'confidence':0.95,'initiator_id':'char_a','target_id':'char_b','transport':'phone'}
        elif task=='directed_scene_report_narrate':
            obj={'content':'我问过苏晴啦，她说她在书店静读区看画册呢。'}
        else:
            obj={'thought':'心里嘀咕了一下' if kw['character_id']=='char_a' else '想着继续看书', 'content':'你现在在哪里？' if kw['character_id']=='char_a' else '我在书店静读区看画册。', 'continue':False}
        return SimpleNamespace(content=json.dumps(obj,ensure_ascii=False),trace_id='model_'+str(len(self.calls)))


class FakeDispatcher:
    def __init__(self, ok=True, channel="native_ws", error=None):
        self.ok = ok
        self.channel = channel
        self.error = error
        self.dispatches = []

    async def dispatch(self, **kw):
        self.dispatches.append(kw)
        return SimpleNamespace(
            ok=self.ok,
            delivery_channel=self.channel,
            error=self.error,
        )


async def setup(tmp_path, model=None, same=False, dispatcher=None):
    db,cfg=await _init_world_db(tmp_path)
    await db.set_config('user_room_id','home_char_a_bedroom')
    if not same:
        await db.execute_write("UPDATE character_states SET room_id='bookstore_reading' WHERE character_id='char_b'")
    timeline=TimelineService(db,cfg)
    model=model or Model()
    dispatcher = dispatcher or FakeDispatcher()
    svc=DirectedSceneService(db=db,settings=cfg,llm_client=model,timeline_service=timeline,push_dispatcher=dispatcher)
    return db,svc,model,timeline,dispatcher


@pytest.mark.asyncio
async def test_phone_is_pair_isolated_and_never_moves_or_changes_schedule(tmp_path):
    db,svc,model,timeline,dispatcher=await setup(tmp_path)
    try:
        secret=await timeline.append_message(channel='phone',room_key='phone:dm:char_b',sender_type='user',sender_id='user',visible_char_ids=['char_b'],content='B_PRIVATE_SECRET')
        states=[dict(r) for r in await db.fetchall('SELECT * FROM character_states')]
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问问苏晴在哪儿',transport='phone')
        assert result['status']=='completed' and result['report_status']=='sent'
        assert len(result['messages'])==2
        assert [m['sender_id'] for m in result['messages']]==['char_a','char_b']
        assert all(m['channel']=='phone' and m['room_key'].startswith('phone:peer:') and m['room_id'] is None for m in result['messages'])
        assert all(set(m['visible_char_ids'])=={'char_a','char_b'} for m in result['messages'])
        assert states==[dict(r) for r in await db.fetchall('SELECT * FROM character_states')]
        assert len(await db.fetchall('SELECT * FROM schedule_slots'))==0
        assert 'B_PRIVATE_SECRET' not in json.dumps(model.calls)
        assert len(await timeline.list_messages(room_key='phone:dm:char_b'))==1
        b_turn=model.calls[1]
        assert 'bookstore_reading' in b_turn['messages'][0]['content']
        assert '林晚' not in b_turn['system_prompt']
        assert len(dispatcher.dispatches) == 1
        assert dispatcher.dispatches[0]['character_id'] == 'char_a'
        assert '书店静读区' in dispatcher.dispatches[0]['content']
    finally: await db.close()


@pytest.mark.asyncio
async def test_report_routes_to_initiator_user_dm_not_target_dm(tmp_path):
    db,svc,model,timeline,dispatcher=await setup(tmp_path)
    try:
        await db.set_config('user_room_id','home_char_a_bedroom')
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='去问问她在哪',transport='phone')
        assert result['report_status']=='sent'
        report=result['report_message']
        assert report['room_key']=='phone:dm:char_a' and report['sender_id']=='char_a'
        assert report['visible_char_ids']==['char_a']
        assert not await timeline.list_messages(room_key='phone:dm:char_b')
        again=await svc.get_scene(result['scene_id'])
        assert again['report_message']['id']==report['id']
        assert len((await svc.list_scenes()))==1
        records = await db.fetchall("SELECT * FROM proactive_records WHERE intent='directed_scene_report'")
        assert len(records) == 1
        assert records[0]['character_id'] == 'char_a'
    finally: await db.close()


@pytest.mark.asyncio
async def test_same_room_auto_and_face_to_face_report(tmp_path):
    db,svc,model,timeline,dispatcher=await setup(tmp_path,same=True)
    try:
        # 用户同在房间：当面对话写入房间时间线，无需转告汇报
        await db.set_config('user_room_id','home_living')
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她画册好不好看')
        assert result['transport']=='in_person'
        assert all(m['channel']=='in_person' and m['room_key']=='room:home_living' and m['room_id']=='home_living' for m in result['messages'])
        assert result['report_status']=='sent'
        assert '无需转告' in result['report_reason']
        assert result['report_message'] is None

        # 验证后续进入该房间，时间线中保留有她们两人的发言记录
        room_msgs = await timeline.list_messages(room_key='room:home_living')
        assert len(room_msgs) >= 2
        assert [m['sender_id'] for m in room_msgs[-2:]] == ['char_a', 'char_b']
    finally: await db.close()


@pytest.mark.asyncio
async def test_same_room_user_away_reports_via_dm(tmp_path):
    db,svc,model,timeline,dispatcher=await setup(tmp_path,same=True)
    try:
        # 用户在其他房间：对话写入房间时间线，A 通过私聊主动发消息汇报
        await db.set_config('user_room_id','home_char_a_bedroom')
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她画册好不好看')
        assert result['transport']=='in_person'
        assert all(m['channel']=='in_person' and m['room_key']=='room:home_living' and m['room_id']=='home_living' for m in result['messages'])
        assert result['report_status']=='sent'
        assert result['report_message'] is not None
        assert result['report_message']['channel']=='phone'
        assert result['report_message']['room_key']=='phone:dm:char_a'
        assert len(dispatcher.dispatches) == 1
    finally: await db.close()


@pytest.mark.asyncio
async def test_asleep_target_waits_then_resumes_without_duplicate_question(tmp_path):
    db,svc,model,timeline,dispatcher=await setup(tmp_path)
    try:
        await db.execute_write("UPDATE character_states SET sleep_state='asleep' WHERE character_id='char_b'")
        first=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪里',transport='phone')
        assert first['status']=='waiting' and len(first['messages'])==1
        assert first['messages'][0]['sender_id']=='char_a'
        assert (await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id='char_b'"))[0]=='asleep'
        await svc.resume_scene(first['scene_id'])
        assert len((await svc.get_scene(first['scene_id']))['messages'])==1
        await db.execute_write("UPDATE character_states SET sleep_state='awake' WHERE character_id='char_b'")
        await svc.resume_scene(first['scene_id'])
        done=await svc.get_scene(first['scene_id'])
        assert done['status']=='completed' and len(done['messages'])==2
        assert done['report_status']=='sent'
        await svc.resume_scene(first['scene_id'])
        assert len((await svc.get_scene(first['scene_id']))['messages'])==2
    finally: await db.close()


@pytest.mark.asyncio
async def test_failed_second_turn_preserves_question_without_false_report(tmp_path):
    db,svc,_,_,_=await setup(tmp_path,Model(fail_at=2))
    try:
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪',transport='phone')
        assert result['status']=='failed' and len(result['messages'])==1
        assert result['report_message'] is None
    finally: await db.close()


@pytest.mark.asyncio
async def test_report_push_failure_updates_status_accurately(tmp_path):
    failing_dispatcher = FakeDispatcher(ok=False, channel="ntfy", error="ntfy HTTP 500: internal error")
    db,svc,_,_,_=await setup(tmp_path,dispatcher=failing_dispatcher)
    try:
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪',transport='phone')
        assert result['status']=='completed'
        assert result['report_status']=='failed'
        assert 'ntfy 通知失败（HTTP 500）' in result['report_reason']
        assert result['report_message'] is not None
    finally: await db.close()


@pytest.mark.asyncio
async def test_source_is_idempotent_and_recall_stops_stale_reply(tmp_path):
    db,svc,model,timeline,_=await setup(tmp_path)
    try:
        source=await timeline.append_message(channel='phone',room_key='phone:dm:char_a',sender_type='user',sender_id='user',visible_char_ids=['char_a'],content='问问苏晴在哪')
        async def recall(kw,n):
            if n==2: await db.execute_write("UPDATE timeline_messages SET recalled_at='2026-12-23T00:00:00Z' WHERE id=?",(source['id'],))
        model.during=recall
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive=source['content'],transport='phone',source_message_id=source['id'],source_room_key=source['room_key'])
        assert result['status']=='failed' and len(result['messages'])==1 and result['report_message'] is None
    finally: await db.close()


@pytest.mark.asyncio
async def test_source_idempotency_and_always_report_policy(tmp_path):
    db,svc,model,timeline,dispatcher=await setup(tmp_path)
    try:
        source=await timeline.append_message(channel='phone',room_key='phone:dm:char_a',sender_type='user',sender_id='user',visible_char_ids=['char_a'],content='问问苏晴在哪')
        args=dict(initiator_id='char_a',target_id='char_b',directive=source['content'],transport='phone',source_message_id=source['id'],source_room_key=source['room_key'])
        first=await svc.create_scene(**args)
        calls=len(model.calls)
        second=await svc.create_scene(**args)
        assert first['scene_id']==second['scene_id'] and len(model.calls)==calls==3
        assert first['report_status']=='sent'
        assert len(dispatcher.dispatches) == 1
    finally: await db.close()


@pytest.mark.asyncio
async def test_location_race_rejects_old_face_to_face_response(tmp_path):
    db,svc,model,_,_=await setup(tmp_path,same=True)
    try:
        async def move(kw,n):
            if n==2: await db.execute_write("UPDATE character_states SET room_id='bookstore_reading' WHERE character_id='char_b'")
        model.during=move
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='当面聊两句',transport='in_person')
        assert result['status']=='failed' and len(result['messages'])==1
    finally: await db.close()


@pytest.mark.asyncio
async def test_natural_recognizer_negative_and_positive(tmp_path):
    db,svc,model,_,_=await setup(tmp_path)
    try:
        assert await svc.recognize('早上好',source_character_ids=['char_a'],source_room_key='room:home_living') is None
        assert len(model.calls)==0
        spec=await svc.recognize('你帮我打听一下苏晴在哪里',source_character_ids=['char_a'],source_room_key='room:home_living')
        assert spec['transport']=='phone' and spec['target_id']=='char_b'
        async def hypothesis(**kw):
            return SimpleNamespace(content='{"directed":false,"confidence":0.99}',trace_id='h')
        model.complete=hypothesis
        assert await svc.recognize('如果你去问她会怎么样？',source_character_ids=['char_a'],source_room_key='room:home_living') is None
    finally: await db.close()


@pytest.mark.asyncio
async def test_world_boundary_and_busy_pair(tmp_path):
    db,svc,_,_,_=await setup(tmp_path)
    try:
        await db.execute_write("UPDATE character_states SET sleep_state='asleep' WHERE character_id='char_b'")
        first=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪',transport='phone')
        with pytest.raises(AppError):
            await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='再问她在哪',transport='phone')
        await db.set_config('active_world_id','other_world')
        with pytest.raises(AppError):await svc.get_scene(first['scene_id'])
        assert await svc.list_scenes()==[]
    finally: await db.close()


@pytest.mark.asyncio
async def test_cancelled_scene_does_not_save_inflight_reply(tmp_path):
    db,svc,model,_,_=await setup(tmp_path)
    try:
        async def stop(kw,n):
            if n==2: await svc.cancel_scene(kw['manifest']['scene_id'])
        model.during=stop
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪',transport='phone')
        assert result['status']=='cancelled' and len(result['messages'])==1
        assert result['report_message'] is None
    finally: await db.close()


@pytest.mark.asyncio
async def test_explicit_wake_uses_rest_gate_and_wake_hold(tmp_path):
    from app.world.rest_gate import RestGate
    db,svc,_,_,_=await setup(tmp_path)
    try:
        svc.rest_gate=RestGate(db=db,settings=svc.settings)
        await db.execute_write("UPDATE character_states SET sleep_state='asleep' WHERE character_id='char_b'")
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='叫醒她问一下',transport='phone',wake_target=True)
        assert result['status']=='completed'
        assert (await db.fetchone("SELECT sleep_state FROM character_states WHERE character_id='char_b'"))[0]=='awake'
        hold=await db.get_config('in_person_manual_wake_timestamps',{})
        assert 'char_b' in hold
    finally: await db.close()


def test_http_chat_natural_delegation_uses_scene_and_optional_report(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import create_app
    monkeypatch.setenv('RP_TOWN_DISABLE_SCHEDULER','1')
    async def seed():
        db,svc,_,_,_=await setup(tmp_path)
        await db.set_config('user_room_id','home_living')
        cfg=svc.settings
        await db.close()
        return cfg
    cfg=asyncio.run(seed())
    app=create_app(cfg)
    model=Model()
    with TestClient(app) as client:
        assert client.get('/api/backstage/scenes').status_code==401
        login=client.post('/api/auth/login',json={'password':cfg.admin_password})
        assert login.status_code==200
        app.state.container.directed_scene_service.llm_client=model
        response=client.post('/api/chat/send',json={
            'channel':'in_person','room_key':'room:home_living','room_id':'home_living',
            'visible_char_ids':['char_a'],'content':'你帮我问问苏晴现在在哪里'})
        assert response.status_code==200
        assert 'user_saved' in response.text and 'done' in response.text
        listing=client.get('/api/backstage/scenes').json()['scenes']
        assert len(listing)==1 and listing[0]['status']=='completed'
        scene=client.get('/api/backstage/scenes/'+listing[0]['scene_id']).json()
        assert [m['sender_id'] for m in scene['messages']]==['char_a','char_b']
        # 异地苏晴在书店：走 phone 交流，完成后 A 私聊汇报，由于当前房间是 room:home_living，不在当前 SSE 重复推私聊
        assert client.get('/api/chat/timeline',params={'room_key':'phone:dm:char_b'}).json()['messages']==[]
        assert [c['manifest']['source'] for c in model.calls]==[
            'directed_scene_intent','directed_scene_turn','directed_scene_turn','directed_scene_report_narrate']


@pytest.mark.asyncio
async def test_move_transport_updates_schedule_moves_and_records_receipts(tmp_path):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    db,svc,_,_,_=await setup(tmp_path)
    try:
        from app.world.schedule_service import ScheduleService
        svc.schedule_service=ScheduleService(db=db,settings=svc.settings,llm_client=None)
        class InstantTransit:
            def __init__(self):
                self.walks=[]
            def get_transit(self,cid):
                return None
            async def start_walk(self,cid,from_rid,to_rid,**kw):
                self.walks.append((cid,from_rid,to_rid,kw))
                return None
        transit=InstantTransit()
        svc.transit_service=transit
        now=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
        d_str=now.date().isoformat()
        async with db.write_transaction() as conn:
            for cid,rid,locked in (('char_a','home_living',0),('char_b','bookstore_reading',1)):
                await conn.execute(
                    "INSERT INTO schedule_slots (character_id,local_date,hour,start_minute,duration_minutes,room_id,activity,detail_note,companion_with_json,status,execution_receipt,source,locked_by_user,updated_at) "
                    "VALUES (?,?,?,0,60,?,'原计划','','[]','planned',NULL,'daily_gen',?,'2026-12-23T00:00:00Z')",
                    (cid,d_str,now.hour,rid,locked),
                )
        result=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='去书店找她聊聊',transport='move',destination_room_id='bookstore_reading')
        assert result['status']=='completed'
        assert transit.walks and transit.walks[0][:3]==('char_a','home_living','bookstore_reading')
        a_state=await db.fetchone("SELECT room_id,activity_basis FROM character_states WHERE character_id='char_a'")
        assert a_state['room_id']=='bookstore_reading' and a_state['activity_basis']=='confirmed'
        bucket=now.minute//15*15
        a_seg=await db.fetchone("SELECT room_id,status,execution_receipt,source FROM schedule_slots WHERE character_id='char_a' AND local_date=? AND hour=? AND start_minute=?",(d_str,now.hour,bucket))
        assert a_seg['room_id']=='bookstore_reading' and a_seg['status']=='completed' and a_seg['source']=='peer_interaction'
        assert result['scene_id'] in (a_seg['execution_receipt'] or '')
        b_seg=await db.fetchone("SELECT activity,locked_by_user FROM schedule_slots WHERE character_id='char_b' AND local_date=? AND hour=?",(d_str,now.hour))
        assert b_seg['activity']=='原计划' and b_seg['locked_by_user']==1
        revs=await db.fetchall("SELECT character_id,trigger_type FROM schedule_revisions")
        assert [(r['character_id'],r['trigger_type']) for r in revs]==[('char_a','peer_interaction')]
    finally: await db.close()


@pytest.mark.asyncio
async def test_cancel_completed_scene_is_noop_and_phone_peer_isolation(tmp_path):
    from app.chat.timeline_service import format_phone_channel_label
    from app.world.backstage_service import BackstageService
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    db,svc,_,timeline,_=await setup(tmp_path)
    try:
        res=await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪',transport='phone')
        assert res['status']=='completed' and res['report_status']=='sent'
        after_cancel=await svc.cancel_scene(res['scene_id'])
        assert after_cancel['status']=='completed' and after_cancel['report_status']=='sent'
        assert format_phone_channel_label('phone:peer:'+res['scene_id'])=='同伴手机私聊'
        hist_a=await timeline.get_visible_history_for_character('char_a')
        hist_b=await timeline.get_visible_history_for_character('char_b')
        assert len(hist_a)==3 and len(hist_b)==2
        assert await timeline.get_phone_channel_summaries() is not None
        summary_keys={s['room_key'] for s in await timeline.get_phone_channel_summaries()}
        assert not any(k.startswith('phone:peer:') for k in summary_keys)
        same_res=await setup_same_backstage(db,svc)
        assert same_res['transport'] == 'in_person'
        assert all(m['channel'] == 'in_person' and m['room_key'] == 'room:home_living' for m in same_res['messages'])
    finally: await db.close()


async def setup_same_backstage(db,svc):
    await db.execute_write("UPDATE character_states SET room_id='home_living' WHERE character_id='char_b'")
    return await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='当面问候一下',transport='in_person')


@pytest.mark.asyncio
async def test_recognizer_validates_room_and_wake_target(tmp_path):
    db,svc,model,_,_=await setup(tmp_path)
    try:
        async def fake_intent(**kw):
            return SimpleNamespace(content=json.dumps({
                'directed':True,'confidence':0.92,'initiator_id':'char_a','target_id':'char_b',
                'transport':'move','destination_room_id':'nonexistent_room','wake_target':True
            }),trace_id='i1')
        model.complete=fake_intent
        spec=await svc.recognize('叫醒苏晴去书店找她',source_character_ids=['char_a'],source_room_key='room:home_living')
        assert spec is not None
        assert spec['destination_room_id'] is None
        assert spec['wake_target'] is True
    finally: await db.close()


def test_object_parses_prose_wrapped_json_and_search_excludes_phone_peer(tmp_path,monkeypatch):
    from app.world.directed_scene_service import _object
    from fastapi.testclient import TestClient
    from app.main import create_app
    monkeypatch.setenv('RP_TOWN_DISABLE_SCHEDULER','1')
    parsed=_object('好的，结果如下：\n{"content":"你好","continue":false}\n完毕')
    assert parsed=={'content':'你好','continue':False}
    async def seed():
        db,svc,_,_,_=await setup(tmp_path)
        cfg=svc.settings
        await svc.create_scene(initiator_id='char_a',target_id='char_b',directive='问她在哪',transport='phone')
        await db.close()
        return cfg
    cfg=asyncio.run(seed())
    app=create_app(cfg)
    with TestClient(app) as client:
        assert client.post('/api/auth/login',json={'password':cfg.admin_password}).status_code==200
        hits=client.get('/api/chat/search',params={'q':'书店静读区'}).json()['messages']
        assert not any(m['room_key'].startswith('phone:peer:') for m in hits)

@pytest.mark.asyncio
async def test_directed_scene_persists_thought_content_and_natural_narrate(tmp_path):
    db, svc, model, timeline, dispatcher = await setup(tmp_path)
    try:
        res = await svc.create_scene(initiator_id='char_a', target_id='char_b', directive='问问她在哪', transport='phone')
        assert res['status'] == 'completed'
        msgs = res['messages']
        assert len(msgs) == 2
        assert msgs[0]['thought_content'] == '心里嘀咕了一下'
        assert msgs[1]['thought_content'] == '想着继续看书'
        rep = res['report_message']
        assert rep is not None
        assert '我问过苏晴啦' in rep['content']
        assert '完整对话可以在小剧场回看' not in rep['content']
    finally:
        await db.close()
