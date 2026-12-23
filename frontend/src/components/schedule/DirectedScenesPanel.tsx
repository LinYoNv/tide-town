import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Clock, Loader2, MapPin, MessageCircle, RefreshCw, Users, X } from 'lucide-react';
import { Link } from 'react-router-dom';
import { StorybookAvatar } from '../StorybookAvatar';
import { cancelDirectedScene, getDirectedScene, listDirectedScenes, type DirectedScene, type DirectedSceneDetail } from '../../lib/directedScenes';
import { townWs } from '../../lib/ws';
import type { Character } from '../../lib/types';
import { useAppStore } from '../../stores/appStore';

const states = { running: '交流中', waiting: '等待醒来或回复', completed: '交流结束', failed: '交流中断', cancelled: '已结束委托' };
const reportStates = { pending: '尚未决定是否转告', sent: '已告诉你', withheld: '未主动转告', failed: '汇报未送达' };
const transports = { phone: '手机私聊', in_person: '同房当面', move: '前往后当面聊' };
const FOCUS_RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const SAGE_FOCUS_RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4C6E5A]';

export function DirectedScenesPanel({
  charMap,
  charNameMap,
  resolveLocationLabel,
}: {
  charMap: Map<string, Character>;
  charNameMap: Map<string, string>;
  resolveLocationLabel: (roomId?: string | null, placeName?: string | null, roomName?: string | null) => string;
}) {
  const worldId = useAppStore((s) => s.activeWorld?.id);
  const [scenes, setScenes] = useState<DirectedScene[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<DirectedSceneDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState('');
  const [detailError, setDetailError] = useState('');
  const generation = useRef(0);
  const detailGeneration = useRef(0);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;

  const reload = useCallback(async () => {
    const seq = ++generation.current;
    setLoading(true);
    try {
      const list = await listDirectedScenes();
      if (seq === generation.current) { setScenes(list); setError(''); }
    } catch {
      if (seq === generation.current) setError('角色交流记录加载失败，请重试。');
    } finally { if (seq === generation.current) setLoading(false); }
  }, []);

  const loadDetail = useCallback(async (id: string) => {
    const seq = ++detailGeneration.current;
    setDetailLoading(true); setDetailError('');
    try {
      const result = await getDirectedScene(id);
      if (seq === detailGeneration.current) setDetail(result);
    } catch {
      if (seq === detailGeneration.current) setDetailError('对话明细加载失败，请刷新重试。');
    } finally { if (seq === detailGeneration.current) setDetailLoading(false); }
  }, []);

  useEffect(() => {
    setScenes([]); setSelected(null); setDetail(null); setDetailError('');
    void reload();
    return () => { ++generation.current; ++detailGeneration.current; };
  }, [worldId, reload]);
  useEffect(() => townWs.subscribeTypes(['backstage.directed.updated', 'backstage.directed.created'], (msg) => {
    void reload();
    if (selectedRef.current && (!msg.scene_id || msg.scene_id === selectedRef.current)) void loadDetail(selectedRef.current);
  }), [reload, loadDetail]);
  useEffect(() => {
    if (!scenes.some((s) => s.status === 'running' || s.status === 'waiting')) return;
    const id = window.setInterval(() => {
      void reload();
      if (selectedRef.current) void loadDetail(selectedRef.current);
    }, 15000);
    return () => window.clearInterval(id);
  }, [scenes, reload, loadDetail]);

  async function stop(id: string) {
    try { await cancelDirectedScene(id); await reload(); if (selectedRef.current === id) await loadDetail(id); }
    catch { setError('结束委托失败，请重试。'); }
  }
  function toggle(id: string) {
    if (selected === id) {
      ++detailGeneration.current;
      setSelected(null);
      setDetail(null);
    } else {
      setSelected(id);
      setDetail(null);
      void loadDetail(id);
    }
  }
  const name = (id: string) => charNameMap.get(id) || '角色';
  const actor = (id: string) => charMap.get(id);

  return (
    <section data-testid="directed-scenes" className="space-y-3.5 min-w-0" aria-label="你委托的角色交流">
      <div className="rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] px-3.5 sm:px-4 py-3 flex flex-wrap items-center justify-between gap-2.5 min-w-0">
        <div className="flex items-center gap-2.5 min-w-0 flex-1">
          <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center shrink-0">
            <MessageCircle className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <h2 className="text-sm font-bold text-[#2C2520]">你委托的角色交流</h2>
              <span className="px-2 py-0.5 rounded-full bg-[#FAF6F0] border border-[#E8E0D5] text-[10px] font-semibold text-[#6E6259] tabular-nums">{scenes.length} 段交流</span>
            </div>
            <p className="text-[11px] text-[#7D7067] leading-snug">同房交流会直接留存房间时间线；若你不在该房间，发起角色交流完会主动私聊提醒你。</p>
          </div>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => { void reload(); if (selected) void loadDetail(selected); }}
          aria-label="刷新角色交流"
          className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-full bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259] disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
        </button>
      </div>

      {error && <p role="alert" className="rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</p>}
      {loading && scenes.length === 0 ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4" aria-busy="true" aria-label="正在加载角色交流">
          {[1, 2].map((n) => <div key={n} className="h-36 rounded-3xl bg-[#FFFDFA] border border-[#EAE1D3] motion-safe:animate-pulse" />)}
        </div>
      ) : !error && scenes.length === 0 ? (
        <div className="rounded-3xl bg-[#FFFDFA] border border-dashed border-[#DFD2C0] p-7 sm:p-9 text-center space-y-3">
          <div className="w-11 h-11 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] mx-auto flex items-center justify-center"><MessageCircle className="w-5 h-5" aria-hidden="true" /></div>
          <div className="space-y-1.5">
            <h3 className="text-sm font-bold text-[#2C2520]">还没有你委托的角色交流</h3>
            <p className="text-xs text-[#6E6259] leading-relaxed max-w-md mx-auto">直接在聊天里自然地说出委托即可，例如：“你帮我问问莉莉丝现在在哪里。”异地会用手机联系，同房则会当面交流。</p>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start min-w-0">
          {scenes.map((scene, idx) => {
            const initiator = actor(scene.initiator_id);
            const target = actor(scene.target_id);
            const expanded = selected === scene.scene_id;
            const location = resolveLocationLabel(scene.room_id);
            return (
              <article
                key={scene.scene_id}
                data-testid={`directed-scene-${scene.scene_id}`}
                className={`${idx >= 2 ? 'tide-cv-item' : ''} rounded-3xl bg-[#FFFDFA] border border-[#EAE1D3] p-4 space-y-3 shadow-[0_3px_14px_rgba(44,37,32,0.03)] min-w-0`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#EFE8DC] min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F3D8CC] text-[#A6573D] text-[11px] font-semibold">
                      <MessageCircle className="w-3 h-3" aria-hidden="true" />{transports[scene.transport]}
                    </span>
                    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[11px] font-semibold ${scene.status === 'completed' ? 'bg-[#ECF4EE] border-[#D5E6D9] text-[#355A44]' : scene.status === 'failed' || scene.status === 'cancelled' ? 'bg-[#F5EFE6] border-[#E8E0D5] text-[#6E6259]' : 'bg-[#FAF6F0] border-[#E8E0D5] text-[#7A6239]'}`}>
                      {states[scene.status]}
                    </span>
                    {scene.room_id && scene.transport !== 'phone' && (
                      <Link to={`/room/${encodeURIComponent(scene.room_id)}`} className={`inline-flex items-center gap-1 max-w-full px-2 py-0.5 rounded-full bg-[#ECF4EE] hover:bg-[#DCECE1] text-[#355A44] text-[11px] font-semibold motion-safe:transition-colors ${SAGE_FOCUS_RING}`}>
                        <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" /><span className="truncate">{location}</span><ArrowUpRight className="w-2.5 h-2.5 shrink-0 opacity-65" aria-hidden="true" />
                      </Link>
                    )}
                  </div>
                  <span className="inline-flex items-center gap-1 text-[11px] text-[#8C7F74] tabular-nums shrink-0"><Clock className="w-3 h-3" aria-hidden="true" />{new Date(scene.created_at).toLocaleString('zh-CN')}</span>
                </div>

                <div className="flex items-center gap-2.5 min-w-0">
                  {initiator ? <StorybookAvatar char={initiator} size={34} moodWhisper={initiator.mood_whisper} /> : <span className="w-[34px] h-[34px] rounded-full bg-[#FCEEE8] text-[#B35B3D] flex items-center justify-center text-sm font-bold">{name(scene.initiator_id).slice(0, 1)}</span>}
                  <span className="text-sm font-bold text-[#3F3630] truncate">{name(scene.initiator_id)}</span>
                  <span className="text-[#B39A85] text-sm" aria-hidden="true">→</span>
                  {target ? <StorybookAvatar char={target} size={34} moodWhisper={target.mood_whisper} /> : <span className="w-[34px] h-[34px] rounded-full bg-[#ECF4EE] text-[#355A44] flex items-center justify-center text-sm font-bold">{name(scene.target_id).slice(0, 1)}</span>}
                  <span className="text-sm font-bold text-[#3F3630] truncate">{name(scene.target_id)}</span>
                  <span className={`ml-auto shrink-0 px-2 py-0.5 rounded-full border text-[10px] font-medium ${scene.report_status === 'sent' ? 'bg-[#ECF4EE] border-[#D5E6D9] text-[#355A44]' : 'bg-[#FAF6F0] border-[#E8E0D5] text-[#6E6259]'}`}>{reportStates[scene.report_status]}</span>
                </div>

                <div className="rounded-2xl border border-[#F0E6DA] bg-[#FAF7F2] px-3 py-2.5">
                  <p className="text-[10px] font-semibold tracking-wide text-[#9A8270] mb-1">你的委托</p>
                  <p className="text-xs text-[#5A4F47] leading-relaxed whitespace-pre-wrap break-words">{scene.directive}</p>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <button
                    type="button"
                    aria-expanded={expanded}
                    onClick={() => toggle(scene.scene_id)}
                    className={`inline-flex items-center gap-1.5 rounded-full border border-[#E8D9C9] bg-white hover:bg-[#FAF7F2] px-3 py-1.5 font-semibold text-[#8C5B44] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                  >
                    <MessageCircle className="w-3.5 h-3.5" aria-hidden="true" />{expanded ? '收起对话' : '查看她们说了什么'}
                  </button>
                  {(scene.status === 'running' || scene.status === 'waiting') && (
                    <button type="button" onClick={() => void stop(scene.scene_id)} className={`inline-flex items-center gap-1 rounded-full px-3 py-1.5 text-[#8B5144] hover:bg-[#FCEEE8] font-medium cursor-pointer ${FOCUS_RING}`}>
                      <X className="w-3.5 h-3.5" aria-hidden="true" />结束委托
                    </button>
                  )}
                </div>
                {scene.error && <p className="text-[11px] text-[#9A6520] rounded-xl bg-[#FFF7E8] px-3 py-2">{scene.error}</p>}

                {expanded && (
                  <div className="rounded-2xl border border-[#ECE4D8] bg-[#FAF7F2] p-3 space-y-3">
                    {detailLoading && <div className="flex items-center gap-2 text-xs text-[#7D7067]" role="status"><Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />正在加载对话…</div>}
                    {detailError && <p className="text-xs text-red-700" role="alert">{detailError}</p>}
                    {detail?.scene_id === scene.scene_id && <>
                      <div className="space-y-2.5 min-w-0">
                        {detail.messages.map((message) => {
                          const speaker = actor(message.sender_id);
                          return (
                            <div key={message.id || message.seq} className="flex items-start gap-2.5 min-w-0">
                              {speaker ? <div className="shrink-0 mt-0.5"><StorybookAvatar char={speaker} size={28} moodWhisper={speaker.mood_whisper} /></div> : <div className="w-7 h-7 rounded-full bg-[#FCEEE8] text-[#B35B3D] text-[11px] font-bold flex items-center justify-center shrink-0 mt-0.5">{name(message.sender_id).slice(0, 1)}</div>}
                              <div className="min-w-0 flex-1 space-y-0.5">
                                <div className="flex items-center gap-2 text-[11px]"><span className="font-semibold text-[#3F3630] truncate">{name(message.sender_id)}</span><span className="text-[#9C8F84] tabular-nums shrink-0">{new Date(message.created_at).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })}</span></div>
                                {message.thought_content && (
                                  <div className="rounded-xl bg-[#F6F1EB] px-2.5 py-1 text-[11px] text-[#7D7067] italic leading-snug whitespace-pre-wrap break-words border-l-2 border-[#D8C7B5]">
                                    内心：{message.thought_content}
                                  </div>
                                )}
                                <div className="rounded-2xl rounded-tl-sm bg-white border border-[#ECE4D8] px-3 py-2 text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">{message.content}</div>
                              </div>
                            </div>
                          );
                        })}
                        {!detail.messages.length && <p className="text-xs text-[#7D7067]">尚无已保存的对话。</p>}
                      </div>
                      <div className="border-t border-[#EAE2D7] pt-2.5">
                        <div className="flex items-start gap-2">
                          {initiator ? <StorybookAvatar char={initiator} size={24} moodWhisper={initiator.mood_whisper} /> : <span className="w-6 h-6 rounded-full bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-bold flex items-center justify-center">{name(scene.initiator_id).slice(0, 1)}</span>}
                          <div className="min-w-0 flex-1">
                            <p className="text-[11px] font-semibold text-[#6E594B]">汇报情况</p>
                            <p className="text-[11px] text-[#7D7067] leading-relaxed">{reportStates[detail.report_status]}{detail.report_reason ? `：${detail.report_reason}` : ''}</p>
                            {detail.report_message && <div className="mt-1.5 rounded-2xl rounded-tl-sm bg-white border border-[#ECE4D8] px-3 py-2 text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">{detail.report_message.content}</div>}
                          </div>
                        </div>
                      </div>
                    </>}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
