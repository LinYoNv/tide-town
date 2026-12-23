import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  ChevronRight,
  Clock,
  Loader2,
  MapPin,
  MessageCircle,
  RefreshCw,
  Send,
  X,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { StorybookAvatar } from '../StorybookAvatar';
import {
  cancelDirectedScene,
  formatSceneClockTime,
  formatSceneTimeStamp,
  getDirectedScene,
  isActiveDirectedSceneStatus,
  listDirectedScenes,
  resolveReportBadgeLabel,
  resolveSceneStatusLabel,
  resolveTransportLabel,
  type DirectedScene,
  type DirectedSceneDetail,
} from '../../lib/directedScenes';
import { townWs } from '../../lib/ws';
import type { Character } from '../../lib/types';
import { useAppStore } from '../../stores/appStore';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const SAGE_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4C6E5A]';

const ACTIVE_POLL_INTERVAL_MS = 15_000;
const WS_RELOAD_DEBOUNCE_MS = 250;

export interface DirectedScenesPanelProps {
  charMap: Map<string, Character>;
  charNameMap: Map<string, string>;
  resolveLocationLabel: (
    roomId?: string | null,
    placeName?: string | null,
    roomName?: string | null,
  ) => string;
  onScenesCountChange?: (count: number) => void;
}

function getStatusPillClass(status: string): string {
  if (status === 'completed') {
    return 'bg-[#ECF4EE] border-[#CFE0D5] text-[#355A44]';
  }
  if (status === 'running' || status === 'waiting') {
    return 'bg-[#FDF6E9] border-[#E8D2AA] text-[#6E4B16]';
  }
  return 'bg-[#F5EFE6] border-[#E4D9CB] text-[#5A4F47]';
}

function getReportPillClass(reportStatus: string): string {
  if (reportStatus === 'sent') {
    return 'bg-[#ECF4EE] border-[#CFE0D5] text-[#355A44]';
  }
  if (reportStatus === 'failed') {
    return 'bg-[#FDF0EF] border-[#F3C4C1] text-[#9E2F2A]';
  }
  return 'bg-[#FAF6F0] border-[#E4D9CB] text-[#5A4F47]';
}

export function DirectedScenesPanel({
  charMap,
  charNameMap,
  resolveLocationLabel,
  onScenesCountChange,
}: DirectedScenesPanelProps) {
  const worldId = useAppStore((s) => s.activeWorld?.id ?? '');
  const idPrefix = useId();

  const [scenes, setScenes] = useState<DirectedScene[]>([]);
  const [settled, setSettled] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailCache, setDetailCache] = useState<Record<string, DirectedSceneDetail>>({});
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');
  const [cancellingId, setCancellingId] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const worldIdRef = useRef(worldId);
  worldIdRef.current = worldId;
  const generationRef = useRef(0);
  const detailGenerationRef = useRef(0);
  const selectedIdRef = useRef<string | null>(selectedId);
  selectedIdRef.current = selectedId;
  const detailCacheRef = useRef(detailCache);
  detailCacheRef.current = detailCache;
  const cancellingIdRef = useRef<string | null>(null);
  const onScenesCountChangeRef = useRef(onScenesCountChange);
  onScenesCountChangeRef.current = onScenesCountChange;

  const hasActiveScenes = useMemo(
    () => scenes.some((scene) => isActiveDirectedSceneStatus(scene.status)),
    [scenes],
  );

  const sampleCharName = useMemo(() => {
    for (const ch of charMap.values()) {
      if (ch.enabled && ch.name.trim()) {
        return ch.name.trim();
      }
    }
    return '';
  }, [charMap]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      generationRef.current += 1;
      detailGenerationRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (!settled) return;
    onScenesCountChangeRef.current?.(scenes.length);
  }, [settled, scenes.length]);

  const reload = useCallback(async (silent = false) => {
    const seq = ++generationRef.current;
    if (!silent) {
      setLoading(true);
      setError('');
    }
    try {
      const list = await listDirectedScenes({ limit: 30 });
      if (!mountedRef.current || seq !== generationRef.current) return;
      setScenes(list);
      setError('');
      setSettled(true);
    } catch {
      if (!mountedRef.current || seq !== generationRef.current) return;
      setSettled(true);
      if (!silent) {
        setError('委托交流记录加载失败，请重试。');
      }
    } finally {
      if (mountedRef.current && seq === generationRef.current && !silent) {
        setLoading(false);
      }
    }
  }, []);

  const loadDetail = useCallback(async (id: string, silent = false) => {
    const seq = ++detailGenerationRef.current;
    if (!silent) {
      setDetailLoading(true);
      setDetailError('');
    }
    try {
      const result = await getDirectedScene(id);
      if (!mountedRef.current || seq !== detailGenerationRef.current) return;
      setDetailCache((prev) => ({ ...prev, [id]: result }));
      setDetailError('');
    } catch {
      if (!mountedRef.current || seq !== detailGenerationRef.current) return;
      if (!silent || !detailCacheRef.current[id]) {
        setDetailError('对话明细加载失败，请重试。');
      }
    } finally {
      if (mountedRef.current && seq === detailGenerationRef.current && !silent) {
        setDetailLoading(false);
      }
    }
  }, []);

  // Reset state cleanly when switching worlds and fetch initial list
  useEffect(() => {
    generationRef.current += 1;
    detailGenerationRef.current += 1;
    setScenes([]);
    setSettled(false);
    setLoading(false);
    setError('');
    setSelectedId(null);
    setDetailCache({});
    setDetailLoading(false);
    setDetailError('');
    cancellingIdRef.current = null;
    setCancellingId(null);
    void reload(false);
  }, [worldId, reload]);

  // Debounced silent WS updates + reconnect silent catch-up
  useEffect(() => {
    let debounceTimer: number | null = null;
    let pendingDetailRefresh = false;

    const flushReload = () => {
      debounceTimer = null;
      const shouldRefreshDetail = pendingDetailRefresh;
      pendingDetailRefresh = false;
      void reload(true);
      if (shouldRefreshDetail && selectedIdRef.current) {
        void loadDetail(selectedIdRef.current, true);
      }
    };

    const unsubWs = townWs.subscribeTypes(['backstage.directed.updated'], (msg) => {
      const eventSceneId = typeof msg.scene_id === 'string' ? msg.scene_id.trim() : '';
      if (
        selectedIdRef.current &&
        (!eventSceneId || eventSceneId === selectedIdRef.current)
      ) {
        pendingDetailRefresh = true;
      }
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
      }
      debounceTimer = window.setTimeout(flushReload, WS_RELOAD_DEBOUNCE_MS);
    });

    const unsubReconnect = townWs.onReconnect(() => {
      void reload(true);
      if (selectedIdRef.current) {
        void loadDetail(selectedIdRef.current, true);
      }
    });

    return () => {
      unsubWs();
      unsubReconnect();
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
      }
    };
  }, [reload, loadDetail]);

  // Energy-efficient 15s background polling (active scenes only) + visibilitychange pause/resume
  useEffect(() => {
    let pollTimer: number | null = null;

    const stopPolling = () => {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
    };

    const startPolling = () => {
      if (!hasActiveScenes || document.hidden || pollTimer !== null) return;
      pollTimer = window.setInterval(() => {
        if (document.hidden) return;
        void reload(true);
        if (selectedIdRef.current) {
          void loadDetail(selectedIdRef.current, true);
        }
      }, ACTIVE_POLL_INTERVAL_MS);
    };

    const handleVisibilityChange = () => {
      if (document.hidden) {
        stopPolling();
      } else {
        void reload(true);
        if (selectedIdRef.current) {
          void loadDetail(selectedIdRef.current, true);
        }
        startPolling();
      }
    };

    startPolling();
    document.addEventListener('visibilitychange', handleVisibilityChange);

    return () => {
      stopPolling();
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [hasActiveScenes, reload, loadDetail]);

  const handleCancel = useCallback(async (sceneId: string) => {
    if (cancellingIdRef.current === sceneId) return;
    const startWorldId = worldIdRef.current;
    cancellingIdRef.current = sceneId;
    setCancellingId(sceneId);
    try {
      const updated = await cancelDirectedScene(sceneId);
      if (!mountedRef.current || worldIdRef.current !== startWorldId) return;
      setError('');
      setScenes((prev) =>
        prev.map((item) => (item.scene_id === sceneId ? { ...item, ...updated } : item)),
      );
      setDetailCache((prev) => ({ ...prev, [sceneId]: updated }));
      if (selectedIdRef.current === sceneId) {
        setDetailError('');
      }
    } catch {
      if (!mountedRef.current || worldIdRef.current !== startWorldId) return;
      setError('结束委托失败，请重试。');
    } finally {
      if (cancellingIdRef.current === sceneId) {
        cancellingIdRef.current = null;
      }
      if (mountedRef.current && worldIdRef.current === startWorldId) {
        setCancellingId((cur) => (cur === sceneId ? null : cur));
      }
    }
  }, []);

  const handleToggleDetail = useCallback(
    (sceneId: string) => {
      if (selectedIdRef.current === sceneId) {
        detailGenerationRef.current += 1;
        setSelectedId(null);
        setDetailLoading(false);
        setDetailError('');
        return;
      }
      setSelectedId(sceneId);
      setDetailError('');
      const hasCached = Boolean(detailCacheRef.current[sceneId]);
      setDetailLoading(!hasCached);
      void loadDetail(sceneId, hasCached);
    },
    [loadDetail],
  );

  const handleManualRefresh = useCallback(() => {
    void reload(false);
    if (selectedIdRef.current) {
      void loadDetail(selectedIdRef.current, false);
    }
  }, [reload, loadDetail]);

  const getCharName = (id: string) => charNameMap.get(id) || '角色';
  const getChar = (id: string) => charMap.get(id);

  // Content-first noise reduction: when empty and settled without error, show a compact single-row guidance strip
  // so the offline backstage theater below remains visible on first mobile screen.
  if (settled && !error && scenes.length === 0) {
    const exampleCopy = sampleCharName
      ? `如「你帮我问问 ${sampleCharName} 现在在哪里」`
      : '如「你帮我问问小伙伴现在在哪里」或「你去客厅找同伴聊聊」';

    return (
      <section data-testid="directed-scenes" className="min-w-0">
        <div
          data-testid="directed-scenes-empty-strip"
          className="rounded-2xl border border-[#D4E3D9] bg-[#F6FBF7] px-3.5 sm:px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 min-w-0"
        >
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <div className="w-7 h-7 rounded-xl bg-[#E9F2EC] border border-[#CFE0D5] text-[#3F6B54] flex items-center justify-center shrink-0">
              <Send className="w-3.5 h-3.5" aria-hidden="true" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 min-w-0">
                <h2 className="text-xs font-bold text-[#2C2520] shrink-0">你委托的定向互动</h2>
                <p className="text-xs text-[#5A4F47] leading-snug break-words min-w-0">
                  在聊天中自然托付即可（{exampleCopy}）；同房当面聊，异地手机联系。
                </p>
              </div>
            </div>
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={handleManualRefresh}
            aria-label="刷新委托交流"
            className={`min-w-9 min-h-9 inline-flex items-center justify-center p-1.5 rounded-full bg-white hover:bg-[#ECF4EE] border border-[#D4E3D9] text-[#3F6B54] disabled:opacity-55 motion-safe:transition-colors cursor-pointer shrink-0 ${SAGE_FOCUS_RING}`}
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`}
              aria-hidden="true"
            />
          </button>
        </div>
      </section>
    );
  }

  return (
    <section data-testid="directed-scenes" className="space-y-3.5 min-w-0">
      {/* Compact Header Toolbar — Sage Green accent to distinguish from terracotta offline backstage below */}
      <div className="rounded-2xl border border-[#DCE8DF] bg-[#FFFDFA] px-3.5 sm:px-4 py-3 flex flex-wrap items-center justify-between gap-2.5 min-w-0">
        <div className="flex items-center gap-2.5 min-w-0 flex-1">
          <div className="w-8 h-8 rounded-xl bg-[#E9F2EC] border border-[#CFE0D5] text-[#3F6B54] flex items-center justify-center shrink-0">
            <Send className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <h2 className="text-sm font-bold text-[#2C2520]">你委托的定向互动</h2>
              <span className="px-2 py-0.5 rounded-full bg-[#E9F2EC] border border-[#CFE0D5] text-[11px] font-semibold text-[#3F6B54] tabular-nums">
                {scenes.length} 段委托
              </span>
            </div>
            <p className="text-xs text-[#6E594B] leading-snug break-words">
              同房交流会直接留存在房间时间线；若你不在场，发起角色交流后会按情况私聊转告你。
            </p>
          </div>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={handleManualRefresh}
          aria-label="刷新委托交流"
          className={`min-w-9 min-h-9 inline-flex items-center justify-center p-1.5 rounded-full bg-white hover:bg-[#ECF4EE] border border-[#D4E3D9] text-[#3F6B54] disabled:opacity-55 motion-safe:transition-colors cursor-pointer shrink-0 ${SAGE_FOCUS_RING}`}
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`}
            aria-hidden="true"
          />
        </button>
      </div>

      {/* Rose-red error banner aligned with repo tokens */}
      {error && (
        <div
          role="alert"
          className="rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#9E2F2A]"
        >
          <span className="min-w-0 break-words">{error}</span>
          <button
            type="button"
            disabled={loading}
            onClick={handleManualRefresh}
            className={`min-h-9 inline-flex items-center justify-center rounded-xl border border-[#EBC4B5] bg-white hover:bg-[#FDF5F4] px-3 py-1 font-semibold text-[#9E2F2A] disabled:opacity-55 motion-safe:transition-colors cursor-pointer shrink-0 ${FOCUS_RING}`}
          >
            重试
          </button>
        </div>
      )}

      {/* Compact initial loading state before settled (minimizes layout shift if empty) */}
      {!settled && scenes.length === 0 ? (
        <div
          className="h-14 rounded-2xl bg-[#FFFDFA] border border-[#E8E0D5] motion-safe:animate-pulse"
          role="progressbar"
          aria-label="正在加载委托交流"
        />
      ) : scenes.length > 0 ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start min-w-0">
          {scenes.map((scene, idx) => {
            const initiator = getChar(scene.initiator_id);
            const target = getChar(scene.target_id);
            const initiatorName = getCharName(scene.initiator_id);
            const targetName = getCharName(scene.target_id);
            const expanded = selectedId === scene.scene_id;
            const detail = detailCache[scene.scene_id] ?? null;
            const detailPanelId = `${idPrefix}-scene-detail-${scene.scene_id}`;
            const location = resolveLocationLabel(scene.room_id);
            const createdLabel = formatSceneTimeStamp(scene.created_at);
            const isActive = isActiveDirectedSceneStatus(scene.status);
            const isCancelling = cancellingId === scene.scene_id;
            const reportLabel = resolveReportBadgeLabel(scene.report_status, scene.status);

            return (
              <article
                key={scene.scene_id}
                data-testid={`directed-scene-${scene.scene_id}`}
                className={`${idx >= 2 ? 'tide-cv-item' : ''} rounded-3xl bg-[#FFFDFA] border border-[#EAE1D3] p-4 space-y-3 shadow-[0_3px_14px_rgba(44,37,32,0.03)] min-w-0`}
              >
                {/* Card Header: transport, status, location link & timestamp */}
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#EFE8DC] min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-[#E9F2EC] border border-[#CFE0D5] text-[#355A44] text-[11px] font-semibold">
                      <Send className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span>{resolveTransportLabel(scene.transport)}</span>
                    </span>
                    <span
                      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[11px] font-semibold ${getStatusPillClass(scene.status)}`}
                    >
                      {scene.status === 'running' && (
                        <span
                          aria-hidden="true"
                          className="w-1.5 h-1.5 rounded-full bg-[#C86D4E] motion-safe:animate-pulse shrink-0"
                        />
                      )}
                      <span>{resolveSceneStatusLabel(scene.status)}</span>
                    </span>
                    {scene.room_id && scene.transport !== 'phone' && (
                      <Link
                        to={`/room/${encodeURIComponent(scene.room_id)}`}
                        aria-label={`前往场景房间：${location}`}
                        className={`inline-flex items-center gap-1 max-w-full px-2 py-0.5 rounded-full bg-[#ECF4EE] hover:bg-[#DCECE1] text-[#355A44] text-[11px] font-semibold motion-safe:transition-colors ${SAGE_FOCUS_RING}`}
                      >
                        <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                        <span className="truncate">{location}</span>
                        <ArrowUpRight className="w-2.5 h-2.5 shrink-0 opacity-75" aria-hidden="true" />
                      </Link>
                    )}
                  </div>
                  {createdLabel && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-[#6E594B] tabular-nums shrink-0">
                      <Clock className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span>{createdLabel}</span>
                    </span>
                  )}
                </div>

                {/* Participants & Report Status — wraps cleanly at 390px without cramping names */}
                <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 min-w-0">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1 min-w-0">
                    <div className="inline-flex items-center gap-1.5 min-w-0">
                      {initiator ? (
                        <StorybookAvatar
                          char={initiator}
                          size={32}
                          moodWhisper={initiator.mood_whisper}
                        />
                      ) : (
                        <span
                          aria-hidden="true"
                          className="w-8 h-8 rounded-full bg-[#FCEEE8] text-[#9C4B30] flex items-center justify-center text-xs font-bold shrink-0"
                        >
                          {initiatorName.slice(0, 1)}
                        </span>
                      )}
                      <span className="text-sm font-bold text-[#2C2520] break-words">
                        {initiatorName}
                      </span>
                    </div>

                    <span className="text-[#6E594B] text-sm shrink-0" aria-hidden="true">
                      →
                    </span>

                    <div className="inline-flex items-center gap-1.5 min-w-0">
                      {target ? (
                        <StorybookAvatar
                          char={target}
                          size={32}
                          moodWhisper={target.mood_whisper}
                        />
                      ) : (
                        <span
                          aria-hidden="true"
                          className="w-8 h-8 rounded-full bg-[#ECF4EE] text-[#355A44] flex items-center justify-center text-xs font-bold shrink-0"
                        >
                          {targetName.slice(0, 1)}
                        </span>
                      )}
                      <span className="text-sm font-bold text-[#2C2520] break-words">
                        {targetName}
                      </span>
                    </div>
                  </div>

                  <span
                    className={`shrink-0 px-2.5 py-0.5 rounded-full border text-[11px] font-medium ${getReportPillClass(scene.report_status)}`}
                  >
                    {reportLabel}
                  </span>
                </div>

                {/* User Directive (clamped to 3 lines when collapsed; full text when expanded) */}
                <div className="rounded-2xl border border-[#F0E6DA] bg-[#FAF7F2] px-3 py-2.5 min-w-0">
                  <p className="text-[11px] font-semibold tracking-wide text-[#6E594B] mb-1">
                    你的委托
                  </p>
                  <p
                    className={`text-xs text-[#433932] leading-relaxed whitespace-pre-wrap break-words ${
                      expanded ? '' : 'line-clamp-3'
                    }`}
                  >
                    {scene.directive}
                  </p>
                </div>

                {/* Actions Row — all touch targets >= 36px (min-h-9) */}
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <button
                    type="button"
                    aria-expanded={expanded}
                    aria-controls={detailPanelId}
                    aria-label={
                      expanded
                        ? `收起对话（${initiatorName}与${targetName}）`
                        : `查看对话内容（${initiatorName}与${targetName}）`
                    }
                    onClick={() => handleToggleDetail(scene.scene_id)}
                    className={`min-h-9 inline-flex items-center gap-1.5 rounded-full border border-[#E5D6C5] bg-white hover:bg-[#FAF7F2] px-3.5 py-1.5 font-semibold text-[#7A4B33] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                  >
                    <MessageCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>{expanded ? '收起对话' : '查看对话内容'}</span>
                  </button>

                  {isActive && (
                    <button
                      type="button"
                      disabled={isCancelling}
                      aria-label={`结束委托（${initiatorName}联系${targetName}）`}
                      onClick={() => void handleCancel(scene.scene_id)}
                      className={`min-h-9 inline-flex items-center gap-1 rounded-full border border-transparent hover:border-[#F3C4C1] px-3 py-1.5 text-[#9E2F2A] hover:bg-[#FDF0EF] font-semibold disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                    >
                      {isCancelling ? (
                        <Loader2
                          className="w-3.5 h-3.5 shrink-0 motion-safe:animate-spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <X className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                      <span>{isCancelling ? '正在结束…' : '结束委托'}</span>
                    </button>
                  )}
                </div>

                {/* Scene-level error message */}
                {scene.error && (
                  <p className="text-xs text-[#7A4B12] rounded-xl border border-[#ECD6B0] bg-[#FDF6E9] px-3 py-2 break-words">
                    {scene.error}
                  </p>
                )}

                {/* Expanded Detail Panel */}
                {expanded && (
                  <div
                    id={detailPanelId}
                    className="rounded-2xl border border-[#ECE4D8] bg-[#FAF7F2] p-3 space-y-3 min-w-0"
                  >
                    {detailLoading && !detail && (
                      <div
                        className="flex items-center gap-2 text-xs text-[#6E594B]"
                        role="status"
                      >
                        <Loader2
                          className="w-3.5 h-3.5 shrink-0 motion-safe:animate-spin text-[#3F6B54]"
                          aria-hidden="true"
                        />
                        <span>正在加载对话…</span>
                      </div>
                    )}

                    {detailError && (
                      <div
                        role="alert"
                        className="rounded-xl border border-[#F3C4C1] bg-[#FDF0EF] px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#9E2F2A]"
                      >
                        <span className="min-w-0 break-words">{detailError}</span>
                        <button
                          type="button"
                          disabled={detailLoading}
                          onClick={() => void loadDetail(scene.scene_id, false)}
                          className={`min-h-9 inline-flex items-center rounded-lg border border-[#EBC4B5] bg-white hover:bg-[#FDF5F4] px-2.5 py-1 font-semibold text-[#9E2F2A] disabled:opacity-55 cursor-pointer shrink-0 ${FOCUS_RING}`}
                        >
                          重试
                        </button>
                      </div>
                    )}

                    {detail && (
                      <>
                        {detail.room_id && (
                          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#EAE2D7]">
                            <span className="text-[11px] font-medium text-[#6E594B] break-words">
                              发生地点：{resolveLocationLabel(detail.room_id)}
                            </span>
                            <Link
                              to={`/room/${encodeURIComponent(detail.room_id)}`}
                              aria-label={`前往对应场景房间：${resolveLocationLabel(detail.room_id)}`}
                              className={`min-h-9 inline-flex items-center gap-1 rounded-full bg-[#E9F2EC] hover:bg-[#DCECE1] border border-[#CFE0D5] px-3 py-1 text-[11px] font-semibold text-[#355A44] motion-safe:transition-colors ${SAGE_FOCUS_RING}`}
                            >
                              <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                              <span>前往场景房间</span>
                              <ArrowUpRight className="w-3 h-3 shrink-0" aria-hidden="true" />
                            </Link>
                          </div>
                        )}

                        <div className="space-y-2.5 min-w-0">
                          {detail.messages.map((message, mIdx) => {
                            const speaker = getChar(message.sender_id);
                            const speakerName = getCharName(message.sender_id);
                            const clockLabel = formatSceneClockTime(message.created_at);
                            const thought = message.thought_content?.trim();

                            return (
                              <div
                                key={message.id || message.seq || mIdx}
                                className="flex items-start gap-2.5 min-w-0"
                              >
                                {speaker ? (
                                  <div className="shrink-0 mt-0.5">
                                    <StorybookAvatar
                                      char={speaker}
                                      size={28}
                                      moodWhisper={speaker.mood_whisper}
                                    />
                                  </div>
                                ) : (
                                  <div
                                    aria-hidden="true"
                                    className="w-7 h-7 rounded-full bg-[#FCEEE8] text-[#9C4B30] text-[11px] font-bold flex items-center justify-center shrink-0 mt-0.5"
                                  >
                                    {speakerName.slice(0, 1)}
                                  </div>
                                )}

                                <div className="min-w-0 flex-1 space-y-1">
                                  <div className="flex items-center gap-2 text-[11px] min-w-0">
                                    <span className="font-semibold text-[#2C2520] truncate">
                                      {speakerName}
                                    </span>
                                    {clockLabel && (
                                      <span className="text-[#6E594B] tabular-nums shrink-0">
                                        {clockLabel}
                                      </span>
                                    )}
                                  </div>

                                  {thought && (
                                    <details className="group rounded-xl bg-[#F4EEE4] border border-[#E5DACB] px-2.5 py-1.5 text-[11px] text-[#5A4F47]">
                                      <summary
                                        className={`cursor-pointer select-none font-medium text-[#6E594B] list-none [&::-webkit-details-marker]:hidden inline-flex items-center gap-1 rounded ${FOCUS_RING}`}
                                      >
                                        <ChevronRight
                                          className="w-3 h-3 shrink-0 motion-safe:transition-transform group-open:rotate-90"
                                          aria-hidden="true"
                                        />
                                        <span>内心独白</span>
                                      </summary>
                                      <p className="mt-1.5 pt-1.5 border-t border-[#E5DACB] italic leading-relaxed whitespace-pre-wrap break-words text-[#5A4F47]">
                                        {thought}
                                      </p>
                                    </details>
                                  )}

                                  <div className="rounded-2xl rounded-tl-sm bg-white border border-[#ECE4D8] px-3 py-2 text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                                    {message.content}
                                  </div>
                                </div>
                              </div>
                            );
                          })}

                          {detail.messages.length === 0 && (
                            <p className="text-xs text-[#6E594B]">尚无已保存的对话记录。</p>
                          )}
                        </div>

                        <div className="border-t border-[#EAE2D7] pt-2.5 min-w-0">
                          <div className="flex items-start gap-2 min-w-0">
                            {initiator ? (
                              <div className="shrink-0 mt-0.5">
                                <StorybookAvatar
                                  char={initiator}
                                  size={24}
                                  moodWhisper={initiator.mood_whisper}
                                />
                              </div>
                            ) : (
                              <span
                                aria-hidden="true"
                                className="w-6 h-6 rounded-full bg-[#FCEEE8] text-[#9C4B30] text-[10px] font-bold flex items-center justify-center shrink-0 mt-0.5"
                              >
                                {initiatorName.slice(0, 1)}
                              </span>
                            )}
                            <div className="min-w-0 flex-1 space-y-1">
                              <p className="text-[11px] font-semibold text-[#6E594B]">
                                汇报情况
                              </p>
                              <p className="text-xs text-[#5A4F47] leading-relaxed break-words">
                                {resolveReportBadgeLabel(detail.report_status, detail.status)}
                                {detail.report_reason ? `：${detail.report_reason}` : ''}
                              </p>
                              {detail.report_message && (
                                <div className="rounded-2xl rounded-tl-sm bg-white border border-[#ECE4D8] px-3 py-2 text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                                  {detail.report_message.content}
                                </div>
                              )}
                            </div>
                          </div>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      ) : null}
    </section>
  );
}

export default DirectedScenesPanel;
