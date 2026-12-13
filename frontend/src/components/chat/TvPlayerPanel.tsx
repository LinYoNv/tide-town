import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type MutableRefObject,
  type SyntheticEvent,
} from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  Captions,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Eye,
  Film,
  Link2,
  ListPlus,
  ListVideo,
  Loader2,
  Mic,
  MicOff,
  MonitorOff,
  MonitorUp,
  Pause,
  Play,
  Power,
  RotateCw,
  SkipForward,
  Sparkles,
  Trash2,
  Tv,
  Upload,
  X,
} from 'lucide-react';
import {
  closeTv,
  enqueueTvMedia,
  ingestTvLiveAudio,
  ingestTvLiveFrame,
  loadTvMedia,
  nextTvQueueItem,
  openTv,
  removeTvQueueItem,
  resolveTvMediaUrl,
  syncTvState,
  triggerTvReact,
} from '../../api/tv';
import { ApiError } from '../../lib/api';
import {
  DwellFrameGate,
  blobToBase64,
  captureVideoFrameAsJpeg,
  composeContactSheet2x2,
  computeGrayscaleMad,
  computePlaybackCaptureIntervalSec,
  formatTvTimestamp,
  getSubtitleExcerptAt,
  parseClientSubtitles,
  pickSupportedAudioRecorderMime,
  sampleVideoLuma32,
  shouldEmitInitialOpeningFrame,
  supportsDisplayMediaCapture,
  type ClientSubtitleCue,
  type ContactSheetFrame,
} from '../../lib/tvCapture';
import type {
  TvConfig,
  TvDigestStatus,
  TvMediaItem,
  TvPlaybackMode,
  TvRoomSession,
  TvSourceKind,
  TvUnderstandingLevel,
} from '../../lib/tvTypes';

export interface TvTimeReportSnapshot {
  currentTimeSec: number;
  isPlaying: boolean;
  subtitleExcerpt: string | null;
  flushLiveFrameIfStale?: () => Promise<void>;
}

export interface TvPlayerPanelProps {
  roomId: string;
  worldId?: string | null;
  session: TvRoomSession | null;
  config: TvConfig | null;
  isMobile: boolean;
  onSessionChange: (session: TvRoomSession) => void;
  onClosePanel: () => void;
  onTimeReportRef?: MutableRefObject<(() => TvTimeReportSnapshot) | null>;
}

type WebLiveFrameSourceMode = 'local' | 'screen_share' | 'direct_url';

type PanelModeTab = 'link' | 'local' | 'screen' | 'queue';

interface FeedbackBanner {
  tone: 'info' | 'success' | 'warning' | 'error';
  text: string;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

const SYNC_INTERVAL_MS = 5000;
const CAPTURE_TICK_MS = 1000;
const PLAYBACK_SAMPLE_INTERVAL_MS = 2500;
const PLAYBACK_SCENE_CHANGE_THRESHOLD = 5.5;
const MAX_CONTACT_SHEET_BUFFER = 3;
const STALE_LIVE_FRAME_MS = 10_000;
const UPLOAD_ERROR_BACKOFF_MS = 5000;
const AUDIO_SLICE_MS = 12_000;
const AUDIO_MIN_BYTES = 1024;
const AUDIO_MAX_BYTES = 1_900_000; // Backend limit is 2 MB
const LOCAL_SUBTITLE_UPLOAD_MAX_CHARS = 120_000;
const SUBTITLE_WINDOW_SEC = 12;

const UNDERSTANDING_META: Record<
  TvUnderstandingLevel,
  { label: string; badgeCls: string; dotCls: string }
> = {
  vision_and_text: {
    label: '画面 + 文本理解',
    badgeCls: 'bg-[#EEF6F0] border-[#CFE3D4] text-[#2F6843]',
    dotCls: 'bg-[#3F8A5A]',
  },
  vision_live: {
    label: '实时画面伴看',
    badgeCls: 'bg-[#FCEEE8] border-[#F0D1C2] text-[#9E4E34]',
    dotCls: 'bg-[#C86D4E]',
  },
  text_only: {
    label: '仅字幕 / 弹幕',
    badgeCls: 'bg-[#FDF5E6] border-[#EED9B3] text-[#8A5A1B]',
    dotCls: 'bg-[#C98A2E]',
  },
  metadata_only: {
    label: '仅标题简介',
    badgeCls: 'bg-[#F5EFE6] border-[#E5DACB] text-[#6E6259]',
    dotCls: 'bg-[#9C8F84]',
  },
  unavailable: {
    label: '待加载内容',
    badgeCls: 'bg-[#F5EFE6] border-[#E8E0D5] text-[#8C7F74]',
    dotCls: 'bg-[#B7AAA0]',
  },
};

const PLAYBACK_MODE_LABELS: Record<TvPlaybackMode, string> = {
  proxy_video: '代理直播',
  direct_video: '外链直播',
  local_blob: '本地秒播',
  bilibili_iframe: 'B站内嵌',
  screen_share: '同屏共享',
  metadata_only: '摘要卡片',
};

const SOURCE_KIND_LABELS: Record<TvSourceKind, string> = {
  bilibili: 'B站',
  douyin: '抖音',
  local: '本地',
  direct_url: '直链',
  screen_share: '同屏',
};

const DIGEST_STATUS_LABELS: Record<TvDigestStatus, string> = {
  idle: '就绪',
  analyzing: '正在理解视频…',
  ready: '已理解',
  degraded: '降级理解',
  failed: '理解受限',
};

function stripFileExtension(filename: string): string {
  const cleaned = filename.trim();
  const stripped = cleaned.replace(/\.[^./\\]{1,8}$/, '').trim();
  return stripped || cleaned || '本地视频';
}

function isSafeHttpUrl(url: string | null | undefined): url is string {
  return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
}

function getSafeIframeUrl(url: string | null | undefined): string | null {
  if (typeof url !== 'string') return null;
  const trimmed = url.trim();
  if (!trimmed || !/^(?:https?:\/\/|\/\/)/i.test(trimmed)) return null;
  return trimmed;
}

function describeVideoMediaError(
  code: number | undefined,
  playbackMode: TvPlaybackMode | null,
  sourceKind: TvSourceKind | null,
): string {
  if (playbackMode === 'screen_share') {
    return '共享画面预览异常，请重新开始共享标签页。';
  }
  if (playbackMode === 'local_blob' || sourceKind === 'local') {
    if (code === 3 || code === 4) {
      return '本地视频编码暂不受当前浏览器支持，可转换为 H.264 MP4 后重试。';
    }
    return '本地视频加载失败，请点击重试或重新选择文件。';
  }
  if (playbackMode === 'proxy_video') {
    if (code === 1) return '代理视频流加载被中断，请点击重试加载。';
    if (code === 2) return '代理视频流网络中断或已过期，请重试或重新加载链接。';
    if (code === 3) return '代理视频流解码失败，当前浏览器可能不支持该视频编码。';
    if (code === 4) return '代理视频流暂不可播（可能已过期或上游限流），请重试或重新加载链接。';
    return '代理视频流加载失败，请点击重试或重新加载链接。';
  }
  if (playbackMode === 'direct_video') {
    if (code === 1) return '直链视频加载被中断，请点击重试加载。';
    if (code === 2) return '直链视频网络请求失败，请确认地址可访问后重试。';
    if (code === 3) return '直链视频解码失败，当前浏览器可能不支持该编码格式。';
    if (code === 4) return '直链视频无法播放（可能受防盗链限制或格式不支持），可尝试打开原链接。';
    return '直链视频加载失败，请点击重试或打开原链接查看。';
  }
  return '视频流加载失败，请点击重试或换一个片源。';
}

function formatActionError(err: unknown, fallback: string): string {
  if (err instanceof ApiError && err.message.trim()) {
    return err.message.trim();
  }
  if (err instanceof Error && err.message.trim()) {
    return err.message.trim();
  }
  return fallback;
}

function normalizeAudioMime(mime: string): string {
  const base = mime.split(';')[0]?.trim().toLowerCase();
  if (
    base === 'audio/webm' ||
    base === 'audio/ogg' ||
    base === 'audio/mp4' ||
    base === 'audio/mpeg' ||
    base === 'audio/wav'
  ) {
    return base;
  }
  return 'audio/webm';
}

function resolveLiveFrameSourceMode(
  playbackMode: TvPlaybackMode | null,
  isScreenSharing: boolean,
): WebLiveFrameSourceMode {
  if (isScreenSharing || playbackMode === 'screen_share') {
    return 'screen_share';
  }
  if (playbackMode === 'local_blob') {
    return 'local';
  }
  return 'direct_url';
}

function buildContactSheetBatch(
  buffered: readonly ContactSheetFrame[],
  currentFrame: ContactSheetFrame,
  lastBufferedLuma: Uint8Array | null,
  currentLuma: Uint8Array,
  maxBuffered: number,
): ContactSheetFrame[] {
  const recent = buffered.slice(-maxBuffered);
  if (recent.length === 0) {
    return [currentFrame];
  }
  if (
    recent.length === 1 &&
    lastBufferedLuma &&
    computeGrayscaleMad(lastBufferedLuma, currentLuma) < PLAYBACK_SCENE_CHANGE_THRESHOLD
  ) {
    return [currentFrame];
  }
  return [...recent, currentFrame];
}

export function TvPlayerPanel({
  roomId,
  worldId,
  session,
  config,
  isMobile,
  onSessionChange,
  onClosePanel,
  onTimeReportRef,
}: TvPlayerPanelProps) {
  const canScreenShare = useMemo(() => supportsDisplayMediaCapture(), []);

  const linkInputId = useId();
  const screenLabelInputId = useId();
  const reactNoteInputId = useId();

  // UI state
  const [activeTab, setActiveTab] = useState<PanelModeTab>('link');
  const [mobileCollapsed, setMobileCollapsed] = useState(false);
  const [linkUrl, setLinkUrl] = useState('');
  const [screenAppLabel, setScreenAppLabel] = useState('');
  const [reactNote, setReactNote] = useState('');

  // Loading / busy states
  const [openingTv, setOpeningTv] = useState(false);
  const [closingTv, setClosingTv] = useState(false);
  const [loadingSource, setLoadingSource] = useState(false);
  const [enqueuingSource, setEnqueuingSource] = useState(false);
  const [reacting, setReacting] = useState(false);
  const [queueBusyId, setQueueBusyId] = useState<string | null>(null);
  const [advancingQueue, setAdvancingQueue] = useState(false);
  const [togglingAutoComment, setTogglingAutoComment] = useState(false);

  // Local playback & subtitle state
  const [localObjectUrl, setLocalObjectUrl] = useState<string | null>(null);
  const [localFileName, setLocalFileName] = useState<string | null>(null);
  const [subtitleCues, setSubtitleCues] = useState<ClientSubtitleCue[]>([]);
  const [subtitleFileName, setSubtitleFileName] = useState<string | null>(null);
  const [subtitleRawText, setSubtitleRawText] = useState<string | null>(null);
  const [activeSubtitleLine, setActiveSubtitleLine] = useState('');

  // Screen share & live capture state
  const [isScreenSharing, setIsScreenSharing] = useState(false);
  const [screenAudioStatus, setScreenAudioStatus] = useState<
    'off' | 'recording' | 'no_track' | 'unavailable'
  >('off');
  const [lastSttSnippet, setLastSttSnippet] = useState<string | null>(null);
  const [corsTainted, setCorsTainted] = useState(false);
  const [isVideoPlaying, setIsVideoPlaying] = useState(false);
  const [displayTimeSec, setDisplayTimeSec] = useState(0);
  const [displayDurationSec, setDisplayDurationSec] = useState(0);
  const [captureStatusLabel, setCaptureStatusLabel] = useState<string | null>(null);
  const [capturedFrameCount, setCapturedFrameCount] = useState(0);
  const [videoEnded, setVideoEnded] = useState(false);
  const [preferIframe, setPreferIframe] = useState(false);
  const [videoLoadError, setVideoLoadError] = useState<string | null>(null);
  const [videoRetryNonce, setVideoRetryNonce] = useState(0);

  // Inline notices
  const [feedback, setFeedback] = useState<FeedbackBanner | null>(null);
  const [sttNotice, setSttNotice] = useState<string | null>(null);

  // Imperative refs for timers, streams, and race guards
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const localVideoInputRef = useRef<HTMLInputElement | null>(null);
  const subtitleInputRef = useRef<HTMLInputElement | null>(null);
  const localObjectUrlRef = useRef<string | null>(null);
  const screenStreamRef = useRef<MediaStream | null>(null);
  const screenAudioStreamRef = useRef<MediaStream | null>(null);
  const audioRecorderRef = useRef<MediaRecorder | null>(null);
  const audioSliceTimerRef = useRef<number | null>(null);
  const audioRecordingActiveRef = useRef(false);
  const screenShareStartedAtRef = useRef<number>(0);

  const mountedRef = useRef(true);
  const roomKeyRef = useRef(`${worldId ?? ''}:${roomId}`);
  const sessionRef = useRef<TvRoomSession | null>(session);
  const configRef = useRef<TvConfig | null>(config);
  const subtitleCuesRef = useRef<ClientSubtitleCue[]>([]);
  const isScreenSharingRef = useRef(false);
  const isVideoPlayingRef = useRef(false);
  const corsTaintedRef = useRef(false);
  const syncInFlightRef = useRef(false);
  const lastSyncAtRef = useRef(0);
  const captureInFlightRef = useRef(false);
  const hasUploadedAnyFrameRef = useRef(false);
  const lastUploadedFrameAtRef = useRef(0);
  const lastUploadedLumaRef = useRef<Uint8Array | null>(null);
  const lastPlaybackSampleAtRef = useRef(0);
  const lastBufferedLumaRef = useRef<Uint8Array | null>(null);
  const lastStaticSkipAtRef = useRef(0);
  const lastFailedUploadAtRef = useRef(0);
  const accumulatedPlayMsRef = useRef(0);
  const captureSegmentStartedAtRef = useRef<number | null>(null);
  const contactSheetBufferRef = useRef<ContactSheetFrame[]>([]);
  const dwellGateRef = useRef<DwellFrameGate>(new DwellFrameGate());
  const screenAppLabelRef = useRef('');
  const prevSessionOpenRef = useRef<boolean>(Boolean(session?.is_open));
  const currentItemIdRef = useRef<string | null>(session?.current_item?.item_id ?? null);
  const preferIframeRef = useRef(false);
  const videoLoadErrorRef = useRef<string | null>(null);

  sessionRef.current = session;
  configRef.current = config;
  subtitleCuesRef.current = subtitleCues;
  isScreenSharingRef.current = isScreenSharing;
  isVideoPlayingRef.current = isVideoPlaying;
  corsTaintedRef.current = corsTainted;
  screenAppLabelRef.current = screenAppLabel;
  currentItemIdRef.current = session?.current_item?.item_id ?? null;
  preferIframeRef.current = preferIframe;
  videoLoadErrorRef.current = videoLoadError;

  const currentItem: TvMediaItem | null = session?.current_item ?? null;
  const captureIntervalSec = Math.max(3, config?.local_capture_interval_sec ?? 8);
  const localEffectiveCaptureIntervalSec = computePlaybackCaptureIntervalSec(
    'local_blob',
    captureIntervalSec,
  );
  const autoCommentEnabled = session
    ? session.auto_comment_enabled
    : Boolean(config?.auto_comment_enabled);
  const queueItems = session?.queue ?? [];

  // Derived playback mode & fallback state (declared before handlers to avoid forward refs)
  const safeIframeUrl = useMemo(
    () => getSafeIframeUrl(currentItem?.iframe_url),
    [currentItem?.iframe_url],
  );

  const isUsingIframeFallback = Boolean(
    !isScreenSharing &&
      preferIframe &&
      safeIframeUrl &&
      currentItem?.playback_mode !== 'local_blob',
  );

  const shouldRenderIframe = Boolean(
    !isScreenSharing &&
      safeIframeUrl &&
      (currentItem?.playback_mode === 'bilibili_iframe' || isUsingIframeFallback),
  );

  const effectivePlaybackMode: TvPlaybackMode | null = isScreenSharing
    ? 'screen_share'
    : isUsingIframeFallback
      ? 'bilibili_iframe'
      : currentItem?.playback_mode ?? null;

  const resolvedVideoSrc = useMemo(() => {
    if (isScreenSharing) return null;
    if (currentItem?.playback_mode === 'local_blob') {
      return localObjectUrl;
    }
    if (
      currentItem?.playback_mode === 'proxy_video' ||
      currentItem?.playback_mode === 'direct_video'
    ) {
      return resolveTvMediaUrl(currentItem.playback_url);
    }
    return null;
  }, [isScreenSharing, currentItem?.playback_mode, currentItem?.playback_url, localObjectUrl]);

  const shouldRenderVideoElement =
    !shouldRenderIframe &&
    (isScreenSharing ||
      Boolean(
        resolvedVideoSrc &&
          (effectivePlaybackMode === 'local_blob' ||
            effectivePlaybackMode === 'proxy_video' ||
            effectivePlaybackMode === 'direct_video'),
      ));

  const canToggleBilibiliIframe = Boolean(
    !isScreenSharing &&
      !localObjectUrl &&
      currentItem?.source_kind === 'bilibili' &&
      currentItem.playback_mode !== 'local_blob' &&
      currentItem.playback_mode !== 'screen_share' &&
      resolvedVideoSrc &&
      safeIframeUrl,
  );

  const videoElementKey = isScreenSharing
    ? `screen:${videoRetryNonce}`
    : `media:${videoRetryNonce}`;

  // Reconfigure DwellFrameGate (used for PC screen/tab sharing) when capture interval changes
  useEffect(() => {
    const minIntervalMs =
      computePlaybackCaptureIntervalSec('screen_share', captureIntervalSec) * 1000;
    dwellGateRef.current = new DwellFrameGate({
      sceneChangeThreshold: PLAYBACK_SCENE_CHANGE_THRESHOLD,
      dwellMs: 3500,
      minIntervalMs,
    });
  }, [captureIntervalSec, isScreenSharing]);

  const isSameActiveRoom = useCallback(
    (expectedKey: string): boolean => mountedRef.current && roomKeyRef.current === expectedKey,
    [],
  );

  const resetLiveCaptureState = useCallback((opts?: { keepUploadHistory?: boolean }) => {
    contactSheetBufferRef.current = [];
    lastBufferedLumaRef.current = null;
    lastPlaybackSampleAtRef.current = 0;
    lastStaticSkipAtRef.current = 0;
    dwellGateRef.current.reset();
    if (!opts?.keepUploadHistory) {
      hasUploadedAnyFrameRef.current = false;
      lastUploadedFrameAtRef.current = 0;
      lastUploadedLumaRef.current = null;
      lastFailedUploadAtRef.current = 0;
      accumulatedPlayMsRef.current = 0;
      captureSegmentStartedAtRef.current = null;
    }
  }, []);

  const revokeLocalObjectUrl = useCallback(() => {
    if (localObjectUrlRef.current) {
      URL.revokeObjectURL(localObjectUrlRef.current);
      localObjectUrlRef.current = null;
    }
    setLocalObjectUrl(null);
    setLocalFileName(null);
  }, []);

  const stopAudioCapture = useCallback(() => {
    audioRecordingActiveRef.current = false;
    if (audioSliceTimerRef.current !== null && typeof window !== 'undefined') {
      window.clearTimeout(audioSliceTimerRef.current);
      audioSliceTimerRef.current = null;
    }
    const recorder = audioRecorderRef.current;
    audioRecorderRef.current = null;
    if (recorder && recorder.state !== 'inactive') {
      try {
        recorder.ondataavailable = null;
        recorder.onstop = null;
        recorder.onerror = null;
        recorder.stop();
      } catch {
        // ignore recorder teardown errors
      }
    }
    screenAudioStreamRef.current = null;
  }, []);

  const stopScreenShare = useCallback(
    (reasonText?: string) => {
      stopAudioCapture();
      const stream = screenStreamRef.current;
      screenStreamRef.current = null;
      if (stream) {
        for (const track of stream.getTracks()) {
          track.onended = null;
          try {
            track.stop();
          } catch {
            // ignore track stop error
          }
        }
      }
      if (videoRef.current && videoRef.current.srcObject) {
        videoRef.current.srcObject = null;
      }
      setIsScreenSharing(false);
      setScreenAudioStatus('off');
      setCaptureStatusLabel(null);
      resetLiveCaptureState();
      if (reasonText && mountedRef.current) {
        setFeedback({ tone: 'info', text: reasonText });
      }
    },
    [stopAudioCapture, resetLiveCaptureState],
  );

  // Unmount cleanup (timers, MediaStream, MediaRecorder, ObjectURL)
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopScreenShare();
      revokeLocalObjectUrl();
    };
  }, [stopScreenShare, revokeLocalObjectUrl]);

  // Reset local playback & capture state when navigating between rooms/worlds
  useEffect(() => {
    const nextKey = `${worldId ?? ''}:${roomId}`;
    if (roomKeyRef.current === nextKey) return;
    roomKeyRef.current = nextKey;
    stopScreenShare();
    revokeLocalObjectUrl();
    setSubtitleCues([]);
    setSubtitleFileName(null);
    setSubtitleRawText(null);
    setActiveSubtitleLine('');
    setCorsTainted(false);
    setIsVideoPlaying(false);
    setDisplayTimeSec(0);
    setDisplayDurationSec(0);
    setCapturedFrameCount(0);
    setLastSttSnippet(null);
    setSttNotice(null);
    setFeedback(null);
    setVideoEnded(false);
    setPreferIframe(false);
    setVideoLoadError(null);
    resetLiveCaptureState();
  }, [roomId, worldId, stopScreenShare, revokeLocalObjectUrl, resetLiveCaptureState]);

  // Reset live capture & stop screen sharing if the TV session transitions from open -> closed externally (e.g. WS event)
  useEffect(() => {
    const isOpenNow = Boolean(session?.is_open);
    if (prevSessionOpenRef.current && !isOpenNow) {
      if (isScreenSharingRef.current) {
        stopScreenShare('房间电视已关闭，停止共享');
      }
      resetLiveCaptureState();
      setIsVideoPlaying(false);
      setCapturedFrameCount(0);
      setCaptureStatusLabel(null);
    }
    prevSessionOpenRef.current = isOpenNow;
  }, [session?.is_open, stopScreenShare, resetLiveCaptureState]);

  // Reset CORS taint flag, capture buffers, & ended banner when the loaded media item changes
  const currentItemId = currentItem?.item_id ?? null;
  const currentPlaybackUrl = currentItem?.playback_url ?? null;
  useEffect(() => {
    setCorsTainted(false);
    setVideoEnded(false);
    setCaptureStatusLabel(null);
    setCapturedFrameCount(0);
    resetLiveCaptureState();
    const video = videoRef.current;
    if (!isScreenSharingRef.current && (!video || video.paused || video.ended)) {
      setIsVideoPlaying(false);
    }
    if (session) {
      setDisplayTimeSec(session.current_time_sec || 0);
      setDisplayDurationSec(session.duration_sec || session.current_item?.duration_sec || 0);
    }
  }, [currentItemId, resetLiveCaptureState]);

  // Reset iframe fallback & video error state whenever media item, stream URL, or local video URL changes
  useEffect(() => {
    setPreferIframe(false);
    setVideoLoadError(null);
  }, [currentItemId, currentPlaybackUrl, localObjectUrl]);

  // Compute current playback telemetry for sync, react, and parent ChatRoomPage messages
  const readLivePlaybackSnapshot = useCallback((): {
    currentTimeSec: number;
    durationSec: number | null;
    isPlaying: boolean;
    subtitleExcerpt: string | null;
  } => {
    const video = videoRef.current;
    const liveSess = sessionRef.current;

    if (isScreenSharingRef.current) {
      const elapsedSec = Math.max(0, (Date.now() - screenShareStartedAtRef.current) / 1000);
      return {
        currentTimeSec: Math.round(elapsedSec * 10) / 10,
        durationSec: null,
        isPlaying: true,
        subtitleExcerpt: null,
      };
    }

    if (video && (video.currentSrc || video.srcObject)) {
      const rawTime = Number.isFinite(video.currentTime) ? Math.max(0, video.currentTime) : 0;
      const rawDuration =
        Number.isFinite(video.duration) && video.duration > 0 ? video.duration : null;
      const playing = !video.paused && !video.ended;
      const excerpt =
        getSubtitleExcerptAt(subtitleCuesRef.current, rawTime, SUBTITLE_WINDOW_SEC) || null;
      return {
        currentTimeSec: Math.round(rawTime * 10) / 10,
        durationSec: rawDuration !== null ? Math.round(rawDuration * 10) / 10 : null,
        isPlaying: playing,
        subtitleExcerpt: excerpt,
      };
    }

    const fallbackTime = Math.max(0, liveSess?.current_time_sec ?? 0);
    const fallbackDuration =
      liveSess && liveSess.duration_sec > 0 ? liveSess.duration_sec : null;
    const fallbackExcerpt =
      getSubtitleExcerptAt(subtitleCuesRef.current, fallbackTime, SUBTITLE_WINDOW_SEC) || null;
    return {
      currentTimeSec: fallbackTime,
      durationSec: fallbackDuration,
      isPlaying: Boolean(liveSess?.is_playing),
      subtitleExcerpt: fallbackExcerpt,
    };
  }, []);

  // Helper: capture current frame (optionally stitching buffered change frames into a <=60KB 2x2 contact sheet)
  // and upload to /api/tv/live/frame while holding captureInFlightRef across async steps.
  const captureAndUploadCurrentFrame = useCallback(
    async (opts: {
      video: HTMLVideoElement;
      isScreen: boolean;
      playbackMode: TvPlaybackMode | null;
      atSec: number;
      composeWithBuffer: boolean;
      markDwellGate?: boolean;
    }): Promise<boolean> => {
      if (!mountedRef.current || captureInFlightRef.current || corsTaintedRef.current) {
        return false;
      }

      const { video, isScreen, playbackMode, atSec, composeWithBuffer, markDwellGate } = opts;
      const expectedKey = roomKeyRef.current;
      const expectedItemId = currentItemIdRef.current;
      const expectedIsScreen = isScreen;

      const captured = captureVideoFrameAsJpeg(video, { maxWidth: 540, quality: 0.72 });
      if ('error' in captured) {
        if (captured.error === 'cors_tainted') {
          setCorsTainted(true);
          setCaptureStatusLabel('外链受跨域限制，仅文字伴看');
        }
        return false;
      }

      const sourceMode = resolveLiveFrameSourceMode(playbackMode, isScreen);
      const excerpt = isScreen
        ? null
        : getSubtitleExcerptAt(subtitleCuesRef.current, atSec, SUBTITLE_WINDOW_SEC) || null;
      const bufferedSnapshot = composeWithBuffer ? contactSheetBufferRef.current.slice() : [];
      const lastBufferedLumaSnapshot = lastBufferedLumaRef.current;

      const isStillSameContext = () =>
        isSameActiveRoom(expectedKey) &&
        (expectedIsScreen
          ? isScreenSharingRef.current
          : currentItemIdRef.current === expectedItemId);

      captureInFlightRef.current = true;
      try {
        let payloadDataUri = captured.dataUri;
        if (composeWithBuffer) {
          const batch = buildContactSheetBatch(
            bufferedSnapshot,
            { dataUri: captured.dataUri, atSec },
            lastBufferedLumaSnapshot,
            captured.luma32,
            MAX_CONTACT_SHEET_BUFFER,
          );
          try {
            const stitched = await composeContactSheet2x2(batch);
            if (stitched) {
              payloadDataUri = stitched;
            }
          } catch (err) {
            console.warn(
              '[TvPlayerPanel] composeContactSheet2x2 failed, falling back to single frame:',
              err,
            );
          }
        }

        if (!isStillSameContext()) {
          return false;
        }

        const updated = await ingestTvLiveFrame({
          room_id: roomId,
          world_id: worldId ?? undefined,
          image_data_uri: payloadDataUri,
          current_time_sec: Math.round(Math.max(0, atSec) * 10) / 10,
          source_mode: sourceMode,
          app_label:
            sourceMode === 'screen_share'
              ? screenAppLabelRef.current.trim() || '浏览器标签页'
              : null,
          subtitle_excerpt: excerpt,
        });

        if (!isStillSameContext()) {
          return false;
        }

        const uploadedAtMs = Date.now();
        hasUploadedAnyFrameRef.current = true;
        lastUploadedFrameAtRef.current = uploadedAtMs;
        lastUploadedLumaRef.current = new Uint8Array(captured.luma32);
        lastBufferedLumaRef.current = new Uint8Array(captured.luma32);
        lastPlaybackSampleAtRef.current = uploadedAtMs;
        lastStaticSkipAtRef.current = 0;
        lastFailedUploadAtRef.current = 0;
        if (composeWithBuffer) {
          contactSheetBufferRef.current = [];
        }
        if (markDwellGate) {
          dwellGateRef.current.markEmitted(captured.luma32, uploadedAtMs);
        }

        onSessionChange(updated);
        setCapturedFrameCount((prev) => prev + 1);
        setCaptureStatusLabel(`已同步画面 ${formatTvTimestamp(atSec)}`);
        return true;
      } catch (err) {
        console.warn('[TvPlayerPanel] ingestTvLiveFrame failed:', err);
        lastFailedUploadAtRef.current = Date.now();
        if (isStillSameContext()) {
          setCaptureStatusLabel('画面上报稍后重试');
        }
        return false;
      } finally {
        captureInFlightRef.current = false;
      }
    },
    [roomId, worldId, isSameActiveRoom, onSessionChange],
  );

  // On-demand stale-frame flush invoked before sending a chat message in a TV room
  const flushLiveFrameIfStale = useCallback(async (): Promise<void> => {
    try {
      if (!mountedRef.current || captureInFlightRef.current || corsTaintedRef.current) {
        return;
      }
      const liveSess = sessionRef.current;
      if (!liveSess?.is_open) return;

      const video = videoRef.current;
      if (!video) return;

      const isScreen = isScreenSharingRef.current;
      const playbackMode = liveSess.current_item?.playback_mode ?? null;
      const canCapturePlayback =
        isScreen ||
        (!preferIframeRef.current &&
          !videoLoadErrorRef.current &&
          (playbackMode === 'proxy_video' ||
            playbackMode === 'direct_video' ||
            (playbackMode === 'local_blob' && Boolean(localObjectUrlRef.current))));
      if (!canCapturePlayback) return;
      if (!isScreen && (video.paused || video.ended)) return;

      const nowMs = Date.now();
      if (
        hasUploadedAnyFrameRef.current &&
        nowMs - lastUploadedFrameAtRef.current < STALE_LIVE_FRAME_MS
      ) {
        return;
      }

      const atSec = isScreen
        ? Math.max(0, (nowMs - screenShareStartedAtRef.current) / 1000)
        : Math.max(0, video.currentTime || 0);

      await captureAndUploadCurrentFrame({
        video,
        isScreen,
        playbackMode,
        atSec,
        composeWithBuffer: !isScreen,
        markDwellGate: isScreen,
      });
    } catch (err) {
      console.warn('[TvPlayerPanel] flushLiveFrameIfStale failed silently:', err);
    }
  }, [captureAndUploadCurrentFrame]);

  // Expose live time reporter & stale-frame flusher to ChatRoomPage via onTimeReportRef
  useEffect(() => {
    if (!onTimeReportRef) return;
    onTimeReportRef.current = () => {
      const snap = readLivePlaybackSnapshot();
      return {
        currentTimeSec: snap.currentTimeSec,
        isPlaying: snap.isPlaying,
        subtitleExcerpt: snap.subtitleExcerpt,
        flushLiveFrameIfStale,
      };
    };
    return () => {
      onTimeReportRef.current = null;
    };
  }, [onTimeReportRef, readLivePlaybackSnapshot, flushLiveFrameIfStale]);

  // Attach screen stream to <video> whenever video element mounts or stream changes
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (isScreenSharing && screenStreamRef.current) {
      if (video.srcObject !== screenStreamRef.current) {
        video.srcObject = screenStreamRef.current;
      }
      video.muted = true;
      video.play().catch((err) => {
        console.warn('[TvPlayerPanel] Failed to autoplay screen share preview:', err);
      });
    }
  }, [isScreenSharing, videoRetryNonce, videoLoadError]);

  const pushSyncState = useCallback(
    async (opts?: {
      force?: boolean;
      isPlayingOverride?: boolean;
      autoCommentOverride?: boolean;
    }) => {
      const liveSess = sessionRef.current;
      if (!liveSess?.is_open && opts?.autoCommentOverride === undefined) return;

      const now = Date.now();
      if (!opts?.force && (syncInFlightRef.current || now - lastSyncAtRef.current < 800)) {
        return;
      }

      const expectedKey = roomKeyRef.current;
      const snap = readLivePlaybackSnapshot();
      syncInFlightRef.current = true;
      lastSyncAtRef.current = now;

      try {
        const updated = await syncTvState({
          room_id: roomId,
          world_id: worldId ?? undefined,
          current_time_sec: snap.currentTimeSec,
          duration_sec: snap.durationSec,
          is_playing: opts?.isPlayingOverride ?? snap.isPlaying,
          subtitle_excerpt: snap.subtitleExcerpt,
          ...(opts?.autoCommentOverride !== undefined
            ? { auto_comment_override: opts.autoCommentOverride }
            : {}),
        });
        if (isSameActiveRoom(expectedKey)) {
          onSessionChange(updated);
        }
      } catch (err) {
        console.warn('[TvPlayerPanel] syncTvState failed:', err);
      } finally {
        syncInFlightRef.current = false;
      }
    },
    [roomId, worldId, isSameActiveRoom, onSessionChange, readLivePlaybackSnapshot],
  );

  // Periodic 5-second sync while playing or screen-sharing
  useEffect(() => {
    if (!session?.is_open || (!isVideoPlaying && !isScreenSharing)) {
      return;
    }
    const timer = window.setInterval(() => {
      if (isScreenSharingRef.current) {
        const elapsed = Math.max(0, (Date.now() - screenShareStartedAtRef.current) / 1000);
        setDisplayTimeSec(elapsed);
      }
      void pushSyncState();
    }, SYNC_INTERVAL_MS);
    return () => {
      window.clearInterval(timer);
    };
  }, [session?.is_open, isVideoPlaying, isScreenSharing, pushSyncState]);

  // Live capture loop covering proxy_video, local_blob, direct_video, and PC screen_share
  const currentPlaybackMode = currentItem?.playback_mode ?? null;
  const videoPlaybackCaptureActive = Boolean(
    isVideoPlaying &&
      !isScreenSharing &&
      !preferIframe &&
      !videoLoadError &&
      !corsTainted &&
      shouldRenderVideoElement &&
      (currentPlaybackMode === 'proxy_video' ||
        currentPlaybackMode === 'local_blob' ||
        currentPlaybackMode === 'direct_video'),
  );
  const captureLoopActive = isScreenSharing || videoPlaybackCaptureActive;

  useEffect(() => {
    if (!captureLoopActive) return;
    const segmentStartedAtMs = Date.now();
    captureSegmentStartedAtRef.current = segmentStartedAtMs;

    const tick = async () => {
      if (!mountedRef.current || captureInFlightRef.current || corsTaintedRef.current) {
        return;
      }
      const video = videoRef.current;
      if (!video) return;

      const isScreen = isScreenSharingRef.current;
      if (!isScreen && (video.paused || video.ended)) return;

      const nowMs = Date.now();

      // Mode 1: PC Screen / Tab sharing uses DwellFrameGate (blocks rapid swiping, skips static screen)
      if (isScreen) {
        const luma = sampleVideoLuma32(video);
        if (!(luma instanceof Uint8Array)) {
          if (luma.error === 'cors_tainted') {
            setCorsTainted(true);
            setCaptureStatusLabel('外链受跨域限制，仅文字伴看');
          }
          return;
        }
        const atSec = Math.max(0, (nowMs - screenShareStartedAtRef.current) / 1000);
        setDisplayTimeSec(atSec);
        const decision = dwellGateRef.current.evaluate(luma, nowMs);
        if (!decision.shouldEmit) {
          if (decision.reason === 'still') {
            setCaptureStatusLabel('静止画面已跳过');
          } else if (decision.reason === 'wait_dwell' || decision.reason === 'scene_changed') {
            setCaptureStatusLabel('画面切换中，等待稳定…');
          }
          return;
        }
        if (nowMs - lastFailedUploadAtRef.current < UPLOAD_ERROR_BACKOFF_MS) {
          return;
        }
        await captureAndUploadCurrentFrame({
          video,
          isScreen: true,
          playbackMode: 'screen_share',
          atSec,
          composeWithBuffer: false,
        });
        return;
      }

      // Mode 2: Video playback (proxy_video / local_blob / direct_video)
      // - Samples 32x32 grayscale in memory every ~2.5s (0 network, 0 tokens)
      // - Buffers up to 3 FIFO distinct change frames (MAD >= 5.5) at 360px JPEG
      // - Emits a single <=60KB 2x2 timestamped contact sheet on opening (~3s) or periodic beat with real visual change
      const playbackMode = sessionRef.current?.current_item?.playback_mode ?? null;
      const effectiveIntervalSec = computePlaybackCaptureIntervalSec(
        playbackMode ?? 'local_blob',
        configRef.current?.local_capture_interval_sec ?? captureIntervalSec,
      );
      const intervalMs = effectiveIntervalSec * 1000;

      if (captureSegmentStartedAtRef.current === null) {
        captureSegmentStartedAtRef.current = nowMs;
      }
      const elapsedPlayMs =
        accumulatedPlayMsRef.current + Math.max(0, nowMs - captureSegmentStartedAtRef.current);

      const openingDue = shouldEmitInitialOpeningFrame({
        elapsedPlayMs,
        hasUploadedAnyFrame: hasUploadedAnyFrameRef.current,
      });
      const periodicDue =
        hasUploadedAnyFrameRef.current && nowMs - lastUploadedFrameAtRef.current >= intervalMs;
      const sampleDue = nowMs - lastPlaybackSampleAtRef.current >= PLAYBACK_SAMPLE_INTERVAL_MS;
      const periodicThrottledAfterStaticSkip =
        periodicDue &&
        !sampleDue &&
        contactSheetBufferRef.current.length === 0 &&
        nowMs - lastStaticSkipAtRef.current < PLAYBACK_SAMPLE_INTERVAL_MS;

      if (!openingDue && (!periodicDue || periodicThrottledAfterStaticSkip) && !sampleDue) {
        return;
      }

      const luma = sampleVideoLuma32(video);
      if (!(luma instanceof Uint8Array)) {
        if (luma.error === 'cors_tainted') {
          setCorsTainted(true);
          setCaptureStatusLabel('外链受跨域限制，仅文字伴看');
        }
        return;
      }

      const atSec = Math.max(0, video.currentTime || 0);
      const inErrorBackoff = nowMs - lastFailedUploadAtRef.current < UPLOAD_ERROR_BACKOFF_MS;

      if (openingDue && !inErrorBackoff) {
        await captureAndUploadCurrentFrame({
          video,
          isScreen: false,
          playbackMode,
          atSec,
          composeWithBuffer: true,
        });
        return;
      }

      if (periodicDue && !inErrorBackoff) {
        const hasBufferedChanges = contactSheetBufferRef.current.length > 0;
        const currentChangedFromLastUpload =
          !lastUploadedLumaRef.current ||
          computeGrayscaleMad(lastUploadedLumaRef.current, luma) >= PLAYBACK_SCENE_CHANGE_THRESHOLD;

        if (!hasBufferedChanges && !currentChangedFromLastUpload) {
          lastPlaybackSampleAtRef.current = nowMs;
          lastStaticSkipAtRef.current = nowMs;
          setCaptureStatusLabel('静止画面已跳过');
          return;
        }

        await captureAndUploadCurrentFrame({
          video,
          isScreen: false,
          playbackMode,
          atSec,
          composeWithBuffer: true,
        });
        return;
      }

      if (sampleDue) {
        lastPlaybackSampleAtRef.current = nowMs;
        const baselineLuma = lastBufferedLumaRef.current ?? lastUploadedLumaRef.current;
        const hasDistinctChange =
          !baselineLuma ||
          computeGrayscaleMad(baselineLuma, luma) >= PLAYBACK_SCENE_CHANGE_THRESHOLD;
        if (hasDistinctChange) {
          const subShot = captureVideoFrameAsJpeg(video, { maxWidth: 360, quality: 0.62 });
          if ('dataUri' in subShot) {
            const nextBuffer = [
              ...contactSheetBufferRef.current,
              { dataUri: subShot.dataUri, atSec },
            ];
            if (nextBuffer.length > MAX_CONTACT_SHEET_BUFFER) {
              nextBuffer.splice(0, nextBuffer.length - MAX_CONTACT_SHEET_BUFFER);
            }
            contactSheetBufferRef.current = nextBuffer;
            lastBufferedLumaRef.current = subShot.luma32;
          } else if (subShot.error === 'cors_tainted') {
            setCorsTainted(true);
            setCaptureStatusLabel('外链受跨域限制，仅文字伴看');
          }
        }
      }
    };

    const timer = window.setInterval(() => {
      void tick();
    }, CAPTURE_TICK_MS);

    return () => {
      window.clearInterval(timer);
      if (!isScreenSharingRef.current && captureSegmentStartedAtRef.current === segmentStartedAtMs) {
        accumulatedPlayMsRef.current += Math.max(0, Date.now() - segmentStartedAtMs);
        captureSegmentStartedAtRef.current = null;
      }
    };
  }, [captureLoopActive, currentItemId, captureIntervalSec, captureAndUploadCurrentFrame]);

  // Self-contained 12s audio slice loop for PC tab sharing (fresh MediaRecorder per slice so each
  // chunk carries a complete container header accepted by OpenAI/Gemini STT endpoints)
  const startAudioSliceCycle = useCallback(
    (audioStream: MediaStream, mimeType: string) => {
      if (!audioRecordingActiveRef.current || !mountedRef.current) return;
      const liveTracks = audioStream.getAudioTracks().filter((t) => t.readyState === 'live');
      if (liveTracks.length === 0) {
        setScreenAudioStatus('no_track');
        stopAudioCapture();
        return;
      }

      let recorder: MediaRecorder;
      try {
        recorder = new MediaRecorder(audioStream, { mimeType });
      } catch (err) {
        console.warn('[TvPlayerPanel] MediaRecorder initialization failed:', err);
        setScreenAudioStatus('unavailable');
        setSttNotice('当前浏览器暂不支持录制标签页音轨，已自动走纯画面模式');
        stopAudioCapture();
        return;
      }

      audioRecorderRef.current = recorder;
      const chunks: Blob[] = [];
      const sliceStartedAt = Date.now();
      const expectedKey = roomKeyRef.current;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunks.push(ev.data);
        }
      };

      recorder.onerror = (ev) => {
        console.warn('[TvPlayerPanel] MediaRecorder error during audio slice:', ev);
      };

      recorder.onstop = () => {
        const blob = new Blob(chunks, { type: mimeType });
        const sliceDurSec = Math.max(1, Math.round((Date.now() - sliceStartedAt) / 1000));
        const currentAtSec = Math.max(0, (Date.now() - screenShareStartedAtRef.current) / 1000);

        if (blob.size >= AUDIO_MIN_BYTES && blob.size <= AUDIO_MAX_BYTES) {
          void (async () => {
            try {
              const base64 = await blobToBase64(blob);
              if (!base64 || !isSameActiveRoom(expectedKey)) return;
              const res = await ingestTvLiveAudio({
                room_id: roomId,
                world_id: worldId ?? undefined,
                audio_base64: base64,
                mime_type: normalizeAudioMime(mimeType),
                current_time_sec: Math.round(currentAtSec * 10) / 10,
                duration_sec: sliceDurSec,
                source_mode: 'screen_share',
                app_label: screenAppLabelRef.current.trim() || '浏览器标签页',
              });
              if (!isSameActiveRoom(expectedKey)) return;
              if (res.session) {
                onSessionChange(res.session);
              }
              if (res.status === 'unavailable') {
                setScreenAudioStatus('unavailable');
                setSttNotice(res.reason || '语音转文字未配置，已切换为纯画面伴看模式');
                stopAudioCapture();
              } else if (res.status === 'ok' && res.text.trim()) {
                setLastSttSnippet(res.text.trim());
                setSttNotice(null);
              }
            } catch (err) {
              console.warn('[TvPlayerPanel] ingestTvLiveAudio failed:', err);
            }
          })();
        } else if (blob.size > AUDIO_MAX_BYTES) {
          console.warn(
            `[TvPlayerPanel] Skipping oversized audio slice (${blob.size} bytes > ${AUDIO_MAX_BYTES})`,
          );
        }

        // Start next 12s cycle if screen sharing & STT are still active
        if (audioRecordingActiveRef.current && isSameActiveRoom(expectedKey)) {
          startAudioSliceCycle(audioStream, mimeType);
        }
      };

      try {
        recorder.start();
        audioSliceTimerRef.current = window.setTimeout(() => {
          audioSliceTimerRef.current = null;
          if (recorder.state === 'recording') {
            try {
              recorder.stop();
            } catch {
              // ignore stop race
            }
          }
        }, AUDIO_SLICE_MS);
      } catch (err) {
        console.warn('[TvPlayerPanel] Failed to start MediaRecorder slice:', err);
        stopAudioCapture();
      }
    },
    [roomId, worldId, isSameActiveRoom, onSessionChange, stopAudioCapture],
  );

  // Actions
  const handleOpenTv = async () => {
    if (openingTv) return;
    setOpeningTv(true);
    setFeedback(null);
    const expectedKey = roomKeyRef.current;
    try {
      const updated = await openTv(roomId, worldId);
      if (isSameActiveRoom(expectedKey)) {
        onSessionChange(updated);
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({ tone: 'error', text: formatActionError(err, '打开电视失败，请稍后重试') });
      }
    } finally {
      if (mountedRef.current) setOpeningTv(false);
    }
  };

  const handleCloseTv = async () => {
    if (closingTv) return;
    setClosingTv(true);
    setFeedback(null);
    stopScreenShare();
    revokeLocalObjectUrl();
    resetLiveCaptureState();
    setIsVideoPlaying(false);
    setCapturedFrameCount(0);
    setCaptureStatusLabel(null);
    const expectedKey = roomKeyRef.current;
    try {
      const closed = await closeTv(roomId, worldId);
      if (isSameActiveRoom(expectedKey)) {
        onSessionChange(closed);
        onClosePanel();
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({ tone: 'error', text: formatActionError(err, '关闭电视失败，请重试') });
      }
    } finally {
      if (mountedRef.current) setClosingTv(false);
    }
  };

  const handleLoadOrEnqueueLink = async (enqueueOnly: boolean) => {
    const trimmed = linkUrl.trim();
    if (!trimmed) {
      setFeedback({ tone: 'warning', text: '请先粘贴 B 站 / 抖音链接、BV 号或直链视频地址' });
      return;
    }
    if (enqueueOnly) {
      if (enqueuingSource) return;
      setEnqueuingSource(true);
    } else {
      if (loadingSource) return;
      setLoadingSource(true);
    }
    setFeedback(null);
    const expectedKey = roomKeyRef.current;

    try {
      if (!enqueueOnly) {
        stopScreenShare();
        revokeLocalObjectUrl();
        resetLiveCaptureState();
        setIsVideoPlaying(false);
        setCorsTainted(false);
        setVideoEnded(false);
        setPreferIframe(false);
        setVideoLoadError(null);
        setCapturedFrameCount(0);
      }
      const payload = {
        room_id: roomId,
        world_id: worldId ?? undefined,
        url: trimmed,
        enqueue_only: enqueueOnly,
      };
      const updated = enqueueOnly ? await enqueueTvMedia(payload) : await loadTvMedia(payload);
      if (!isSameActiveRoom(expectedKey)) return;
      onSessionChange(updated);
      setLinkUrl('');
      setFeedback({
        tone: 'success',
        text: enqueueOnly ? '已加入片单队列' : `已加载：${updated.current_item?.title || '视频'}`,
      });
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({
          tone: 'error',
          text: formatActionError(err, enqueueOnly ? '加入片单失败' : '解析视频链接失败'),
        });
      }
    } finally {
      if (mountedRef.current) {
        setLoadingSource(false);
        setEnqueuingSource(false);
      }
    }
  };

  const handleLinkFormSubmit = (ev: FormEvent) => {
    ev.preventDefault();
    void handleLoadOrEnqueueLink(false);
  };

  const handleLocalVideoSelect = async (ev: ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    // Reset input value so re-selecting the same file still triggers onChange
    ev.target.value = '';
    if (!file) return;

    setFeedback(null);
    setLoadingSource(true);
    stopScreenShare();
    revokeLocalObjectUrl();
    resetLiveCaptureState();
    setIsVideoPlaying(false);
    setCorsTainted(false);
    setVideoEnded(false);
    setPreferIframe(false);
    setVideoLoadError(null);
    setCapturedFrameCount(0);
    setCaptureStatusLabel('准备采集本地画面…');

    const objectUrl = URL.createObjectURL(file);
    localObjectUrlRef.current = objectUrl;
    setLocalObjectUrl(objectUrl);
    setLocalFileName(file.name);

    const expectedKey = roomKeyRef.current;
    try {
      const updated = await loadTvMedia({
        room_id: roomId,
        world_id: worldId ?? undefined,
        source_kind: 'local',
        title: stripFileExtension(file.name),
        duration_sec: 0,
        subtitle_text: subtitleRawText
          ? subtitleRawText.slice(0, LOCAL_SUBTITLE_UPLOAD_MAX_CHARS)
          : undefined,
      });
      if (isSameActiveRoom(expectedKey)) {
        onSessionChange(updated);
        setFeedback({
          tone: 'success',
          text: `本地秒播已就绪：${stripFileExtension(file.name)}（零上传）`,
        });
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({
          tone: 'error',
          text: formatActionError(err, '注册本地视频会话失败，但本地仍可播放'),
        });
      }
    } finally {
      if (mountedRef.current) setLoadingSource(false);
    }
  };

  const handleSubtitleSelect = async (ev: ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    ev.target.value = '';
    if (!file) return;

    try {
      const raw = await file.text();
      const parsed = parseClientSubtitles(raw);
      if (parsed.length === 0) {
        setFeedback({ tone: 'warning', text: '未能从该文件解析出有效字幕，请确认为 .srt 或 .vtt 格式' });
        return;
      }
      setSubtitleCues(parsed);
      setSubtitleFileName(file.name);
      setSubtitleRawText(raw);
      setFeedback({
        tone: 'success',
        text: `已加载外挂字幕「${file.name}」（共 ${parsed.length} 条，严格按播放进度防剧透）`,
      });
    } catch (err) {
      console.warn('[TvPlayerPanel] Failed to read subtitle file:', err);
      setFeedback({ tone: 'error', text: '读取字幕文件失败，请重试' });
    }
  };

  const handleClearSubtitles = () => {
    setSubtitleCues([]);
    setSubtitleFileName(null);
    setSubtitleRawText(null);
    setActiveSubtitleLine('');
  };

  const handleStartScreenShare = async () => {
    if (!canScreenShare || loadingSource) return;
    setFeedback(null);
    setSttNotice(null);
    setLastSttSnippet(null);

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        video: {
          frameRate: { ideal: 5, max: 15 },
        },
        audio: Boolean(configRef.current?.stt_enabled),
      });
    } catch (err) {
      const errName = (err as { name?: string })?.name;
      if (errName === 'NotAllowedError' || errName === 'AbortError') {
        setFeedback({ tone: 'info', text: '已取消共享标签页' });
      } else {
        setFeedback({ tone: 'error', text: formatActionError(err, '启动屏幕共享失败') });
      }
      return;
    }

    stopScreenShare();
    revokeLocalObjectUrl();
    resetLiveCaptureState();
    setIsVideoPlaying(false);
    setCorsTainted(false);
    setVideoEnded(false);
    setPreferIframe(false);
    setVideoLoadError(null);
    setCapturedFrameCount(0);

    const videoTrack = stream.getVideoTracks()[0];
    if (!videoTrack) {
      for (const track of stream.getTracks()) track.stop();
      setFeedback({ tone: 'error', text: '未获取到可用的视频画面轨道' });
      return;
    }

    screenStreamRef.current = stream;
    screenShareStartedAtRef.current = Date.now();
    setIsScreenSharing(true);
    setCaptureStatusLabel('已连接共享画面，等待稳定…');

    videoTrack.onended = () => {
      stopScreenShare('标签页 / 屏幕共享已停止');
      void pushSyncState({ force: true, isPlayingOverride: false });
    };

    // Optional audio track capture when STT is enabled in TV config
    if (configRef.current?.stt_enabled) {
      const audioTracks = stream.getAudioTracks();
      const mimeType = pickSupportedAudioRecorderMime();
      if (audioTracks.length > 0 && mimeType) {
        const audioOnlyStream = new MediaStream(audioTracks);
        screenAudioStreamRef.current = audioOnlyStream;
        audioRecordingActiveRef.current = true;
        setScreenAudioStatus('recording');
        startAudioSliceCycle(audioOnlyStream, mimeType);
      } else if (audioTracks.length === 0) {
        setScreenAudioStatus('no_track');
        setSttNotice('未勾选共享标签页音频，当前以纯画面模式伴看');
      } else {
        setScreenAudioStatus('unavailable');
        setSttNotice('浏览器不支持音频分片编码，当前以纯画面模式伴看');
      }
    } else {
      setScreenAudioStatus('off');
    }

    const label = screenAppLabel.trim() || videoTrack.label?.trim() || '共享标签页';
    setLoadingSource(true);
    const expectedKey = roomKeyRef.current;
    try {
      const updated = await loadTvMedia({
        room_id: roomId,
        world_id: worldId ?? undefined,
        source_kind: 'screen_share',
        title: label,
        app_label: label,
      });
      if (isSameActiveRoom(expectedKey)) {
        onSessionChange(updated);
        setFeedback({ tone: 'success', text: `正在共享：${label}` });
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({
          tone: 'warning',
          text: formatActionError(err, '共享画面已开启，但同步会话信息失败'),
        });
      }
    } finally {
      if (mountedRef.current) setLoadingSource(false);
    }
  };

  const handleStopScreenShareClick = () => {
    stopScreenShare('已停止共享标签页');
    void pushSyncState({ force: true, isPlayingOverride: false });
  };

  const handleRemoveQueueItem = async (itemId: string) => {
    if (queueBusyId) return;
    setQueueBusyId(itemId);
    setFeedback(null);
    const expectedKey = roomKeyRef.current;
    try {
      const updated = await removeTvQueueItem(itemId, roomId, worldId);
      if (isSameActiveRoom(expectedKey)) {
        onSessionChange(updated);
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({ tone: 'error', text: formatActionError(err, '移除片单项失败') });
      }
    } finally {
      if (mountedRef.current) setQueueBusyId(null);
    }
  };

  const handleNextQueueItem = async () => {
    if (advancingQueue || queueItems.length === 0) return;
    setAdvancingQueue(true);
    setFeedback(null);
    stopScreenShare();
    revokeLocalObjectUrl();
    resetLiveCaptureState();
    setIsVideoPlaying(false);
    setCorsTainted(false);
    setVideoEnded(false);
    setPreferIframe(false);
    setVideoLoadError(null);
    setCapturedFrameCount(0);
    const expectedKey = roomKeyRef.current;
    try {
      const updated = await nextTvQueueItem(roomId, worldId);
      if (isSameActiveRoom(expectedKey)) {
        onSessionChange(updated);
        setFeedback({
          tone: 'success',
          text: updated.current_item
            ? `已切换下一条：${updated.current_item.title}`
            : '片单已全部播完',
        });
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({ tone: 'error', text: formatActionError(err, '切换下一条失败') });
      }
    } finally {
      if (mountedRef.current) setAdvancingQueue(false);
    }
  };

  const handleToggleAutoComment = async () => {
    if (togglingAutoComment) return;
    setTogglingAutoComment(true);
    setFeedback(null);
    try {
      await pushSyncState({ force: true, autoCommentOverride: !autoCommentEnabled });
    } finally {
      if (mountedRef.current) setTogglingAutoComment(false);
    }
  };

  const handleReactNow = async (ev?: FormEvent) => {
    if (ev) ev.preventDefault();
    if (reacting) return;
    setReacting(true);
    setFeedback(null);

    const expectedKey = roomKeyRef.current;
    const expectedItemId = currentItemIdRef.current;
    const expectedIsScreen = isScreenSharingRef.current;
    const snap = readLivePlaybackSnapshot();
    let frameDataUri: string | null = null;
    let capturedLuma: Uint8Array | null = null;
    let corsDegradedThisClick = false;

    const video = videoRef.current;
    const canAttemptCapture =
      Boolean(video) &&
      !videoLoadError &&
      !shouldRenderIframe &&
      (isScreenSharingRef.current ||
        Boolean(localObjectUrlRef.current) ||
        currentItem?.playback_mode === 'proxy_video' ||
        currentItem?.playback_mode === 'direct_video');

    if (video && canAttemptCapture && !corsTaintedRef.current) {
      const shot = captureVideoFrameAsJpeg(video, { maxWidth: 540, quality: 0.72 });
      if ('dataUri' in shot) {
        frameDataUri = shot.dataUri;
        capturedLuma = shot.luma32;
        if (!isScreenSharingRef.current && contactSheetBufferRef.current.length > 0) {
          const reactBatch = buildContactSheetBatch(
            contactSheetBufferRef.current,
            { dataUri: shot.dataUri, atSec: snap.currentTimeSec },
            lastBufferedLumaRef.current,
            shot.luma32,
            2,
          );
          if (reactBatch.length > 1) {
            try {
              const stitched = await composeContactSheet2x2(reactBatch);
              if (stitched) {
                frameDataUri = stitched;
              }
            } catch (err) {
              console.warn(
                '[TvPlayerPanel] composeContactSheet2x2 failed in handleReactNow, falling back to single frame:',
                err,
              );
            }
          }
        }
        dwellGateRef.current.markEmitted(shot.luma32, Date.now());
      } else if (shot.error === 'cors_tainted') {
        corsDegradedThisClick = true;
        setCorsTainted(true);
      }
    }

    try {
      const res = await triggerTvReact({
        room_id: roomId,
        world_id: worldId ?? undefined,
        current_time_sec: snap.currentTimeSec,
        note: reactNote.trim(),
        image_data_uri: frameDataUri,
        subtitle_excerpt: snap.subtitleExcerpt,
      });
      if (!isSameActiveRoom(expectedKey)) return;
      if (
        frameDataUri &&
        capturedLuma &&
        (expectedIsScreen
          ? isScreenSharingRef.current
          : currentItemIdRef.current === expectedItemId)
      ) {
        const reactedAtMs = Date.now();
        hasUploadedAnyFrameRef.current = true;
        lastUploadedFrameAtRef.current = reactedAtMs;
        lastUploadedLumaRef.current = new Uint8Array(capturedLuma);
        lastBufferedLumaRef.current = new Uint8Array(capturedLuma);
        lastPlaybackSampleAtRef.current = reactedAtMs;
        contactSheetBufferRef.current = [];
      }
      onSessionChange(res.session);

      if (res.status === 'triggered') {
        setReactNote('');
        const suffix = corsDegradedThisClick
          ? '（外链受跨域限制，已自动按文字摘要伴看）'
          : frameDataUri
            ? '（已附带当前这一幕画面）'
            : '';
        setFeedback({
          tone: corsDegradedThisClick ? 'warning' : 'success',
          text: `已请同屋居民一起看这一幕${suffix}`,
        });
      } else {
        setFeedback({
          tone: 'info',
          text: res.reason || '当前暂未触发伴看回应',
        });
      }
    } catch (err) {
      if (isSameActiveRoom(expectedKey)) {
        setFeedback({
          tone: 'error',
          text: formatActionError(err, '触发「看这幕」失败，请稍后再试'),
        });
      }
    } finally {
      if (mountedRef.current) setReacting(false);
    }
  };

  // Video element event handlers
  const handleVideoTimeUpdate = () => {
    const video = videoRef.current;
    if (!video || isScreenSharingRef.current) return;
    const t = Number.isFinite(video.currentTime) ? Math.max(0, video.currentTime) : 0;
    setDisplayTimeSec(t);
    if (subtitleCuesRef.current.length > 0) {
      const line = getSubtitleExcerptAt(subtitleCuesRef.current, t, 6);
      setActiveSubtitleLine((prev) => (prev === line ? prev : line));
    }
  };

  const handleVideoLoadedMetadata = () => {
    const video = videoRef.current;
    if (!video || isScreenSharingRef.current) return;
    setVideoLoadError(null);
    if (Number.isFinite(video.duration) && video.duration > 0) {
      setDisplayDurationSec(video.duration);
    }
    void pushSyncState({ force: true });
  };

  const handleVideoPlay = () => {
    setVideoLoadError(null);
    setIsVideoPlaying(true);
    setVideoEnded(false);
    void pushSyncState({ force: true, isPlayingOverride: true });
  };

  const handleVideoPause = () => {
    setIsVideoPlaying(false);
    void pushSyncState({ force: true, isPlayingOverride: false });
  };

  const handleVideoSeeked = () => {
    handleVideoTimeUpdate();
    resetLiveCaptureState({ keepUploadHistory: true });
    lastUploadedLumaRef.current = null;
    void pushSyncState({ force: true });
  };

  const handleVideoEnded = () => {
    setIsVideoPlaying(false);
    setVideoEnded(true);
    void pushSyncState({ force: true, isPlayingOverride: false });
  };

  const handleVideoError = (ev: SyntheticEvent<HTMLVideoElement>) => {
    if (!mountedRef.current) return;
    const mediaError = ev.currentTarget.error;
    const mode = effectivePlaybackMode ?? currentItem?.playback_mode ?? null;

    console.warn('[TvPlayerPanel] HTML5 video playback error:', {
      code: mediaError?.code ?? null,
      message: mediaError?.message || null,
      playback_mode: mode,
      source_kind: currentItem?.source_kind ?? null,
    });

    setIsVideoPlaying(false);

    if (
      !isScreenSharingRef.current &&
      currentItem?.source_kind === 'bilibili' &&
      safeIframeUrl &&
      !preferIframe
    ) {
      setVideoLoadError(null);
      setPreferIframe(true);
      setFeedback({
        tone: 'warning',
        text: '代理视频流加载失败，已自动切换为 B 站官方内嵌播放器（点「看这幕」仍可结合画面印象与弹幕一起聊）。',
      });
      return;
    }

    setVideoLoadError(
      describeVideoMediaError(mediaError?.code, mode, currentItem?.source_kind ?? null),
    );
  };

  const handleRetryVideoLoad = () => {
    setVideoLoadError(null);
    setVideoRetryNonce((prev) => prev + 1);
  };

  const handleToggleBilibiliIframe = () => {
    if (!canToggleBilibiliIframe) return;
    if (shouldRenderIframe) {
      setPreferIframe(false);
      setVideoLoadError(null);
      setVideoRetryNonce((prev) => prev + 1);
      setFeedback({ tone: 'info', text: '已切回代理视频流播放。' });
      return;
    }
    const wasPlaying = isVideoPlayingRef.current;
    setIsVideoPlaying(false);
    setVideoLoadError(null);
    setPreferIframe(true);
    setFeedback({
      tone: 'info',
      text: '已切换为 B 站官方内嵌播放器（点「看这幕」仍可结合画面印象与弹幕一起聊）。',
    });
    if (wasPlaying) {
      void pushSyncState({ force: true, isPlayingOverride: false });
    }
  };

  const handleToggleMiniPlayPause = () => {
    const video = videoRef.current;
    if (!video || isScreenSharing) return;
    if (video.paused) {
      video.play().catch((err) => {
        console.warn('[TvPlayerPanel] Mini bar play failed:', err);
      });
    } else {
      video.pause();
    }
  };

  // Derived visual metadata
  const resolvedCoverUrl = useMemo(
    () => resolveTvMediaUrl(currentItem?.cover_url),
    [currentItem?.cover_url],
  );

  const isLocalSessionMissingBlob =
    !isScreenSharing &&
    currentItem?.playback_mode === 'local_blob' &&
    !localObjectUrl;

  const understandingLevel: TvUnderstandingLevel =
    session?.understanding_level ?? currentItem?.understanding_level ?? 'unavailable';
  const understandingMeta = UNDERSTANDING_META[understandingLevel];
  const digestStatus: TvDigestStatus =
    session?.digest_status ?? currentItem?.digest_status ?? 'idle';

  const degradationMessages = useMemo(() => {
    const msgs: string[] = [];
    const sessionReason = session?.degradation_reason?.trim();
    const itemReason = currentItem?.degradation_reason?.trim();
    if (sessionReason) msgs.push(sessionReason);
    if (itemReason && itemReason !== sessionReason) msgs.push(itemReason);
    if (corsTainted) {
      msgs.push('当前视频外链受浏览器跨域限制，无法前端截帧，已自动降级为文字/摘要伴看。');
    }
    if (sttNotice) msgs.push(sttNotice);
    return msgs;
  }, [session?.degradation_reason, currentItem?.degradation_reason, corsTainted, sttNotice]);

  const headerTitle = isScreenSharing
    ? screenAppLabel.trim() || currentItem?.title || '正在共享标签页'
    : currentItem?.title || localFileName || '房间电视';

  const canReact = Boolean(session?.is_open && (currentItem || isScreenSharing));

  const modeTabs: Array<{ id: PanelModeTab; label: string; icon: typeof Link2; badge?: number }> =
    useMemo(() => {
      const tabs: Array<{ id: PanelModeTab; label: string; icon: typeof Link2; badge?: number }> = [
        { id: 'link', label: '贴链接', icon: Link2 },
        { id: 'local', label: '本地视频', icon: Film },
      ];
      if (canScreenShare) {
        tabs.push({ id: 'screen', label: '共享标签页', icon: MonitorUp });
      }
      tabs.push({
        id: 'queue',
        label: '片单',
        icon: ListVideo,
        badge: queueItems.length > 0 ? queueItems.length : undefined,
      });
      return tabs;
    }, [canScreenShare, queueItems.length]);

  const feedbackStyles: Record<FeedbackBanner['tone'], string> = {
    info: 'bg-[#FAF5EC] border-[#E8DEC9] text-[#5C5047]',
    success: 'bg-[#EEF6F0] border-[#CFE3D4] text-[#2B5F3D]',
    warning: 'bg-[#FDF5E6] border-[#EED9B3] text-[#855417]',
    error: 'bg-[#FDF5F4] border-[#F0C6C3] text-[#9E2F2A]',
  };

  return (
    <section
      data-testid="tv-player-panel"
      aria-label="房间电视播放器"
      className={
        isMobile
          ? 'sticky top-0 z-20 w-full max-w-full overflow-x-clip bg-[#FFFDFA] border-b border-[#E8E0D5] shadow-xs text-[#2C2520]'
          : 'flex flex-col min-w-0 w-full max-h-[calc(100dvh-6.5rem)] bg-[#FFFDFA] border border-[#E8E0D5] rounded-2xl shadow-xs overflow-hidden text-[#2C2520]'
      }
    >
      {/* Hidden file inputs (shared across mobile/desktop states) */}
      <input
        ref={localVideoInputRef}
        type="file"
        accept="video/*"
        data-testid="tv-local-video-input"
        onChange={handleLocalVideoSelect}
        className="sr-only"
      />
      <input
        ref={subtitleInputRef}
        type="file"
        accept=".srt,.vtt,text/vtt,application/x-subrip"
        data-testid="tv-subtitle-input"
        onChange={handleSubtitleSelect}
        className="sr-only"
      />

      {/* Mobile Collapsed Mini Player Bar (strictly 0 horizontal overflow at 390px) */}
      {isMobile && mobileCollapsed && (
        <div
          data-testid="tv-mobile-mini-bar"
          className="flex items-center gap-1.5 px-2.5 py-2 bg-[#FAF7F2] min-w-0 max-w-full"
        >
          <span
            className={`inline-flex items-center justify-center w-6 h-6 rounded-lg shrink-0 ${
              isVideoPlaying || isScreenSharing
                ? 'bg-[#C86D4E] text-white'
                : 'bg-[#EFE7DC] text-[#7D6E62]'
            }`}
            aria-hidden="true"
          >
            <Tv className="w-3.5 h-3.5" />
          </span>

          <div className="min-w-0 flex-1">
            <div className="text-xs font-semibold text-[#2C2520] truncate">{headerTitle}</div>
            <div className="text-[10px] text-[#7D6E62] truncate tabular-nums">
              {isScreenSharing
                ? `同屏中 · ${formatTvTimestamp(displayTimeSec)}`
                : videoLoadError
                  ? '视频加载失败 · 点击展开重试'
                  : currentItem
                    ? `${understandingMeta.label}${displayTimeSec > 0 ? ` · ${formatTvTimestamp(displayTimeSec)}` : ''}`
                    : '点击展开选择视频'}
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {shouldRenderVideoElement && !videoLoadError && !isScreenSharing && (
              <button
                type="button"
                data-testid="tv-mini-play-toggle"
                onClick={handleToggleMiniPlayPause}
                aria-label={isVideoPlaying ? '暂停播放' : '继续播放'}
                className={`inline-flex items-center justify-center w-8 h-8 rounded-lg bg-white border border-[#E5DACB] text-[#2C2520] hover:bg-[#F5EFE6] cursor-pointer ${FOCUS_RING}`}
              >
                {isVideoPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              </button>
            )}

            <button
              type="button"
              data-testid="tv-mini-react-btn"
              disabled={!canReact || reacting}
              onClick={() => void handleReactNow()}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium whitespace-nowrap cursor-pointer transition-colors ${FOCUS_RING}`}
            >
              {reacting ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>看这幕</span>
            </button>

            <button
              type="button"
              data-testid="tv-mobile-expand-btn"
              onClick={() => setMobileCollapsed(false)}
              aria-label="展开电视面板"
              className={`inline-flex items-center justify-center w-8 h-8 rounded-lg bg-white border border-[#E5DACB] text-[#6E6259] hover:text-[#2C2520] hover:bg-[#F5EFE6] cursor-pointer ${FOCUS_RING}`}
            >
              <ChevronDown className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* Expanded Header Bar (always visible on desktop, visible when expanded on mobile) */}
      {(!isMobile || !mobileCollapsed) && (
        <header className="flex items-center justify-between gap-2 px-3 py-2.5 bg-[#FAF7F2] border-b border-[#EFE8DC] min-w-0 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`inline-flex items-center justify-center w-7 h-7 rounded-xl shrink-0 ${
                session?.is_open
                  ? 'bg-[#FCEEE8] text-[#C86D4E] border border-[#F0D1C2]'
                  : 'bg-[#F2ECE3] text-[#8C7F74] border border-[#E5DACB]'
              }`}
              aria-hidden="true"
            >
              <Tv className="w-4 h-4" />
            </span>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 min-w-0">
                <h2 className="text-xs font-semibold text-[#2C2520] truncate">一起看电视</h2>
                {(isVideoPlaying || isScreenSharing) && (
                  <span
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-[#FCEEE8] text-[10px] font-medium text-[#B35B3D] shrink-0"
                    aria-label="正在播放"
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-[#C86D4E]" />
                    <span>{isScreenSharing ? '同屏中' : '播放中'}</span>
                  </span>
                )}
              </div>
              <div className="text-[11px] text-[#7D6E62] truncate tabular-nums">
                {displayDurationSec > 0
                  ? `${formatTvTimestamp(displayTimeSec)} / ${formatTvTimestamp(displayDurationSec)}`
                  : isScreenSharing
                    ? `同屏时长 ${formatTvTimestamp(displayTimeSec)}`
                    : session?.is_open
                      ? '电视已开启'
                      : '电视待机中'}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {isMobile ? (
              <button
                type="button"
                data-testid="tv-mobile-collapse-btn"
                onClick={() => setMobileCollapsed(true)}
                aria-label="折叠为迷你播放条"
                title="折叠为迷你播放条"
                className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-white border border-[#E5DACB] text-[11px] font-medium text-[#5C5047] hover:bg-[#F5EFE6] cursor-pointer ${FOCUS_RING}`}
              >
                <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
                <span>迷你条</span>
              </button>
            ) : (
              <button
                type="button"
                data-testid="tv-collapse-panel-btn"
                onClick={onClosePanel}
                aria-label="收起电视面板"
                title="暂时收起面板（保持电视开启）"
                className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] hover:bg-[#F2ECE3] cursor-pointer transition-colors ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
                <span>收起</span>
              </button>
            )}

            <button
              type="button"
              data-testid="tv-power-off-btn"
              disabled={closingTv}
              onClick={() => void handleCloseTv()}
              aria-label="关电视"
              title="关闭房间电视并停止伴看"
              className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg border border-[#E8D4CC] bg-[#FDF5F2] hover:bg-[#FCE8E0] text-[11px] font-medium text-[#A4482D] disabled:opacity-50 cursor-pointer transition-colors ${FOCUS_RING}`}
            >
              {closingTv ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Power className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>关电视</span>
            </button>
          </div>
        </header>
      )}

      {/* Main Body — kept mounted via CSS collapse on mobile mini-bar so <video> / MediaStream never drops */}
      <div
        inert={isMobile && mobileCollapsed ? true : undefined}
        aria-hidden={isMobile && mobileCollapsed ? true : undefined}
        className={
          isMobile && mobileCollapsed
            ? 'h-0 overflow-hidden opacity-0 pointer-events-none select-none'
            : isMobile
              ? 'flex flex-col min-w-0 max-h-[64dvh] overflow-y-auto tide-thin-scrollbar'
              : 'flex flex-col flex-1 min-h-0 min-w-0'
        }
      >
        {/* Mode Switch Tabs */}
        <div
          role="tablist"
          aria-label="片源切换"
          className="flex items-center gap-1 px-3 py-2 bg-[#FAF7F2]/75 border-b border-[#EFE8DC] overflow-x-auto no-scrollbar shrink-0 min-w-0"
        >
          {modeTabs.map((tab) => {
            const Icon = tab.icon;
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                data-testid={`tv-mode-tab-${tab.id}`}
                aria-selected={selected}
                onClick={() => setActiveTab(tab.id)}
                className={`shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${FOCUS_RING} ${
                  selected
                    ? 'bg-white border-[#D9B6A5] text-[#B35B3D] shadow-2xs'
                    : 'bg-transparent border-transparent text-[#6E6259] hover:text-[#2C2520] hover:bg-[#F2ECE3]'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span className="whitespace-nowrap">{tab.label}</span>
                {tab.badge !== undefined && (
                  <span className="inline-flex items-center justify-center min-w-[1.15rem] h-[1.15rem] px-1 rounded-full bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-semibold tabular-nums">
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* Scrollable Viewport + Metadata + Source Controls */}
        <div
          className={
            isMobile
              ? 'px-3 py-2.5 space-y-2.5 min-w-0'
              : 'flex-1 min-h-0 overflow-y-auto tide-thin-scrollbar px-3.5 py-3 space-y-3 min-w-0'
          }
        >
          {/* Fixed 16:9 Aspect-Ratio Video Viewport (zero CLS) */}
          <div
            data-testid="tv-video-viewport"
            className="relative w-full aspect-video rounded-xl overflow-hidden bg-[#1D1916] border border-[#E8E0D5] shadow-2xs"
          >
            {shouldRenderIframe && safeIframeUrl ? (
              <iframe
                data-testid="tv-bilibili-iframe"
                src={safeIframeUrl}
                title={currentItem?.title || 'B站视频播放器'}
                className="w-full h-full border-0 bg-[#110F0E]"
                allow="fullscreen; picture-in-picture"
                allowFullScreen
                referrerPolicy="no-referrer"
              />
            ) : shouldRenderVideoElement && videoLoadError ? (
              <div
                data-testid="tv-video-error"
                role="alert"
                className="w-full h-full flex flex-col items-center justify-center gap-2 p-3 sm:p-4 text-center bg-[#FAF7F2] text-[#2C2520] overflow-y-auto"
              >
                <span
                  className="inline-flex items-center justify-center w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F0D1C2] text-[#C86D4E] shrink-0"
                  aria-hidden="true"
                >
                  <AlertTriangle className="w-4 h-4" />
                </span>
                <div className="space-y-0.5 max-w-xs min-w-0">
                  <p className="text-xs font-semibold text-[#2C2520]">
                    {effectivePlaybackMode === 'local_blob' ? '本地视频加载失败' : '视频流加载失败'}
                  </p>
                  <p className="text-[11px] text-[#6E6259] leading-snug break-words line-clamp-3">
                    {videoLoadError}
                  </p>
                </div>
                <div className="flex flex-wrap items-center justify-center gap-1.5">
                  <button
                    type="button"
                    data-testid="tv-video-retry-btn"
                    onClick={handleRetryVideoLoad}
                    className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    <RotateCw className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>重试加载</span>
                  </button>
                  {effectivePlaybackMode === 'local_blob' ? (
                    <button
                      type="button"
                      onClick={() => localVideoInputRef.current?.click()}
                      className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-[#5C5047] text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                    >
                      <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>重新选文件</span>
                    </button>
                  ) : (
                    isSafeHttpUrl(currentItem?.source_url) && (
                      <a
                        href={currentItem.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-[#5C5047] text-xs font-medium transition-colors ${FOCUS_RING}`}
                      >
                        <span>打开原链接</span>
                        <ExternalLink className="w-3 h-3" aria-hidden="true" />
                      </a>
                    )
                  )}
                </div>
              </div>
            ) : shouldRenderVideoElement ? (
              <>
                <video
                  key={videoElementKey}
                  ref={videoRef}
                  data-testid="tv-html5-video"
                  src={isScreenSharing ? undefined : resolvedVideoSrc ?? undefined}
                  crossOrigin={
                    !isScreenSharing && currentItem?.playback_mode === 'proxy_video'
                      ? 'anonymous'
                      : undefined
                  }
                  controls={!isScreenSharing}
                  playsInline
                  muted={isScreenSharing}
                  autoPlay={isScreenSharing}
                  onTimeUpdate={handleVideoTimeUpdate}
                  onLoadedMetadata={handleVideoLoadedMetadata}
                  onPlay={handleVideoPlay}
                  onPause={handleVideoPause}
                  onSeeked={handleVideoSeeked}
                  onEnded={handleVideoEnded}
                  onError={handleVideoError}
                  className="w-full h-full object-contain bg-[#110F0E]"
                />

                {/* Overlay badge for screen sharing */}
                {isScreenSharing && (
                  <div className="absolute top-2 left-2 right-2 flex items-center justify-between gap-2 pointer-events-none">
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#1C1917]/80 text-[#FAF7F2] text-[11px] font-medium backdrop-blur-xs">
                      <span className="w-2 h-2 rounded-full bg-[#E06C4D]" />
                      <span>正在共享画面</span>
                      {screenAudioStatus === 'recording' && (
                        <span className="inline-flex items-center gap-0.5 pl-1.5 ml-0.5 border-l border-white/25 text-[#F6D5B8]">
                          <Mic className="w-3 h-3" aria-hidden="true" />
                          <span>转写中</span>
                        </span>
                      )}
                    </span>
                    <button
                      type="button"
                      onClick={handleStopScreenShareClick}
                      className={`pointer-events-auto inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#A4482D]/90 hover:bg-[#8E3C24] text-white text-[11px] font-medium cursor-pointer ${FOCUS_RING}`}
                    >
                      <MonitorOff className="w-3 h-3" aria-hidden="true" />
                      <span>停止共享</span>
                    </button>
                  </div>
                )}

                {/* Active client-side subtitle overlay (anti-spoiler) */}
                {!isScreenSharing && activeSubtitleLine && (
                  <div
                    data-testid="tv-active-subtitle"
                    className="pointer-events-none absolute inset-x-3 bottom-10 flex justify-center"
                  >
                    <span className="px-2.5 py-1 rounded-lg bg-[#1C1917]/78 text-[#FAF7F2] text-xs leading-snug text-center max-w-full line-clamp-2">
                      {activeSubtitleLine}
                    </span>
                  </div>
                )}

                {/* Post-end next-in-queue prompt */}
                {videoEnded && queueItems.length > 0 && !isScreenSharing && (
                  <div className="absolute inset-x-3 bottom-3 flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#1C1917]/88 text-[#FAF7F2] backdrop-blur-xs">
                    <span className="text-xs truncate">本条已播完，片单还有 {queueItems.length} 条</span>
                    <button
                      type="button"
                      disabled={advancingQueue}
                      onClick={() => void handleNextQueueItem()}
                      className={`shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium cursor-pointer ${FOCUS_RING}`}
                    >
                      <SkipForward className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>播下一条</span>
                    </button>
                  </div>
                )}
              </>
            ) : isLocalSessionMissingBlob ? (
              <div className="w-full h-full flex flex-col items-center justify-center gap-2.5 p-4 text-center bg-gradient-to-b from-[#2A231E] to-[#1D1815] text-[#F5EFE6]">
                <Film className="w-7 h-7 text-[#E09B7F]" aria-hidden="true" />
                <div className="space-y-1 max-w-xs">
                  <p className="text-xs font-semibold">
                    本地视频「{currentItem?.title}」需要重新选取文件
                  </p>
                  <p className="text-[11px] text-[#C8BEB3] leading-relaxed">
                    本地视频采用零上传浏览器直播，刷新页面后请重新选择原文件继续观看。
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => localVideoInputRef.current?.click()}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium cursor-pointer ${FOCUS_RING}`}
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>重新选择视频</span>
                </button>
              </div>
            ) : currentItem?.playback_mode === 'metadata_only' ? (
              <div
                data-testid="tv-metadata-card"
                className="relative w-full h-full flex flex-col justify-end p-3.5 bg-[#251F1B] text-[#FAF7F2] overflow-hidden"
              >
                {resolvedCoverUrl && (
                  <img
                    src={resolvedCoverUrl}
                    alt={currentItem.title}
                    className="absolute inset-0 w-full h-full object-cover opacity-35"
                  />
                )}
                <div className="absolute inset-0 bg-gradient-to-t from-[#191512] via-[#191512]/70 to-[#191512]/25" />
                <div className="relative z-10 space-y-1.5 min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="px-2 py-0.5 rounded-full bg-white/15 text-[10px] font-medium">
                      {SOURCE_KIND_LABELS[currentItem.source_kind]} · 摘要卡片
                    </span>
                    {currentItem.duration_sec > 0 && (
                      <span className="text-[10px] text-[#E0D6CB] tabular-nums">
                        {formatTvTimestamp(currentItem.duration_sec)}
                      </span>
                    )}
                  </div>
                  <p className="text-sm font-semibold leading-snug line-clamp-2">
                    {currentItem.title}
                  </p>
                  {currentItem.author && (
                    <p className="text-[11px] text-[#D7CCC0] truncate">UP / 作者：{currentItem.author}</p>
                  )}
                  {currentItem.description && (
                    <p className="text-[11px] text-[#CFC4B8] line-clamp-2 leading-relaxed">
                      {currentItem.description}
                    </p>
                  )}
                  {isSafeHttpUrl(currentItem.source_url) && (
                    <a
                      href={currentItem.source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className={`inline-flex items-center gap-1 text-[11px] font-medium text-[#F4BCA6] hover:text-white underline underline-offset-2 ${FOCUS_RING}`}
                    >
                      <span>在新标签页打开原视频</span>
                      <ExternalLink className="w-3 h-3" aria-hidden="true" />
                    </a>
                  )}
                </div>
              </div>
            ) : (
              /* Standby Screen */
              <div className="w-full h-full flex flex-col items-center justify-center gap-2.5 p-4 text-center bg-gradient-to-b from-[#2A231E] to-[#1D1815] text-[#F5EFE6]">
                <div className="w-10 h-10 rounded-2xl bg-white/8 border border-white/10 flex items-center justify-center">
                  <Tv className="w-5 h-5 text-[#E8A287]" aria-hidden="true" />
                </div>
                <div className="space-y-1 max-w-xs">
                  <p className="text-xs font-semibold text-[#FAF7F2]">
                    {session?.is_open ? '挑个想看的视频，一起坐下来看吧' : '房间电视正在待机'}
                  </p>
                  <p className="text-[11px] text-[#C5BBB0] leading-relaxed">
                    支持 B 站 / 抖音 / 直链链接，或零上传本地视频{canScreenShare ? '与标签页同屏' : ''}
                  </p>
                </div>
                <div className="flex flex-wrap items-center justify-center gap-1.5">
                  {!session?.is_open && (
                    <button
                      type="button"
                      disabled={openingTv}
                      onClick={() => void handleOpenTv()}
                      className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium cursor-pointer ${FOCUS_RING}`}
                    >
                      {openingTv ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <Power className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>打开电视</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setActiveTab('local');
                      localVideoInputRef.current?.click();
                    }}
                    className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white/12 hover:bg-white/20 text-[#FAF7F2] text-xs font-medium cursor-pointer ${FOCUS_RING}`}
                  >
                    <Film className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>选本地视频</span>
                  </button>
                  {canScreenShare && (
                    <button
                      type="button"
                      onClick={() => {
                        setActiveTab('screen');
                        void handleStartScreenShare();
                      }}
                      className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white/12 hover:bg-white/20 text-[#FAF7F2] text-xs font-medium cursor-pointer ${FOCUS_RING}`}
                    >
                      <MonitorUp className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>共享标签页</span>
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Title + Understanding Level & Degradation Status Capsules */}
          {(currentItem || isScreenSharing) && (
            <div className="space-y-1.5 min-w-0">
              <div className="flex items-start justify-between gap-2 min-w-0">
                <div className="min-w-0 flex-1">
                  <p
                    data-testid="tv-current-title"
                    className="text-xs font-semibold text-[#2C2520] line-clamp-1"
                    title={headerTitle}
                  >
                    {headerTitle}
                  </p>
                  {currentItem?.author && !isScreenSharing && (
                    <p className="text-[11px] text-[#8C7F74] truncate">{currentItem.author}</p>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  data-testid="tv-understanding-capsule"
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[11px] font-medium ${understandingMeta.badgeCls}`}
                >
                  <span className={`w-1.5 h-1.5 rounded-full ${understandingMeta.dotCls}`} />
                  <span>{understandingMeta.label}</span>
                </span>

                {effectivePlaybackMode && (
                  <span
                    data-testid="tv-playback-mode-capsule"
                    className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] text-[#6E6259]"
                  >
                    {PLAYBACK_MODE_LABELS[effectivePlaybackMode]}
                  </span>
                )}

                <span
                  data-testid="tv-digest-status-capsule"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] text-[#7D6E62]"
                >
                  {digestStatus === 'analyzing' && (
                    <Loader2 className="w-3 h-3 text-[#C86D4E] motion-safe:animate-spin" aria-hidden="true" />
                  )}
                  <span>{DIGEST_STATUS_LABELS[digestStatus]}</span>
                </span>

                {captureStatusLabel && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FAF5EC] border border-[#EAE0D0] text-[11px] text-[#6E6259] tabular-nums">
                    <span>{captureStatusLabel}</span>
                    {capturedFrameCount > 0 && <span>· {capturedFrameCount}帧</span>}
                  </span>
                )}

                {canToggleBilibiliIframe && (
                  <button
                    type="button"
                    data-testid="tv-toggle-iframe-btn"
                    onClick={handleToggleBilibiliIframe}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[11px] font-medium transition-colors cursor-pointer whitespace-nowrap ${FOCUS_RING} ${
                      shouldRenderIframe
                        ? 'bg-[#FCEEE8] border-[#E8B8A2] text-[#9E4E34] hover:bg-[#F8E2D7]'
                        : 'bg-white border-[#DFD3C3] text-[#5C5047] hover:bg-[#FAF7F2] hover:border-[#C86D4E]/60 hover:text-[#B35B3D]'
                    }`}
                  >
                    <ArrowLeftRight className="w-3 h-3 shrink-0" aria-hidden="true" />
                    <span>{shouldRenderIframe ? '切回代理直播' : '切官方内嵌'}</span>
                  </button>
                )}
              </div>

              {/* Honest Degradation / CORS / STT Notice */}
              {degradationMessages.length > 0 && (
                <div
                  data-testid="tv-degradation-notice"
                  role="status"
                  className="flex items-start gap-2 px-2.5 py-2 rounded-xl bg-[#FDF7EC] border border-[#EEDBB8] text-[11px] text-[#7F5219] leading-relaxed"
                >
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#C4822B]" aria-hidden="true" />
                  <div className="space-y-0.5 min-w-0">
                    {degradationMessages.map((msg, i) => (
                      <p key={i} className="break-words">
                        {msg}
                      </p>
                    ))}
                  </div>
                </div>
              )}

              {/* Concise live digest preview */}
              {session?.digest_summary &&
                session.digest_summary.replace(/^[\s\-—·•]+$/, '').trim().length >= 2 && (
                <div className="px-2.5 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] text-[11px] text-[#5C5047] leading-relaxed">
                  <span className="font-medium text-[#8C7F74] mr-1">当前画面印象：</span>
                  <span className="line-clamp-2">{session.digest_summary}</span>
                </div>
              )}

              {/* Live STT snippet when tab audio is active */}
              {lastSttSnippet && isScreenSharing && (
                <div className="flex items-start gap-1.5 px-2.5 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] text-[11px] text-[#5C5047]">
                  <Mic className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#C86D4E]" aria-hidden="true" />
                  <p className="line-clamp-2 break-words">{lastSttSnippet}</p>
                </div>
              )}
            </div>
          )}

          {/* Inline feedback toast/banner */}
          {feedback && (
            <div
              data-testid="tv-feedback-banner"
              role="status"
              className={`flex items-start justify-between gap-2 px-2.5 py-2 rounded-xl border text-xs leading-snug ${feedbackStyles[feedback.tone]}`}
            >
              <span className="break-words min-w-0">{feedback.text}</span>
              <button
                type="button"
                onClick={() => setFeedback(null)}
                aria-label="关闭提示"
                className={`shrink-0 p-0.5 rounded-md opacity-75 hover:opacity-100 cursor-pointer ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Mode Panel: Paste Link */}
          {activeTab === 'link' && (
            <form
              noValidate
              onSubmit={handleLinkFormSubmit}
              className="p-2.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-2 min-w-0"
            >
              <label htmlFor={linkInputId} className="block text-[11px] font-medium text-[#6E6259]">
                粘贴 B 站 / 抖音链接、BV 号或直链
              </label>
              <div className="flex items-center gap-1.5 min-w-0">
                <input
                  id={linkInputId}
                  type="text"
                  autoCapitalize="off"
                  autoCorrect="off"
                  spellCheck={false}
                  data-testid="tv-link-input"
                  value={linkUrl}
                  onChange={(e) => setLinkUrl(e.target.value)}
                  placeholder="粘贴 B 站 / 抖音链接、BV 号或直链..."
                  className={`flex-1 min-w-0 px-2.5 py-1.5 rounded-xl bg-white border border-[#E5DACB] text-base sm:text-xs text-[#2C2520] placeholder:text-[#A3978C] ${FOCUS_RING}`}
                />
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="submit"
                  data-testid="tv-load-link-btn"
                  disabled={loadingSource || !linkUrl.trim()}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                >
                  {loadingSource ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>立刻播放</span>
                </button>
                <button
                  type="button"
                  data-testid="tv-enqueue-link-btn"
                  disabled={enqueuingSource || !linkUrl.trim()}
                  onClick={() => void handleLoadOrEnqueueLink(true)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E5DACB] disabled:opacity-50 text-[#5C5047] text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                >
                  {enqueuingSource ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <ListPlus className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>加入片单</span>
                </button>
              </div>
              {!canScreenShare && (
                <p
                  data-testid="tv-screen-share-unsupported-hint"
                  className="text-[11px] text-[#8C7F74] leading-relaxed"
                >
                  {!isMobile && typeof window !== 'undefined' && !window.isSecureContext
                    ? 'PC 浏览器共享标签页需在 HTTPS（如 Tailscale Serve）或 localhost 安全连接下使用。'
                    : '手机端原生伴刷（抖音 / B 站）将于二期 APK 提供（当前环境不支持浏览器标签页共享）。'}
                </p>
              )}
            </form>
          )}

          {/* Mode Panel: Local Video (Zero Upload) */}
          {activeTab === 'local' && (
            <div className="p-2.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-2.5 min-w-0">
              <div className="space-y-0.5">
                <p className="text-xs font-medium text-[#2C2520]">本地视频零上传秒播</p>
                <p className="text-[11px] text-[#7D6E62] leading-relaxed">
                  视频仅在当前浏览器播放不上传服务器，每 {localEffectiveCaptureIntervalSec} 秒自动防抖抽帧并跳过静止画面。
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  data-testid="tv-pick-local-video-btn"
                  disabled={loadingSource}
                  onClick={() => localVideoInputRef.current?.click()}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                >
                  {loadingSource ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>{localFileName ? '更换本地视频' : '选择本地视频'}</span>
                </button>

                <button
                  type="button"
                  data-testid="tv-pick-subtitle-btn"
                  onClick={() => subtitleInputRef.current?.click()}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E5DACB] text-[#5C5047] text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                >
                  <Captions className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{subtitleFileName ? '更换字幕' : '外挂字幕 (.srt/.vtt)'}</span>
                </button>
              </div>

              {(localFileName || subtitleFileName) && (
                <div className="space-y-1 pt-1 border-t border-[#EFE8DC] text-[11px] text-[#6E6259]">
                  {localFileName && (
                    <div className="flex items-center gap-1.5 min-w-0">
                      <Film className="w-3.5 h-3.5 shrink-0 text-[#C86D4E]" aria-hidden="true" />
                      <span className="truncate">{localFileName}</span>
                    </div>
                  )}
                  {subtitleFileName && (
                    <div className="flex items-center justify-between gap-2 min-w-0">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Captions className="w-3.5 h-3.5 shrink-0 text-[#8C7F74]" aria-hidden="true" />
                        <span className="truncate">
                          {subtitleFileName}（{subtitleCues.length} 条）
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={handleClearSubtitles}
                        className={`shrink-0 text-[11px] text-[#9E2F2A] hover:underline cursor-pointer ${FOCUS_RING}`}
                      >
                        移除字幕
                      </button>
                    </div>
                  )}
                </div>
              )}

              {!canScreenShare && (
                <p className="text-[11px] text-[#8C7F74] leading-relaxed">
                  手机端原生伴刷将于二期 APK 提供（当前环境不支持浏览器标签页共享）。
                </p>
              )}
            </div>
          )}

          {/* Mode Panel: PC Screen / Tab Sharing (strictly hidden when unsupported) */}
          {activeTab === 'screen' && canScreenShare && (
            <div className="p-2.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-2.5 min-w-0">
              <div className="space-y-0.5">
                <p className="text-xs font-medium text-[#2C2520]">PC 共享标签页 / 窗口伴刷</p>
                <p className="text-[11px] text-[#7D6E62] leading-relaxed">
                  共享 B 站 / 抖音网页标签页，自动划走防抖与静止跳过，不浪费视觉额度。
                </p>
              </div>

              <div className="space-y-1">
                <label htmlFor={screenLabelInputId} className="block text-[11px] text-[#6E6259]">
                  正在看什么（选填）
                </label>
                <input
                  id={screenLabelInputId}
                  type="text"
                  data-testid="tv-screen-label-input"
                  value={screenAppLabel}
                  onChange={(e) => setScreenAppLabel(e.target.value)}
                  placeholder="例如：刷抖音 / 看 B 站番剧"
                  maxLength={60}
                  className={`w-full min-w-0 px-2.5 py-1.5 rounded-xl bg-white border border-[#E5DACB] text-base sm:text-xs text-[#2C2520] placeholder:text-[#A3978C] ${FOCUS_RING}`}
                />
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {!isScreenSharing ? (
                  <button
                    type="button"
                    data-testid="tv-start-screen-share-btn"
                    disabled={loadingSource}
                    onClick={() => void handleStartScreenShare()}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    {loadingSource ? (
                      <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <MonitorUp className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>开始共享标签页</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    data-testid="tv-stop-screen-share-btn"
                    onClick={handleStopScreenShareClick}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FDF5F2] hover:bg-[#FCE8E0] border border-[#E8D4CC] text-[#A4482D] text-xs font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    <MonitorOff className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>停止共享</span>
                  </button>
                )}

                <span className="inline-flex items-center gap-1 text-[11px] text-[#7D6E62]">
                  {config?.stt_enabled ? (
                    <>
                      <Mic className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                      <span>
                        {screenAudioStatus === 'recording'
                          ? '每 12 秒转写标签页音频'
                          : '弹窗勾选「共享音频」即可同步转写'}
                      </span>
                    </>
                  ) : (
                    <>
                      <MicOff className="w-3.5 h-3.5 text-[#A3978C]" aria-hidden="true" />
                      <span>纯画面模式（设置页可启用语音转文字）</span>
                    </>
                  )}
                </span>
              </div>
            </div>
          )}

          {/* Mode Panel: Queue */}
          {activeTab === 'queue' && (
            <div className="p-2.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-2 min-w-0">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-[#2C2520]">
                  待播片单（{queueItems.length}）
                </span>
                {queueItems.length > 0 && (
                  <button
                    type="button"
                    data-testid="tv-queue-next-btn"
                    disabled={advancingQueue}
                    onClick={() => void handleNextQueueItem()}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-[11px] font-medium cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    {advancingQueue ? (
                      <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <SkipForward className="w-3 h-3" aria-hidden="true" />
                    )}
                    <span>播放下一条</span>
                  </button>
                )}
              </div>

              {queueItems.length === 0 ? (
                <p className="py-2 text-[11px] text-[#8C7F74] text-center">
                  片单还是空的，可在「贴链接」里把想看的视频加入片单。
                </p>
              ) : (
                <ul className="space-y-1.5" data-testid="tv-queue-list">
                  {queueItems.map((item, idx) => (
                    <li
                      key={item.item_id}
                      className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-xl bg-white border border-[#EFE8DC] min-w-0"
                    >
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        <span className="text-[11px] font-semibold text-[#A3978C] tabular-nums shrink-0">
                          {idx + 1}.
                        </span>
                        <div className="min-w-0 flex-1">
                          <p className="text-xs font-medium text-[#2C2520] truncate">{item.title}</p>
                          <p className="text-[10px] text-[#8C7F74] truncate tabular-nums">
                            {SOURCE_KIND_LABELS[item.source_kind]}
                            {item.author ? ` · ${item.author}` : ''}
                            {item.duration_sec > 0 ? ` · ${formatTvTimestamp(item.duration_sec)}` : ''}
                          </p>
                        </div>
                      </div>
                      <button
                        type="button"
                        data-testid={`tv-queue-remove-${item.item_id}`}
                        disabled={queueBusyId === item.item_id}
                        onClick={() => void handleRemoveQueueItem(item.item_id)}
                        aria-label={`从片单移除 ${item.title}`}
                        className={`shrink-0 p-1.5 rounded-lg text-[#8C7F74] hover:text-[#9E2F2A] hover:bg-[#FDF5F4] disabled:opacity-50 cursor-pointer transition-colors ${FOCUS_RING}`}
                      >
                        {queueBusyId === item.item_id ? (
                          <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" />
                        ) : (
                          <Trash2 className="w-3.5 h-3.5" />
                        )}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* Bottom Companion Interaction Bar ("看这幕" + Optional Note + Auto-Comment Toggle) */}
        <footer className="px-3 py-2.5 bg-[#FAF7F2] border-t border-[#EFE8DC] space-y-2 shrink-0 min-w-0">
          <form onSubmit={(e) => void handleReactNow(e)} className="flex items-center gap-1.5 min-w-0">
            <label htmlFor={reactNoteInputId} className="sr-only">
              看这幕时顺便补充一句
            </label>
            <input
              id={reactNoteInputId}
              type="text"
              data-testid="tv-react-note-input"
              value={reactNote}
              onChange={(e) => setReactNote(e.target.value)}
              placeholder="顺便补充一句（选填）…"
              maxLength={140}
              disabled={!canReact || reacting}
              className={`flex-1 min-w-0 px-2.5 py-1.5 rounded-xl bg-white border border-[#E5DACB] disabled:bg-[#F5EFE6] disabled:text-[#A3978C] text-base sm:text-xs text-[#2C2520] placeholder:text-[#A3978C] ${FOCUS_RING}`}
            />
            <button
              type="submit"
              data-testid="tv-react-btn"
              disabled={!canReact || reacting}
              className={`shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium whitespace-nowrap cursor-pointer transition-colors ${FOCUS_RING}`}
            >
              {reacting ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Eye className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>看这幕</span>
            </button>
          </form>

          <div className="flex items-center justify-between gap-2 min-w-0">
            <span className="text-[11px] text-[#7D6E62] truncate">
              点「看这幕」让同屋清醒居民一起聊眼前画面
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={autoCommentEnabled}
              data-testid="tv-auto-comment-toggle"
              disabled={togglingAutoComment}
              onClick={() => void handleToggleAutoComment()}
              className={`shrink-0 inline-flex items-center gap-1.5 px-2 py-1 rounded-full border text-[11px] font-medium transition-colors cursor-pointer ${FOCUS_RING} ${
                autoCommentEnabled
                  ? 'bg-[#FCEEE8] border-[#E8B8A2] text-[#9E4E34]'
                  : 'bg-white border-[#E5DACB] text-[#7D6E62] hover:bg-[#F5EFE6]'
              }`}
            >
              <span>自动吐槽</span>
              <span
                aria-hidden="true"
                className={`relative inline-flex h-4 w-7 items-center rounded-full border transition-colors ${
                  autoCommentEnabled
                    ? 'bg-[#C86D4E] border-[#B35B3D]'
                    : 'bg-[#EDE6DC] border-[#DDD2C4]'
                }`}
              >
                <span
                  className={`inline-block h-2.5 w-2.5 rounded-full bg-white shadow-2xs transition-transform ${
                    autoCommentEnabled ? 'translate-x-[13px]' : 'translate-x-0.5'
                  }`}
                />
              </span>
            </button>
          </div>
        </footer>
      </div>
    </section>
  );
}

export default TvPlayerPanel;
