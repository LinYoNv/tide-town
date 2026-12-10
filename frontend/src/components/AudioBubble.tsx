import { useCallback, useEffect, useId, useRef, useState, type ChangeEvent } from 'react';
import {
  AlertCircle,
  Loader2,
  Mic,
  Pause,
  Play,
  RefreshCw,
  Volume2,
} from 'lucide-react';
import { ApiError, getStoredToken } from '../lib/api';
import {
  buildAudioUrl,
  fetchAudioBlobUrl,
  formatByteSize,
  m4Api,
  type TtsSynthesizeResponse,
} from '../lib/m4Api';
import { useAppStore } from '../stores/appStore';

const GLOBAL_AUDIO_PLAY_EVENT = 'rp-town:audio-bubble-play';
const PLAYBACK_RATES = [1, 1.25, 1.5] as const;
const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

export interface AudioBubbleProps {
  messageId?: number | null;
  characterId?: string | null;
  text?: string;
  initialAudioAssetId?: string | null;
  initialDurationMs?: number | null;
  generating?: boolean;
  targetSec?: number | null;
  usedDefaultVoice?: boolean;
  externalError?: string | null;
  voiceId?: string | null;
  compact?: boolean;
  label?: string;
  autoPlay?: boolean;
  externalPlaySignal?: number;
  onEnded?: () => void;
  onAssetReady?: (asset: TtsSynthesizeResponse) => void;
  className?: string;
}

function msToValidSeconds(ms?: number | null): number {
  return typeof ms === 'number' && Number.isFinite(ms) && ms > 0 ? ms / 1000 : 0;
}

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function formatPlaybackRate(rate: number): string {
  if (rate === 1) return '1.0x';
  return `${rate}x`;
}

export function AudioBubble({
  messageId,
  characterId,
  text,
  initialAudioAssetId,
  initialDurationMs,
  generating = false,
  targetSec = null,
  usedDefaultVoice = false,
  externalError = null,
  voiceId,
  compact = false,
  label = '朗读',
  autoPlay = false,
  externalPlaySignal = 0,
  onEnded,
  onAssetReady,
  className = '',
}: AudioBubbleProps) {
  const instanceId = useId();
  const pushApiError = useAppStore((s) => s.pushApiError);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const triedBlobFallbackRef = useRef(false);
  const pendingSeekTimeRef = useRef<number | null>(null);
  const onEndedRef = useRef(onEnded);
  onEndedRef.current = onEnded;
  const lastPlayedSeqRef = useRef(0);
  const initialAutoTrigger = Boolean((autoPlay || externalPlaySignal > 0) && initialAudioAssetId);
  const prevExternalSignalRef = useRef(initialAutoTrigger ? externalPlaySignal : 0);

  const [assetId, setAssetId] = useState<string | null>(initialAudioAssetId || null);
  const [audioSrc, setAudioSrc] = useState<string>(
    initialAudioAssetId ? buildAudioUrl(initialAudioAssetId) : '',
  );
  // Lazily mount <audio> and global play listener only after user clicks play or autoPlay activates
  const [audioMounted, setAudioMounted] = useState<boolean>(initialAutoTrigger);
  const [playSeq, setPlaySeq] = useState<number>(initialAutoTrigger ? 1 : 0);
  const [rateIndex, setRateIndex] = useState<number>(0);
  const [cachedHit, setCachedHit] = useState<boolean | null>(null);
  const [byteSize, setByteSize] = useState<number | null>(null);
  const [localUsedDefaultVoice, setLocalUsedDefaultVoice] = useState<boolean | null>(null);

  const [synthesizing, setSynthesizing] = useState(false);
  const [loadingAudio, setLoadingAudio] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [nativeDuration, setNativeDuration] = useState(0);
  const [synthesizedDurationSec, setSynthesizedDurationSec] = useState(0);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [suppressedExternalError, setSuppressedExternalError] = useState<string | null>(null);

  const propDurationSec = msToValidSeconds(initialDurationMs);
  const duration =
    nativeDuration > 0
      ? nativeDuration
      : synthesizedDurationSec > 0
        ? synthesizedDurationSec
        : propDurationSec;
  const isDefaultVoice = localUsedDefaultVoice ?? Boolean(usedDefaultVoice);

  const playbackRate = PLAYBACK_RATES[rateIndex] ?? 1;
  const playbackRateRef = useRef(playbackRate);
  playbackRateRef.current = playbackRate;

  // Clear local suppression whenever the parent delivers a fresh external error
  useEffect(() => {
    setSuppressedExternalError(null);
  }, [externalError]);

  const revokeBlobUrl = useCallback(() => {
    if (blobUrlRef.current) {
      URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = null;
    }
  }, []);

  // Sync external initialAudioAssetId updates (e.g., WS message.audio_ready or cache clear)
  useEffect(() => {
    const nextId = initialAudioAssetId || null;
    if (nextId !== assetId) {
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
      }
      revokeBlobUrl();
      triedBlobFallbackRef.current = false;
      pendingSeekTimeRef.current = null;
      setAssetId(nextId);
      setAudioSrc(nextId ? buildAudioUrl(nextId) : '');
      setIsPlaying(false);
      setCurrentTime(0);
      setNativeDuration(0);
      setSynthesizedDurationSec(0);
      setLocalUsedDefaultVoice(null);
      setErrorText(null);
      if (!nextId) {
        setCachedHit(null);
        setByteSize(null);
      } else if (autoPlay) {
        setAudioMounted(true);
        setPlaySeq((n) => n + 1);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialAudioAssetId, autoPlay]);

  // Keep <audio>.playbackRate synchronized when mounted or speed toggled
  useEffect(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.playbackRate = playbackRate;
    }
  }, [playbackRate, audioMounted]);

  // Pause this player if another AudioBubble starts playing (only subscribed once mounted)
  useEffect(() => {
    if (!audioMounted) return;
    const handleOtherPlay = (evt: Event) => {
      const custom = evt as CustomEvent<{ id?: string }>;
      if (custom.detail?.id && custom.detail.id !== instanceId) {
        const audio = audioRef.current;
        if (audio && !audio.paused) {
          audio.pause();
        }
      }
    };
    window.addEventListener(GLOBAL_AUDIO_PLAY_EVENT, handleOtherPlay);
    return () => {
      window.removeEventListener(GLOBAL_AUDIO_PLAY_EVENT, handleOtherPlay);
    };
  }, [audioMounted, instanceId]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
      }
      revokeBlobUrl();
    };
  }, [revokeBlobUrl]);

  const startPlayback = useCallback(
    async (srcToPlay: string) => {
      const audio = audioRef.current;
      if (!audio || !srcToPlay) return;

      setErrorText(null);
      setLoadingAudio(true);

      window.dispatchEvent(
        new CustomEvent(GLOBAL_AUDIO_PLAY_EVENT, { detail: { id: instanceId } }),
      );

      if (audio.getAttribute('src') !== srcToPlay) {
        audio.src = srcToPlay;
        audio.load();
      } else if (audio.ended) {
        audio.currentTime = 0;
      } else if (pendingSeekTimeRef.current !== null && audio.readyState >= 1) {
        const clamped =
          Number.isFinite(audio.duration) && audio.duration > 0
            ? Math.min(audio.duration, Math.max(0, pendingSeekTimeRef.current))
            : Math.max(0, pendingSeekTimeRef.current);
        audio.currentTime = clamped;
        pendingSeekTimeRef.current = null;
      }
      audio.playbackRate = playbackRateRef.current;

      try {
        await audio.play();
        setLoadingAudio(false);
      } catch (err) {
        setLoadingAudio(false);
        setIsPlaying(false);
        // If direct URL failed and a Bearer token exists (e.g. Capacitor WebView), retry via authenticated fetch
        if (!triedBlobFallbackRef.current && getStoredToken() && !srcToPlay.startsWith('blob:')) {
          triedBlobFallbackRef.current = true;
          try {
            setLoadingAudio(true);
            const blobUrl = await fetchAudioBlobUrl(srcToPlay);
            revokeBlobUrl();
            blobUrlRef.current = blobUrl;
            setAudioSrc(blobUrl);
            audio.src = blobUrl;
            audio.load();
            audio.playbackRate = playbackRateRef.current;
            await audio.play();
            setLoadingAudio(false);
            return;
          } catch (fallbackErr) {
            setLoadingAudio(false);
            const fallbackMsg =
              fallbackErr instanceof Error ? fallbackErr.message : '音频无法播放';
            setErrorText(fallbackMsg);
            return;
          }
        }
        const msg =
          err instanceof DOMException && err.name === 'NotAllowedError'
            ? '浏览器拦截了自动播放，请再次点击播放'
            : '音频播放失败（可能已被清理或格式不支持）';
        setErrorText(msg);
      }
    },
    [instanceId, revokeBlobUrl],
  );

  // Trigger playback AFTER React commits the mounted <audio src={audioSrc}> element
  useEffect(() => {
    if (playSeq > lastPlayedSeqRef.current && audioMounted && audioSrc) {
      lastPlayedSeqRef.current = playSeq;
      void startPlayback(audioSrc);
    }
  }, [playSeq, audioMounted, audioSrc, startPlayback]);

  const handleSynthesizeAndPlay = useCallback(async () => {
    if (synthesizing) return;
    if (!messageId && !(text && text.trim())) {
      setErrorText('没有可供朗读的文本内容');
      return;
    }

    setSynthesizing(true);
    setErrorText(null);
    setSuppressedExternalError(externalError ?? null);
    try {
      const validTargetSec =
        typeof targetSec === 'number' && Number.isFinite(targetSec) && targetSec > 0
          ? targetSec
          : undefined;
      const res = await m4Api.synthesizeTts({
        message_id: messageId ?? undefined,
        character_id: characterId ?? undefined,
        text: text ?? undefined,
        voice_id: voiceId ?? undefined,
        target_duration_sec: validTargetSec,
      });
      if (!res.asset_id && !res.audio_url) {
        throw new ApiError(500, 'EMPTY_AUDIO_ASSET', '语音接口未返回有效的音频资源 ID');
      }

      const resolvedUrl = buildAudioUrl(res.audio_url || res.asset_id);
      revokeBlobUrl();
      triedBlobFallbackRef.current = false;
      pendingSeekTimeRef.current = null;
      setAssetId(res.asset_id || null);
      setAudioSrc(resolvedUrl);
      setAudioMounted(true);
      setCachedHit(res.cached);
      setByteSize(res.byte_size > 0 ? res.byte_size : null);
      setLocalUsedDefaultVoice(res.used_default_voice ?? null);
      setCurrentTime(0);
      setNativeDuration(0);
      setSynthesizedDurationSec(msToValidSeconds(res.duration_ms));
      onAssetReady?.(res);
      setPlaySeq((n) => n + 1);
    } catch (err) {
      const message =
        err instanceof ApiError
          ? `${err.message} (${err.code})`
          : err instanceof Error
            ? err.message
            : '语音合成失败';
      setErrorText(message);
      pushApiError(err, '语音合成失败');
    } finally {
      setSynthesizing(false);
    }
  }, [
    characterId,
    externalError,
    messageId,
    onAssetReady,
    pushApiError,
    revokeBlobUrl,
    synthesizing,
    targetSec,
    text,
    voiceId,
  ]);

  // Support external sequential auto-play queue signal from ChatRoomPage
  useEffect(() => {
    if (externalPlaySignal > prevExternalSignalRef.current) {
      prevExternalSignalRef.current = externalPlaySignal;
      const targetSrc =
        audioSrc || (initialAudioAssetId ? buildAudioUrl(initialAudioAssetId) : '');
      if (targetSrc) {
        if (!audioSrc) setAudioSrc(targetSrc);
        setAudioMounted(true);
        setPlaySeq((n) => n + 1);
      } else if (!generating && (messageId || (text && text.trim()))) {
        void handleSynthesizeAndPlay();
      }
    }
  }, [
    externalPlaySignal,
    audioSrc,
    initialAudioAssetId,
    generating,
    messageId,
    text,
    handleSynthesizeAndPlay,
  ]);

  const handleTogglePlay = async () => {
    if (synthesizing) return;

    const resolvedSrc =
      audioSrc || (initialAudioAssetId ? buildAudioUrl(initialAudioAssetId) : '');

    // No audio yet -> synthesize on demand
    if (!resolvedSrc) {
      await handleSynthesizeAndPlay();
      return;
    }

    if (!audioMounted || !audioRef.current) {
      if (!audioSrc) setAudioSrc(resolvedSrc);
      setAudioMounted(true);
      setPlaySeq((n) => n + 1);
      return;
    }

    const audio = audioRef.current;
    if (isPlaying && !audio.paused) {
      audio.pause();
      setIsPlaying(false);
      return;
    }

    await startPlayback(resolvedSrc);
  };

  const handleRangeSeek = (e: ChangeEvent<HTMLInputElement>) => {
    const nextVal = Number(e.target.value);
    if (!Number.isFinite(nextVal) || duration <= 0 || !Number.isFinite(duration)) return;
    const clamped = Math.min(duration, Math.max(0, nextVal));
    setCurrentTime(clamped);
    if (!audioMounted) {
      pendingSeekTimeRef.current = clamped;
      setAudioMounted(true);
      return;
    }
    const audio = audioRef.current;
    if (audio && audio.readyState >= 1) {
      audio.currentTime = clamped;
      pendingSeekTimeRef.current = null;
    } else {
      pendingSeekTimeRef.current = clamped;
    }
  };

  const handleCycleSpeed = () => {
    setRateIndex((prev) => (prev + 1) % PLAYBACK_RATES.length);
  };

  const hasAudio = Boolean(audioSrc || initialAudioAssetId);
  const isGeneratingState = Boolean(generating && !assetId && !hasAudio && !synthesizing);
  const activeExternalError =
    !hasAudio &&
    !isGeneratingState &&
    !synthesizing &&
    externalError &&
    externalError !== suppressedExternalError
      ? externalError
      : null;
  const displayError = errorText || activeExternalError;
  const showStandaloneExternalError = Boolean(
    activeExternalError && !errorText && !hasAudio && !synthesizing,
  );
  const formattedTargetSec =
    typeof targetSec === 'number' && Number.isFinite(targetSec) && targetSec > 0
      ? Math.max(1, Math.round(targetSec))
      : null;
  const canResynthesize = Boolean(messageId || (text && text.trim()));
  const sliderMax = duration > 0 && Number.isFinite(duration) ? duration : 100;
  const sliderVal =
    duration > 0 && Number.isFinite(duration)
      ? Math.min(duration, Math.max(0, currentTime))
      : 0;

  return (
    <div className={`inline-flex flex-col gap-1 max-w-full min-w-0 ${className}`}>
      {/* Lazily mounted native audio element with stable data-testid */}
      {audioMounted && (
        <audio
          ref={audioRef}
          data-testid="audio-player"
          src={audioSrc || undefined}
          preload="none"
          onPlay={() => {
            setIsPlaying(true);
            setLoadingAudio(false);
            setErrorText(null);
          }}
          onPause={() => {
            setIsPlaying(false);
          }}
          onEnded={() => {
            setIsPlaying(false);
            setCurrentTime(0);
            onEndedRef.current?.();
          }}
          onLoadedMetadata={(e) => {
            e.currentTarget.playbackRate = playbackRateRef.current;
            const d = e.currentTarget.duration;
            if (Number.isFinite(d) && d > 0) {
              setNativeDuration(d);
              if (pendingSeekTimeRef.current !== null) {
                const clamped = Math.min(d, Math.max(0, pendingSeekTimeRef.current));
                e.currentTarget.currentTime = clamped;
                setCurrentTime(clamped);
                pendingSeekTimeRef.current = null;
              }
            }
          }}
          onTimeUpdate={(e) => {
            setCurrentTime(e.currentTarget.currentTime);
            const d = e.currentTarget.duration;
            if (Number.isFinite(d) && d > 0 && d !== nativeDuration) {
              setNativeDuration(d);
            }
          }}
          onWaiting={() => setLoadingAudio(true)}
          onCanPlay={() => setLoadingAudio(false)}
          onError={() => {
            if (!audioSrc) return;
            setIsPlaying(false);
            setLoadingAudio(false);
            setErrorText('音频加载失败（可能已清理缓存或服务不可达）');
          }}
          className="hidden"
        />
      )}

      {isGeneratingState ? (
        <div
          data-testid="audio-bubble-generating"
          role="status"
          aria-live="polite"
          className={`inline-flex flex-wrap items-center gap-2 rounded-2xl border border-[#E8D8C8] bg-gradient-to-r from-[#FDF8F2] to-[#FAF2E8] text-[#5D4E42] max-w-full min-w-0 ${
            compact ? 'px-2.5 py-1.5' : 'px-3 py-1.5'
          }`}
        >
          <span
            aria-hidden="true"
            className="inline-flex items-center justify-center w-5 h-5 rounded-full bg-[#FCEEE8] border border-[#F1D6C8] text-[#C86D4E] shrink-0"
          >
            <Mic className="w-3 h-3" />
          </span>
          <span aria-hidden="true" className="inline-flex items-end gap-[2px] h-3 shrink-0">
            {[0.45, 0.95, 0.65].map((ratio, idx) => (
              <span
                key={idx}
                className="w-[2.5px] rounded-full bg-[#C86D4E]/80 motion-safe:animate-pulse"
                style={{
                  height: `${Math.round(ratio * 11)}px`,
                  animationDelay: `${idx * 150}ms`,
                  animationDuration: '900ms',
                }}
              />
            ))}
          </span>
          <span className="text-xs font-medium text-[#5D4E42]">正在录制语音…</span>
          {formattedTargetSec !== null && (
            <span className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F0D5C8] text-[10px] font-mono tabular-nums text-[#B35B3D] shrink-0">
              约 {formattedTargetSec}s
            </span>
          )}
        </div>
      ) : !showStandaloneExternalError ? (
        <div
          className={`inline-flex items-center gap-1.5 sm:gap-2 rounded-2xl border transition-colors max-w-full min-w-0 ${
            compact ? 'px-2.5 py-1' : 'px-3 py-1.5'
          } ${
            isPlaying
              ? 'bg-[#FDF4EF] border-[#E7C2B2] text-[#2C2520]'
              : hasAudio
                ? 'bg-[#FAF7F2] border-[#E8E0D5] text-[#2C2520]'
                : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D9CBB9]'
          }`}
        >
          <button
            type="button"
            data-testid="audio-play-btn"
            disabled={synthesizing}
            onClick={() => void handleTogglePlay()}
            title={hasAudio ? (isPlaying ? '暂停播放' : '播放语音') : '按需合成并播放语音'}
            className={`inline-flex items-center gap-1.5 min-h-7 px-0.5 text-xs font-medium shrink-0 disabled:opacity-50 cursor-pointer rounded-lg transition-colors ${FOCUS_RING} ${
              isPlaying
                ? 'text-[#C86D4E]'
                : hasAudio
                  ? 'text-[#2C2520] hover:text-[#C86D4E]'
                  : 'text-[#6E6259] hover:text-[#C86D4E]'
            }`}
          >
            {synthesizing || loadingAudio ? (
              <Loader2
                className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]"
                aria-hidden="true"
              />
            ) : isPlaying ? (
              <Pause className="w-3.5 h-3.5 fill-current text-[#C86D4E]" aria-hidden="true" />
            ) : hasAudio ? (
              <Play className="w-3.5 h-3.5 fill-current text-[#C86D4E]" aria-hidden="true" />
            ) : (
              <Volume2 className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
            )}

            <span>
              {synthesizing
                ? '合成中…'
                : loadingAudio
                  ? '缓冲中…'
                  : isPlaying
                    ? '暂停'
                    : hasAudio
                      ? '播放'
                      : label}
            </span>
          </button>

          {/* Animated wave, accessible range seeker, time, and playback rate toggle */}
          {hasAudio && (
            <div className="flex items-center gap-1.5 sm:gap-2 min-w-0 flex-1">
              <span
                aria-hidden="true"
                className="inline-flex items-end gap-[2px] h-3.5 shrink-0"
              >
                {[0.45, 0.9, 0.65, 1.0].map((heightRatio, idx) => (
                  <span
                    key={idx}
                    className={`w-[2.5px] rounded-full transition-all ${
                      isPlaying
                        ? 'bg-[#C86D4E] motion-safe:animate-pulse'
                        : 'bg-[#CFC4B5]'
                    }`}
                    style={{
                      height: isPlaying
                        ? `${Math.round(heightRatio * 14)}px`
                        : `${Math.round(heightRatio * 7) + 2}px`,
                      animationDelay: `${idx * 120}ms`,
                      animationDuration: '700ms',
                    }}
                  />
                ))}
              </span>

              {/* Accessible, touch-friendly range slider */}
              <input
                type="range"
                min={0}
                max={sliderMax}
                step={0.1}
                value={sliderVal}
                disabled={duration <= 0}
                onChange={handleRangeSeek}
                aria-label="语音播放进度"
                aria-valuetext={`${formatDuration(currentTime)}${duration > 0 ? ` / ${formatDuration(duration)}` : ''}`}
                className={`flex-1 min-w-[44px] w-16 sm:w-28 max-w-[112px] h-6 accent-[#C86D4E] cursor-pointer disabled:opacity-55 disabled:cursor-default ${FOCUS_RING}`}
              />

              {/* Time display: shows accurate duration directly before play, and current / total while playing */}
              <span
                data-testid="audio-duration"
                className="text-[11px] font-mono text-[#7C7066] tabular-nums shrink-0"
              >
                {isPlaying || currentTime > 0
                  ? `${formatDuration(currentTime)}${duration > 0 ? ` / ${formatDuration(duration)}` : ''}`
                  : duration > 0
                    ? formatDuration(duration)
                    : '0:00'}
              </span>

              {/* Speed toggle button: 1.0x -> 1.25x -> 1.5x */}
              <button
                type="button"
                data-testid="audio-speed-btn"
                onClick={handleCycleSpeed}
                aria-label={`切换语音播放倍速，当前 ${formatPlaybackRate(playbackRate)}`}
                title="切换播放倍速（1.0x / 1.25x / 1.5x）"
                className={`min-h-7 px-1.5 py-0.5 rounded-lg border text-[10px] font-mono font-semibold tabular-nums shrink-0 transition-colors cursor-pointer ${FOCUS_RING} ${
                  playbackRate !== 1
                    ? 'bg-[#FCEEE8] border-[#E7C2B2] text-[#B35B3D]'
                    : 'bg-white/80 hover:bg-[#F4EFE6] border-[#E5DACB] text-[#6E6259]'
                }`}
              >
                {formatPlaybackRate(playbackRate)}
              </button>

              {!compact && cachedHit !== null && (
                <span
                  className={`hidden sm:inline-flex px-1.5 py-0.5 rounded-md text-[10px] font-medium shrink-0 ${
                    cachedHit
                      ? 'bg-[#EEF5F0] text-[#4C725B]'
                      : 'bg-[#FCEEE8] text-[#B35B3D]'
                  }`}
                >
                  {cachedHit ? '缓存命中' : '新合成'}
                  {byteSize ? ` · ${formatByteSize(byteSize)}` : ''}
                </span>
              )}
            </div>
          )}
        </div>
      ) : null}

      {/* Soft secondary badge when using Fish Audio default voice (kept off the player row to avoid crowding 390px) */}
      {hasAudio && isDefaultVoice && (
        <div className="flex items-center gap-1.5 px-1">
          <span
            data-testid="audio-default-voice-badge"
            title="该角色暂未绑定专属音色，当前使用默认音色，可在设置页随时绑定"
            className="inline-flex items-center px-1.5 py-0.5 rounded-md bg-[#F4EFE6] border border-[#E7DDD0] text-[10px] leading-tight text-[#6E6259]"
          >
            默认音色
          </span>
        </div>
      )}

      {/* Gentle failure display with one-click retry action */}
      {displayError && (
        <div
          data-testid="audio-error"
          role="alert"
          className={`inline-flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 rounded-xl border text-[11px] max-w-full break-words ${
            showStandaloneExternalError
              ? 'bg-[#FDF5F0] border-[#EED3C6] text-[#8E4B35]'
              : 'bg-[#FDF0EF] border-[#F2C8C5] text-[#A63530]'
          }`}
        >
          <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span className="break-words">{displayError}</span>
          {canResynthesize && !synthesizing && (
            <button
              type="button"
              data-testid="audio-retry-btn"
              onClick={() => void handleSynthesizeAndPlay()}
              className={`inline-flex items-center gap-1 ml-1 min-h-7 px-2 py-0.5 rounded-lg bg-white border font-medium cursor-pointer shrink-0 transition-colors ${FOCUS_RING} ${
                showStandaloneExternalError
                  ? 'border-[#E6C5B4] text-[#9E4E34] hover:bg-[#FCEEE8]'
                  : 'border-[#EABAB6] text-[#A63530] hover:bg-[#FCE8E6]'
              }`}
            >
              <RefreshCw className="w-2.5 h-2.5" aria-hidden="true" />
              <span>重新生成</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
