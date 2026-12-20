import { memo, useEffect, useId, useMemo, useRef, useState } from 'react';
import { ExternalLink, Film, Loader2, Tv } from 'lucide-react';
import { resolveTvMediaUrl } from '../../api/tv';
import { formatTvTimestamp } from '../../lib/tvCapture';
import type { TvShareMetadata } from '../../lib/types';

export interface TvShareCardProps {
  share: TvShareMetadata;
  isInTvRoom: boolean;
  loading?: boolean;
  onWatchTogether: (share: TvShareMetadata) => void | Promise<void>;
}

const BVID_RE = /^BV[0-9A-Za-z]{6,20}$/;

function sanitizeExternalHttpUrl(rawUrl: string | null | undefined, bvid?: string): string | null {
  const trimmed = typeof rawUrl === 'string' ? rawUrl.trim() : '';
  if (trimmed) {
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
        return parsed.toString();
      }
    } catch {
      // Fall through to safe BVID fallback below
    }
  }
  const cleanBvid = typeof bvid === 'string' ? bvid.trim() : '';
  if (cleanBvid && BVID_RE.test(cleanBvid)) {
    return `https://www.bilibili.com/video/${cleanBvid}`;
  }
  return null;
}

function sanitizeCoverProxyUrl(rawUrl: string | null | undefined): string | null {
  if (typeof rawUrl !== 'string') return null;
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  // Strictly accept only backend-issued relative TV proxy paths (e.g. `/api/tv/cover/{token}`),
  // never direct external URLs or protocol-relative URLs.
  if (!trimmed.startsWith('/api/tv/') || trimmed.startsWith('//') || trimmed.includes('\\')) {
    return null;
  }
  return resolveTvMediaUrl(trimmed);
}

function extractShortRoomName(roomName?: string | null): string {
  const trimmed = typeof roomName === 'string' ? roomName.trim() : '';
  if (!trimmed) return '电视房';
  const segments = trimmed
    .split(/\s*(?:·|\/|-)\s*/)
    .map((part) => part.trim())
    .filter(Boolean);
  return segments[segments.length - 1] || trimmed;
}

function formatPlatformLabel(platform?: string | null): string {
  const normalized = (platform ?? '').trim().toLowerCase();
  if (!normalized || normalized === 'bilibili') return 'B站';
  return platform!.trim();
}

function TvShareCardImpl({
  share,
  isInTvRoom,
  loading = false,
  onWatchTogether,
}: TvShareCardProps) {
  const headingId = useId();
  const mountedRef = useRef(true);
  const [coverFailed, setCoverFailed] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const proxyCoverSrc = useMemo(
    () => sanitizeCoverProxyUrl(share.cover_proxy_url),
    [share.cover_proxy_url],
  );

  useEffect(() => {
    setCoverFailed(false);
  }, [proxyCoverSrc]);

  const activeCoverSrc = coverFailed ? null : proxyCoverSrc;
  const displayTitle = share.title?.trim() || share.bvid?.trim() || '分享视频';
  const authorLabel = share.author?.trim() || '';
  const platformLabel = formatPlatformLabel(share.platform);
  const tnameLabel = share.tname?.trim() || '';
  const durationLabel =
    Number.isFinite(share.duration_sec) && share.duration_sec > 0
      ? formatTvTimestamp(share.duration_sec)
      : '';
  const shortRoomName = extractShortRoomName(share.tv_room_name);
  const safeExternalUrl = useMemo(
    () => sanitizeExternalHttpUrl(share.source_url, share.bvid),
    [share.source_url, share.bvid],
  );

  const isBusy = Boolean(loading) || submitting;
  const primaryLabel = isBusy
    ? isInTvRoom
      ? '正在打开电视…'
      : `正在前往${shortRoomName}…`
    : isInTvRoom
      ? '放到电视上一起看'
      : `去${shortRoomName}一起看`;

  const coverAlt = authorLabel
    ? `${displayTitle}，UP主 ${authorLabel}（${platformLabel}视频）`
    : `${displayTitle}（${platformLabel}视频）`;

  const handleWatchClick = async () => {
    if (isBusy) return;
    try {
      const result = onWatchTogether(share);
      if (result && typeof (result as Promise<unknown>).then === 'function') {
        setSubmitting(true);
        await result;
      }
    } finally {
      if (mountedRef.current) {
        setSubmitting(false);
      }
    }
  };

  return (
    <article
      data-testid="tv-share-card"
      data-no-long-press="true"
      aria-labelledby={headingId}
      className="tv-share-card"
    >
      <div className="tv-share-card__inner">
        <div className="tv-share-card__media">
          {activeCoverSrc ? (
            <img
              src={activeCoverSrc}
              alt={coverAlt}
              referrerPolicy="no-referrer"
              loading="lazy"
              decoding="async"
              onError={() => setCoverFailed(true)}
              className="tv-share-card__cover"
            />
          ) : (
            <div
              data-testid="tv-share-cover-fallback"
              className="tv-share-card__placeholder"
              aria-hidden="true"
            >
              <Film className="tv-share-card__placeholder-icon" aria-hidden="true" />
              <span className="tv-share-card__placeholder-label">{platformLabel}视频</span>
            </div>
          )}

          <span className="tv-share-card__badge tv-share-card__badge--platform">
            <span>{platformLabel}</span>
            {tnameLabel && (
              <>
                <span className="tv-share-card__badge-sep" aria-hidden="true">
                  ·
                </span>
                <span>{tnameLabel}</span>
              </>
            )}
          </span>

          {durationLabel && (
            <span className="tv-share-card__badge tv-share-card__badge--duration">
              <span className="visually-hidden">时长 </span>
              {durationLabel}
            </span>
          )}
        </div>

        <header className="tv-share-card__header">
          <h3 id={headingId} title={displayTitle} className="tv-share-card__title">
            {displayTitle}
          </h3>
          <p className="tv-share-card__meta">
            <span className="tv-share-card__author" title={authorLabel || undefined}>
              {authorLabel ? `UP · ${authorLabel}` : `${platformLabel} 推荐`}
            </span>
            {!isInTvRoom && (
              <span
                className="tv-share-card__room-pill"
                title={share.tv_room_name || shortRoomName}
              >
                {shortRoomName}电视
              </span>
            )}
          </p>
        </header>

        <footer className="tv-share-card__actions">
          <button
            type="button"
            data-testid="tv-share-watch-btn"
            disabled={isBusy}
            aria-busy={isBusy || undefined}
            onClick={() => void handleWatchClick()}
            className="tv-share-card__primary-btn"
          >
            {isBusy ? (
              <Loader2
                className="tv-share-card__btn-icon motion-safe:animate-spin"
                aria-hidden="true"
              />
            ) : (
              <Tv className="tv-share-card__btn-icon" aria-hidden="true" />
            )}
            <span className="truncate">{primaryLabel}</span>
            <span className="visually-hidden">：{displayTitle}</span>
          </button>

          {safeExternalUrl && (
            <a
              href={safeExternalUrl}
              target="_blank"
              rel="noopener noreferrer"
              data-testid="tv-share-external-link"
              className="tv-share-card__link"
            >
              <span>去原站看</span>
              <span className="visually-hidden">：{displayTitle}（在新窗口打开）</span>
              <ExternalLink className="tv-share-card__link-icon" aria-hidden="true" />
            </a>
          )}
        </footer>
      </div>
    </article>
  );
}

export const TvShareCard = memo(TvShareCardImpl);
export default TvShareCard;
