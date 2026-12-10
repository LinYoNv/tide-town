import { useEffect, useState } from 'react';
import { buildApiUrl } from '../lib/api';
import type { MapCharacterBrief } from '../lib/types';

const AVATAR_PALETTES = [
  { ring: '#d46a84', hair: '#4e3f54', hairLight: '#76617f', outfit: '#d46a84' },
  { ring: '#c78b36', hair: '#b67d46', hairLight: '#dcab73', outfit: '#d49a4a' },
  { ring: '#4e8a7a', hair: '#384c52', hairLight: '#5a767e', outfit: '#5a9484' },
  { ring: '#6b72b8', hair: '#3e3d56', hairLight: '#636285', outfit: '#747ac2' },
];

function hashPaletteIndex(seed: string): number {
  let h = 0;
  for (let i = 0; i < seed.length; i += 1) {
    h = (h * 31 + seed.charCodeAt(i)) >>> 0;
  }
  return h % AVATAR_PALETTES.length;
}

export interface StorybookAvatarProps {
  char: Pick<MapCharacterBrief, 'id' | 'name' | 'avatar_url' | 'sleep_state'> & {
    mood_whisper?: string | null;
  };
  size?: number;
  moodWhisper?: string | null;
  showMoodDot?: boolean;
}

export function StorybookAvatar({
  char,
  size = 28,
  moodWhisper,
  showMoodDot,
}: StorybookAvatarProps) {
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [char.avatar_url]);

  const palette = AVATAR_PALETTES[hashPaletteIndex(char.id || char.name)];
  const isAsleep = char.sleep_state === 'asleep';
  const showAvatarImg = Boolean(char.avatar_url) && !imgFailed;
  const resolvedWhisper =
    (moodWhisper !== undefined ? moodWhisper : char.mood_whisper)?.trim() || null;
  const displayMoodDot = !isAsleep && Boolean(resolvedWhisper) && showMoodDot !== false;
  const dotSize = Math.min(10, Math.max(6, Math.round(size * 0.24)));
  const titleText = resolvedWhisper
    ? isAsleep
      ? `${resolvedWhisper} · 睡眠中`
      : resolvedWhisper
    : isAsleep
      ? '睡眠中'
      : undefined;

  return (
    <span
      className="relative inline-flex shrink-0 rounded-full"
      style={{ width: size, height: size }}
      title={titleText}
    >
      {showAvatarImg ? (
        <img
          src={buildApiUrl(char.avatar_url!)}
          alt={char.name}
          decoding="async"
          onError={() => setImgFailed(true)}
          className="w-full h-full rounded-full object-cover"
          style={{ border: `2px solid ${palette.ring}` }}
        />
      ) : (
        <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden="true">
          <circle cx="20" cy="20" r="18.5" fill="#fdf6ee" stroke={palette.ring} strokeWidth="2" />
          <path
            d="M9 21 C9 11 14 7 20 7 C26 7 31 11 31 21 L32 30 C28 33 12 33 8 30 Z"
            fill={palette.hair}
          />
          <circle cx="20" cy="20" r="8.2" fill="#ffe9da" />
          <path
            d="M11.5 18 Q16 11 20 13.5 Q24.5 11 28.5 18 Q24 14.5 20 15.5 Q16 14.5 11.5 18 Z"
            fill={palette.hairLight}
          />
          {isAsleep ? (
            <>
              <path d="M15.4 20.6 Q17 22 18.6 20.6" stroke="#3a2c33" strokeWidth="1.2" fill="none" strokeLinecap="round" />
              <path d="M21.4 20.6 Q23 22 24.6 20.6" stroke="#3a2c33" strokeWidth="1.2" fill="none" strokeLinecap="round" />
            </>
          ) : (
            <>
              <circle cx="17" cy="20.5" r="1.2" fill="#3a2c33" />
              <circle cx="23" cy="20.5" r="1.2" fill="#3a2c33" />
            </>
          )}
          <path
            d="M18.2 24 Q20 25.4 21.8 24"
            stroke="#c97474"
            strokeWidth="1.2"
            fill="none"
            strokeLinecap="round"
          />
          <path d="M11 35 C12.5 29.5 27.5 29.5 29 35 Z" fill={palette.outfit} />
        </svg>
      )}
      {isAsleep && (
        <span className="town-zzz" title="睡眠中">
          zZ
        </span>
      )}
      {displayMoodDot && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-0.5 -right-0.5 rounded-full bg-[#E08A5E] ring-2 ring-white shadow-xs"
          style={{ width: dotSize, height: dotSize }}
        />
      )}
    </span>
  );
}

export default StorybookAvatar;
