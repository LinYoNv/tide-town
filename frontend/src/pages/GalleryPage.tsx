import {
  useCallback, useEffect, useId, useMemo, useRef, useState,
  type FormEvent, type KeyboardEvent, type SyntheticEvent,
} from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle, ChevronDown, ChevronUp, ExternalLink, ImageOff, ImagePlus, Images,
  Layers, Loader2, MapPin, Moon, RefreshCw, Search, Sparkles, Stamp, Star, Sun, Trash2, X,
} from 'lucide-react';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ImageLightbox, type ImageLightboxItem } from '../components/ImageLightbox';
import { api } from '../lib/api';
import {
  clearImageGenAssets, deleteImageGenAsset, formatImageByteSize,
  getImageGenHistory, setImageGenAssetPinned, type ImageGenHistoryItem,
} from '../lib/imageGenApi';
import { downloadPolaroidPostcard } from '../lib/polaroidPostcard';
import type { TownPlace } from '../lib/types';
import { useAppStore } from '../stores/appStore';

type GalleryBgRole = 'town_bg' | 'town_bg_night' | 'place_floorplan' | 'room_bg';

const PAGE_SIZE = 24;
const RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const ACT_BASE = `inline-flex items-center justify-center sm:justify-start gap-1 rounded-lg border px-1.5 sm:px-2 py-1 min-h-7 min-w-0 text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer disabled:opacity-50 ${RING}`;
const KIND_LIST = [
  { key: 'all', label: '全部', badgeCls: '' },
  { key: 'chat_selfie', label: '自拍', badgeCls: 'bg-[#FCEEE8]/95 text-[#A74B2F] border-[#F1D0C0]' },
  { key: 'chat_scene', label: '场景画', badgeCls: 'bg-[#EEF4F0]/95 text-[#355A44] border-[#C9E0CF]' },
  { key: 'wardrobe_ref', label: '服饰参考', badgeCls: 'bg-[#F5EEF8]/95 text-[#704485] border-[#DFCCE8]' },
  { key: 'character_ref', label: '角色参考', badgeCls: 'bg-[#FDF4E2]/95 text-[#8F5B16] border-[#ECD9AE]' },
  { key: 'daily_outfit', label: '今日穿搭', badgeCls: 'bg-[#EEF2F7]/95 text-[#3D5773] border-[#CBD9E8]' },
  { key: 'test', label: '测试', badgeCls: 'bg-[#F4EFE6]/95 text-[#5C5047] border-[#E0D6C8]' },
] as const;
const KIND_MAP: Record<string, { label: string; badgeCls: string }> = Object.fromEntries(
  KIND_LIST.filter((k) => k.key !== 'all').map((k) => [k.key, k]),
);
const FALLBACK_KIND = { label: '生图', badgeCls: 'bg-[#F4EFE6]/95 text-[#5C5047] border-[#E0D6C8]' };
const BACKEND_LABELS: Record<string, string> = {
  nai_native: 'NAI',
  sta1n: 'sta1n',
  gpt_image: 'GPT Image',
  moss_image: 'MOSS Image',
};
const INIT_FILTERS = { characterId: '', kind: 'all', pinnedOnly: false, q: '' };

type GalleryFrameMode = 'portrait-cover' | 'scene-contain' | 'garment-contain';
const FULL_GARMENT_KINDS = new Set(['wardrobe_ref', 'daily_outfit']);
const SCENE_OR_MAP_KINDS = new Set([
  'chat_scene',
  'town_bg',
  'town_bg_night',
  'place_floorplan',
  'room_bg',
]);

function resolveGalleryAspectRatio(
  item: ImageGenHistoryItem,
  measuredRatios: Record<string, number>,
): number | null {
  if (
    typeof item.width === 'number' &&
    typeof item.height === 'number' &&
    item.width > 0 &&
    item.height > 0
  ) {
    return item.width / item.height;
  }
  const measured = measuredRatios[item.id];
  return typeof measured === 'number' && Number.isFinite(measured) && measured > 0
    ? measured
    : null;
}

function getGalleryFrameMode(
  item: ImageGenHistoryItem,
  ratio: number | null,
  isSceneFilter: boolean,
): GalleryFrameMode {
  if (FULL_GARMENT_KINDS.has(item.kind)) {
    return 'garment-contain';
  }
  if (ratio !== null && ratio > 1.05) {
    return 'scene-contain';
  }
  if (SCENE_OR_MAP_KINDS.has(item.kind) || isSceneFilter) {
    if (ratio !== null && ratio < 0.85 && !isSceneFilter) {
      return 'portrait-cover';
    }
    return 'scene-contain';
  }
  if (ratio !== null && ratio >= 0.92) {
    return 'scene-contain';
  }
  return 'portrait-cover';
}

const fmtMb = (bytes: number) => `${((Number.isFinite(bytes) && bytes > 0 ? bytes : 0) / (1024 * 1024)).toFixed(2)} MB`;

interface GalleryCharRefDegradeInfo {
  reason: string | null;
}

function getGalleryCharRefDegrade(item: ImageGenHistoryItem | null): GalleryCharRefDegradeInfo | null {
  if (!item || item.char_reference_degraded !== true) return null;
  return {
    reason: item.char_reference_degrade_reason?.trim() || null,
  };
}

function renderGalleryCharRefDegradedBadge(
  info: GalleryCharRefDegradeInfo,
  surface: 'card' | 'lightbox',
) {
  const title = info.reason || '角色参考图未能生效，本次已自动降级为纯文生图';
  const cls =
    surface === 'lightbox'
      ? 'inline-flex items-center gap-1 max-w-full rounded-full border border-[#E5A93B]/70 bg-[#3B290E] px-2.5 py-0.5 text-[11px] font-medium leading-snug text-[#FDE68A]'
      : 'inline-flex items-center gap-1 max-w-full rounded-full border border-[#E0B354] bg-[#FDF3DC] px-2 py-0.5 text-[10px] font-medium leading-snug text-[#7C4309]';
  const iconCls =
    surface === 'lightbox'
      ? 'w-3.5 h-3.5 shrink-0 text-[#FBBF24]'
      : 'w-3 h-3 shrink-0 text-[#9A4307]';
  return (
    <span data-testid="gallery-img-charref-degraded" title={title} className={cls}>
      <AlertTriangle className={iconCls} aria-hidden="true" />
      <span className="min-w-0 break-words">参考图未生效·已降级</span>
    </span>
  );
}

function formatCreatedAt(iso: string): string {
  if (!iso) return '';
  const dt = new Date(iso);
  return Number.isNaN(dt.getTime()) ? iso : dt.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false });
}

function roomKeyToRoute(roomKey: string | null | undefined, messageId?: number | null): string | null {
  if (!roomKey) return null;
  let base: string | null = null;
  if (roomKey === 'phone:group') base = '/phone/group';
  else if (roomKey.startsWith('room:')) {
    const id = roomKey.slice(5).trim();
    if (id) base = `/room/${encodeURIComponent(id)}`;
  } else if (roomKey.startsWith('phone:dm:')) {
    const id = roomKey.slice(9).trim();
    if (id) base = `/phone/${encodeURIComponent(id)}`;
  }
  if (!base) return null;
  if (typeof messageId === 'number' && Number.isFinite(messageId) && messageId > 0) {
    return `${base}?highlight_msg=${Math.round(messageId)}`;
  }
  return base;
}

const pillCls = (active: boolean) =>
  `inline-flex items-center gap-1 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${RING} ${active ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs' : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'}`;

interface SetBgDialogProps {
  item: ImageGenHistoryItem | null;
  places: TownPlace[];
  busy: boolean;
  onConfirm: (role: GalleryBgRole, targetId?: string, floorId?: string) => void;
  onClose: () => void;
}

function getSortedPlaceFloors(place: TownPlace | undefined): Array<{ id: string; name: string; sort_order: number }> {
  if (place?.floors && place.floors.length > 0) {
    return [...place.floors].sort((a, b) => a.sort_order - b.sort_order);
  }
  return [{ id: '1f', name: '一楼', sort_order: 1 }];
}

function SetBackgroundDialog({ item, places, busy, onConfirm, onClose }: SetBgDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const firstOptionRef = useRef<HTMLInputElement | null>(null);
  const closingByPropRef = useRef(false);
  const busyRef = useRef(busy);
  const onCloseRef = useRef(onClose);
  busyRef.current = busy;
  onCloseRef.current = onClose;

  const titleId = useId();
  const descId = useId();
  const radioName = useId();
  const placeSelectId = useId();
  const floorSelectId = useId();
  const roomSelectId = useId();

  const enabledPlaces = useMemo(
    () => places.filter((pl) => pl.enabled !== false),
    [places],
  );
  const placeRoomGroups = useMemo(
    () =>
      enabledPlaces
        .map((pl) => ({ ...pl, activeRooms: pl.rooms.filter((r) => r.enabled !== false) }))
        .filter((pl) => pl.activeRooms.length > 0),
    [enabledPlaces],
  );
  const firstPlaceId = enabledPlaces[0]?.id ?? '';
  const firstRoomId = placeRoomGroups[0]?.activeRooms[0]?.id ?? '';

  const firstPlaceIdRef = useRef(firstPlaceId);
  firstPlaceIdRef.current = firstPlaceId;
  const firstRoomIdRef = useRef(firstRoomId);
  firstRoomIdRef.current = firstRoomId;

  const [role, setRole] = useState<GalleryBgRole>('town_bg');
  const [placeId, setPlaceId] = useState<string>(firstPlaceId);
  const [roomId, setRoomId] = useState<string>(firstRoomId);

  const selectedPlaceObj = useMemo(
    () => enabledPlaces.find((p) => p.id === placeId) ?? enabledPlaces[0],
    [enabledPlaces, placeId],
  );
  const selectedPlaceFloors = useMemo(
    () => getSortedPlaceFloors(selectedPlaceObj),
    [selectedPlaceObj],
  );
  const [floorId, setFloorId] = useState<string>(selectedPlaceFloors[0]?.id ?? '1f');

  useEffect(() => {
    if (item) {
      setRole('town_bg');
      setPlaceId((prev) => prev || firstPlaceIdRef.current);
      setRoomId((prev) => prev || firstRoomIdRef.current);
    }
  }, [item?.id]);

  useEffect(() => {
    setPlaceId((prev) =>
      prev && enabledPlaces.some((p) => p.id === prev) ? prev : firstPlaceId,
    );
  }, [firstPlaceId, enabledPlaces]);

  useEffect(() => {
    const firstFid = selectedPlaceFloors[0]?.id ?? '1f';
    setFloorId((prev) =>
      prev && selectedPlaceFloors.some((f) => f.id === prev) ? prev : firstFid,
    );
  }, [selectedPlaceFloors]);

  useEffect(() => {
    setRoomId((prev) =>
      prev && placeRoomGroups.some((p) => p.activeRooms.some((r) => r.id === prev))
        ? prev
        : firstRoomId,
    );
  }, [firstRoomId, placeRoomGroups]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (item && !dialog.open) {
      dialog.showModal();
      firstOptionRef.current?.focus();
    } else if (!item && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [item]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) return;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => { pressedOutside = dialog.open && !busyRef.current && isOutside(e); };
    const onUp = (e: PointerEvent) => {
      if (dialog.open && !busyRef.current && pressedOutside && isOutside(e)) dialog.close('');
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  const handleClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const handleCancel = (e: SyntheticEvent) => {
    if (busyRef.current) e.preventDefault();
  };

  const submitDisabled =
    busy ||
    (role === 'room_bg' && !roomId) ||
    (role === 'place_floorplan' && (!placeId || !floorId));

  const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitDisabled) return;
    if (role === 'room_bg') {
      onConfirm(role, roomId);
    } else if (role === 'place_floorplan') {
      onConfirm(role, placeId, floorId);
    } else {
      onConfirm(role);
    }
  };

  const roleChoices: ReadonlyArray<{ value: GalleryBgRole; label: string; hint: string; icon: typeof Sun }> = [
    { value: 'town_bg', label: '小镇白天底图', hint: '设为小镇总览默认 / 白天背景图', icon: Sun },
    { value: 'town_bg_night', label: '小镇夜间底图', hint: '设为小镇总览黄昏 / 夜间背景图', icon: Moon },
    { value: 'place_floorplan', label: '室内平面图', hint: '设为任意场所指定楼层的俯视室内平面图', icon: Layers },
    { value: 'room_bg', label: '房间氛围底图', hint: '设为任意一个房间的聊天背景氛围图', icon: MapPin },
  ];

  return (
    <dialog
      ref={dialogRef}
      data-testid="gallery-set-bg-dialog"
      aria-labelledby={titleId}
      aria-describedby={descId}
      onCancel={handleCancel}
      onClose={handleClose}
      {...({ closedby: busy ? 'none' : 'any' } as Record<string, string>)}
      className="tide-confirm-dialog"
    >
      {item && (
        <form onSubmit={handleSubmit} className="p-5 sm:p-6 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-1">
              <h2 id={titleId} className="text-sm sm:text-base font-bold text-[#2C2520] flex items-center gap-1.5">
                <ImagePlus className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <span>设为小镇或房间底图</span>
              </h2>
              <p id={descId} className="text-xs text-[#6E6259] leading-relaxed">
                图片会独立复制到地图素材库落盘，后续清空生图缓存不会影响底图展示。
              </p>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => dialogRef.current?.close('cancel')}
              aria-label="关闭设为底图弹窗"
              className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1.5 rounded-lg text-[#8C7F74] hover:bg-[#F4EFE6] hover:text-[#2C2520] disabled:opacity-50 shrink-0 cursor-pointer ${RING}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          <div className="flex items-center gap-3 rounded-2xl border border-[#EFE8DC] bg-[#FAF7F2] p-2.5">
            <img
              src={item.url}
              alt="即将设为底图的预览"
              className="w-16 h-12 rounded-xl object-contain bg-[#F1EAE0] border border-[#E5DACB] p-0.5 shrink-0"
            />
            <div className="min-w-0 text-xs text-[#5A4F47] space-y-0.5">
              <div className="font-semibold text-[#2C2520] truncate">{item.character_name || '画廊图片'}</div>
              <p className="text-[11px] text-[#7D7066] line-clamp-2">{item.prompt || '（无提示词记录）'}</p>
            </div>
          </div>

          <fieldset className="space-y-2">
            <legend className="text-xs font-semibold text-[#5A4F47] mb-1.5">选择底图位置</legend>
            {roleChoices.map((opt, idx) => {
              const Icon = opt.icon;
              const optId = `${radioName}-${opt.value}`;
              const checked = role === opt.value;
              return (
                <label
                  key={opt.value}
                  htmlFor={optId}
                  className={`flex items-start gap-2.5 rounded-xl border px-3 py-2.5 cursor-pointer transition-colors ${
                    checked ? 'border-[#C86D4E] bg-[#FDF5F0]' : 'border-[#E8E0D5] bg-white hover:bg-[#FAF7F2]'
                  }`}
                >
                  <input
                    ref={idx === 0 ? firstOptionRef : undefined}
                    id={optId}
                    type="radio"
                    name={radioName}
                    value={opt.value}
                    data-testid={`gallery-set-bg-role-${opt.value}`}
                    checked={checked}
                    disabled={busy}
                    onChange={() => setRole(opt.value)}
                    className={`mt-0.5 accent-[#C86D4E] shrink-0 ${RING}`}
                  />
                  <span className="min-w-0 flex-1 space-y-0.5">
                    <span className="text-xs font-semibold text-[#2C2520] flex items-center gap-1.5">
                      <Icon className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                      <span>{opt.label}</span>
                    </span>
                    <span className="block text-[11px] text-[#7D7066]">{opt.hint}</span>
                  </span>
                </label>
              );
            })}
          </fieldset>

          {role === 'place_floorplan' && (
            <div className="space-y-2.5">
              {enabledPlaces.length > 0 ? (
                <>
                  <div className="space-y-1.5">
                    <label htmlFor={placeSelectId} className="block text-xs font-medium text-[#5A4F47]">
                      选择目标场所
                    </label>
                    <select
                      id={placeSelectId}
                      name="target_place_id"
                      data-testid="gallery-set-bg-place-select"
                      value={placeId}
                      disabled={busy}
                      required
                      onChange={(e) => {
                        const nextPid = e.target.value;
                        setPlaceId(nextPid);
                        const nextFloors = getSortedPlaceFloors(
                          enabledPlaces.find((p) => p.id === nextPid),
                        );
                        setFloorId(nextFloors[0]?.id ?? '1f');
                      }}
                      className={`w-full rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-base sm:text-xs text-[#2C2520] focus:border-[#C86D4E] ${RING}`}
                    >
                      {enabledPlaces.map((pl) => (
                        <option key={pl.id} value={pl.id}>{pl.name}</option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label htmlFor={floorSelectId} className="block text-xs font-medium text-[#5A4F47]">
                      选择目标楼层
                    </label>
                    <select
                      id={floorSelectId}
                      name="target_floor_id"
                      data-testid="gallery-set-bg-floor-select"
                      value={floorId}
                      disabled={busy}
                      required
                      onChange={(e) => setFloorId(e.target.value)}
                      className={`w-full rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-base sm:text-xs text-[#2C2520] focus:border-[#C86D4E] ${RING}`}
                    >
                      {selectedPlaceFloors.map((fl) => (
                        <option key={fl.id} value={fl.id}>{fl.name}</option>
                      ))}
                    </select>
                  </div>
                </>
              ) : (
                <p className="text-xs text-[#A63530]">当前暂无可选场所，请先在小镇地图中创建场所。</p>
              )}
            </div>
          )}

          {role === 'room_bg' && (
            <div className="space-y-1.5">
              <label htmlFor={roomSelectId} className="block text-xs font-medium text-[#5A4F47]">
                选择目标房间
              </label>
              {placeRoomGroups.length > 0 ? (
                <select
                  id={roomSelectId}
                  name="target_room_id"
                  data-testid="gallery-set-bg-room-select"
                  value={roomId}
                  disabled={busy}
                  required
                  onChange={(e) => setRoomId(e.target.value)}
                  className={`w-full rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-base sm:text-xs text-[#2C2520] focus:border-[#C86D4E] ${RING}`}
                >
                  {placeRoomGroups.map((pl) => (
                    <optgroup key={pl.id} label={pl.name}>
                      {pl.activeRooms.map((r) => (
                        <option key={r.id} value={r.id}>{pl.name} · {r.name}</option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              ) : (
                <p className="text-xs text-[#A63530]">当前暂无可选房间，请先在小镇地图中创建房间。</p>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
            <button
              type="button"
              disabled={busy}
              onClick={() => dialogRef.current?.close('cancel')}
              className={`px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs font-medium text-[#534A43] disabled:opacity-50 transition-colors cursor-pointer ${RING}`}
            >
              取消
            </button>
            <button
              type="submit"
              data-testid="gallery-set-bg-confirm-btn"
              disabled={submitDisabled}
              className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shadow-xs disabled:opacity-60 transition-colors cursor-pointer ${RING}`}
            >
              {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
              <span>{busy ? '正在应用…' : '确认设为底图'}</span>
            </button>
          </div>
        </form>
      )}
    </dialog>
  );
}

export function GalleryPage() {
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const worldName = activeWorld?.name || '潮汐小镇';

  const searchInputId = useId();
  const reqSeqRef = useRef(0);

  const [items, setItems] = useState<ImageGenHistoryItem[]>([]);
  const [stats, setStats] = useState({ total: 0, count: 0, bytes: 0, hasMore: false });
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [filters, setFilters] = useState(INIT_FILTERS);
  const [searchDraft, setSearchDraft] = useState('');
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [brokenIds, setBrokenIds] = useState<Record<string, boolean>>({});
  const [measuredRatios, setMeasuredRatios] = useState<Record<string, number>>({});
  const [busyMap, setBusyMap] = useState<Record<string, 'pin' | 'adopt' | 'postcard'>>({});
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const [setBgTarget, setSetBgTarget] = useState<ImageGenHistoryItem | null>(null);
  const [settingBg, setSettingBg] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<ImageGenHistoryItem | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);
  const [clearing, setClearing] = useState(false);

  const charNameMap = useMemo(() => new Map(characters.map((c) => [c.id, c.name])), [characters]);
  const roomLabelMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const pl of places) {
      for (const r of pl.rooms) map.set(r.id, `${pl.name}·${r.name}`);
    }
    return map;
  }, [places]);
  const hasActiveFilter = Boolean(filters.characterId || filters.kind !== 'all' || filters.pinnedOnly || filters.q);
  const resolveCharName = (item: ImageGenHistoryItem) =>
    item.character_name || (item.character_id ? charNameMap.get(item.character_id) ?? '' : '');
  const clearBusy = (id: string) => setBusyMap((p) => { const next = { ...p }; delete next[id]; return next; });

  const loadHistory = useCallback(async (offset = 0, append = false) => {
    const seq = ++reqSeqRef.current;
    if (append) setLoadingMore(true); else { setLoading(true); setLoadError(null); }
    try {
      const page = await getImageGenHistory({
        limit: PAGE_SIZE, offset,
        ...(filters.characterId ? { character_id: filters.characterId } : {}),
        ...(filters.kind !== 'all' ? { kind: filters.kind } : {}),
        ...(filters.pinnedOnly ? { pinned: true } : {}),
        ...(filters.q ? { q: filters.q } : {}),
      });
      if (seq !== reqSeqRef.current) return;
      setItems((prev) => (append ? [...prev, ...page.items.filter((x) => !prev.some((p) => p.id === x.id))] : page.items));
      setStats({ total: page.total, count: page.count, bytes: page.total_bytes, hasMore: page.has_more });
    } catch (err) {
      if (seq !== reqSeqRef.current) return;
      if (!append) setLoadError(err instanceof Error ? err.message : '加载生图记录失败');
      pushApiError(err, '加载生图记录失败');
    } finally {
      if (seq === reqSeqRef.current) { setLoading(false); setLoadingMore(false); }
    }
  }, [filters, pushApiError]);

  useEffect(() => { void loadHistory(0, false); }, [loadHistory]);

  const handleSearchSubmit = (e: FormEvent<HTMLFormElement>) => { e.preventDefault(); setFilters((f) => ({ ...f, q: searchDraft.trim() })); };
  const handleSearchKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    e.currentTarget.form?.requestSubmit();
  };

  const handleTogglePin = async (item: ImageGenHistoryItem) => {
    if (busyMap[item.id]) return;
    setBusyMap((p) => ({ ...p, [item.id]: 'pin' }));
    try {
      const updated = await setImageGenAssetPinned(item.id, !item.pinned);
      if (filters.pinnedOnly && !updated.pinned) {
        setItems((prev) => prev.filter((x) => x.id !== item.id));
        setStats((s) => ({ ...s, total: Math.max(0, s.total - 1) }));
      } else setItems((prev) => prev.map((x) => (x.id === item.id ? updated : x)));
      pushToast({ type: 'success', message: updated.pinned ? '已置顶收藏，清空缓存时将保留' : '已取消置顶收藏' });
    } catch (err) { pushApiError(err, '更新收藏状态失败'); } finally { clearBusy(item.id); }
  };

  const handleAdoptRef = async (item: ImageGenHistoryItem, charLabel: string) => {
    if (!item.character_id || busyMap[item.id]) return;
    setBusyMap((p) => ({ ...p, [item.id]: 'adopt' }));
    try {
      await api.adoptCharacterRefFromGallery(item.character_id, item.id, { set_as_avatar: false, extract_tags: true });
      await refreshWorld();
      pushToast({ type: 'success', message: `已设为「${charLabel || '角色'}」参考图并自动提取外貌标签` });
    } catch (err) { pushApiError(err, '设为角色参考图失败'); } finally { clearBusy(item.id); }
  };

  const handleConfirmSetBg = async (role: GalleryBgRole, targetId?: string, floorId?: string) => {
    if (!setBgTarget || settingBg) return;
    if (role === 'room_bg' && !targetId) return;
    if (role === 'place_floorplan' && (!targetId || !floorId)) return;
    setSettingBg(true);
    try {
      await api.adoptMapAssetFromGallery({
        generated_image_id: setBgTarget.id,
        role,
        ...(role === 'room_bg' && targetId ? { target_id: targetId } : {}),
        ...(role === 'place_floorplan' && targetId
          ? { target_id: targetId, floor_id: floorId }
          : {}),
      });
      await refreshWorld({ immediate: true });
      const roomLabel = role === 'room_bg' && targetId ? roomLabelMap.get(targetId) : '';
      const targetPlace =
        role === 'place_floorplan' && targetId ? places.find((p) => p.id === targetId) : undefined;
      const targetFloor = targetPlace?.floors?.find((f) => f.id === floorId);
      const floorplanLabel = targetPlace
        ? `${targetPlace.name}${targetFloor ? ` · ${targetFloor.name}` : ''}`
        : '';
      const targetText =
        role === 'town_bg'
          ? '小镇白天底图'
          : role === 'town_bg_night'
            ? '小镇夜间底图'
            : role === 'place_floorplan'
              ? floorplanLabel
                ? `「${floorplanLabel}」室内平面图`
                : '室内平面图'
              : roomLabel
                ? `「${roomLabel}」房间底图`
                : '房间氛围底图';
      const actionTo =
        role === 'room_bg' && targetId
          ? `/room/${encodeURIComponent(targetId)}`
          : role === 'place_floorplan' && targetId
            ? `/town/${encodeURIComponent(targetId)}`
            : '/town';
      setSetBgTarget(null);
      pushToast({
        type: 'success',
        message: `已设为${targetText}（已独立保存，清空缓存不受影响）`,
        actionLabel: '去看看',
        actionTo,
      });
    } catch (err) {
      pushApiError(err, '设为底图失败');
    } finally {
      setSettingBg(false);
    }
  };

  const handleExportPostcard = async (item: ImageGenHistoryItem, cardTitle: string) => {
    if (busyMap[item.id]) return;
    setBusyMap((p) => ({ ...p, [item.id]: 'postcard' }));
    try {
      const filename = await downloadPolaroidPostcard({
        kind: 'photo',
        title: cardTitle,
        subtitle: formatCreatedAt(item.created_at),
        content: item.prompt || '',
        imageUrl: item.url,
        dateStr: item.created_at ? item.created_at.slice(0, 10) : '',
        worldName,
      });
      pushToast({ type: 'success', message: `已导出拍立得明信片（${filename}）` });
    } catch (err) {
      pushApiError(err, '生成拍立得明信片失败');
    } finally {
      clearBusy(item.id);
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    try {
      const res = await deleteImageGenAsset(deleteTarget.id);
      const freed = res.freed_bytes || deleteTarget.bytes || 0;
      const deletedIdx = items.findIndex((x) => x.id === deleteTarget.id);
      const remaining = items.filter((x) => x.id !== deleteTarget.id);
      setItems(remaining);
      setStats((s) => ({ ...s, total: Math.max(0, s.total - 1), count: Math.max(0, s.count - 1), bytes: Math.max(0, s.bytes - freed) }));
      setLightboxIndex((cur) => {
        if (cur === null) return null;
        if (remaining.length === 0) return null;
        if (deletedIdx === cur) return null;
        if (deletedIdx >= 0 && deletedIdx < cur) return cur - 1;
        return Math.min(cur, remaining.length - 1);
      });
      if (setBgTarget?.id === deleteTarget.id) setSetBgTarget(null);
      setDeleteTarget(null);
      pushToast({ type: 'success', message: `已删除图片（释放 ${formatImageByteSize(freed)}）` });
      if (remaining.length === 0 && stats.hasMore) void loadHistory(0, false);
    } catch (err) { pushApiError(err, '删除图片失败'); } finally { setDeleting(false); }
  };

  const handleConfirmClearUnpinned = async () => {
    if (clearing) return;
    setClearing(true);
    try {
      const res = await clearImageGenAssets(false);
      setClearConfirmOpen(false);
      pushToast({
        type: 'success',
        message: res.deleted_count > 0
          ? `已清空 ${res.deleted_count} 张未收藏图片（释放 ${formatImageByteSize(res.freed_bytes)}），已收藏图片已保留`
          : '当前没有可清空的未收藏图片',
      });
      await loadHistory(0, false);
    } catch (err) { pushApiError(err, '清空未收藏图片失败'); } finally { setClearing(false); }
  };

  const lightboxItems = useMemo<ImageLightboxItem[]>(() => {
    return items.map((item) => {
      const charName = item.character_name || (item.character_id ? charNameMap.get(item.character_id) ?? '' : '');
      const degrade = getGalleryCharRefDegrade(item);
      return {
        src: item.url,
        alt: `${charName || '生图'}大图预览`,
        caption: item.prompt || undefined,
        metaNode: degrade ? (
          <>
            {renderGalleryCharRefDegradedBadge(degrade, 'lightbox')}
            {degrade.reason && (
              <p
                data-testid="gallery-img-charref-reason"
                className="max-w-full text-center text-[11px] leading-relaxed text-[#FDE68A] break-words [overflow-wrap:anywhere]"
              >
                降级原因：{degrade.reason}
              </p>
            )}
          </>
        ) : undefined,
      };
    });
  }, [items, charNameMap]);

  const activeLightbox =
    lightboxIndex !== null && lightboxIndex >= 0 && lightboxIndex < lightboxItems.length
      ? lightboxItems[lightboxIndex]
      : null;

  return (
    <div data-testid="gallery-page" className="max-w-7xl mx-auto w-full px-3.5 sm:px-6 py-5 sm:py-7 space-y-5">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2">
            <Images className="w-5 h-5 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span>生图记录</span>
          </h1>
          <span data-testid="gallery-stats" className="inline-flex items-center rounded-full border border-[#E8D5C4] bg-[#FAF3EB] px-3 py-1 text-xs font-medium text-[#6E594B] whitespace-nowrap">
            共 {stats.count} 张 · {fmtMb(stats.bytes)}
          </span>
          {hasActiveFilter && <span className="text-xs text-[#8C7F74] whitespace-nowrap">筛选命中 {stats.total} 张</span>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" disabled={loading} onClick={() => void loadHistory(0, false)} className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-[#5A4F47] transition-colors cursor-pointer ${RING}`}>
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" /><span>刷新</span>
          </button>
          <button type="button" data-testid="gallery-clear-unpinned-btn" disabled={clearing || stats.count === 0} onClick={() => setClearConfirmOpen(true)} className={`inline-flex items-center gap-1.5 rounded-xl border border-[#F0CFCB] bg-[#FDF4F3] hover:bg-[#FCE8E6] disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-[#A63530] transition-colors cursor-pointer ${RING}`}>
            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" /><span>清空未收藏</span>
          </button>
        </div>
      </header>

      <search className="rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] p-3.5 sm:p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[#8C7F74] mr-0.5">角色</span>
          <button type="button" data-testid="gallery-filter-char-all" aria-pressed={filters.characterId === ''} onClick={() => setFilters((f) => ({ ...f, characterId: '' }))} className={pillCls(filters.characterId === '')}>全部</button>
          {characters.map((ch) => (
            <button key={ch.id} type="button" data-testid={`gallery-filter-char-${ch.id}`} aria-pressed={filters.characterId === ch.id} onClick={() => setFilters((f) => ({ ...f, characterId: ch.id }))} className={pillCls(filters.characterId === ch.id)}>{ch.name}</button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[#8C7F74] mr-0.5">分类</span>
          {KIND_LIST.map((f) => (
            <button key={f.key} type="button" data-testid={`gallery-filter-kind-${f.key}`} aria-pressed={filters.kind === f.key} onClick={() => setFilters((p) => ({ ...p, kind: f.key }))} className={pillCls(filters.kind === f.key)}>{f.label}</button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2.5 pt-0.5">
          <button type="button" data-testid="gallery-filter-pinned" aria-pressed={filters.pinnedOnly} onClick={() => setFilters((p) => ({ ...p, pinnedOnly: !p.pinnedOnly }))} className={pillCls(filters.pinnedOnly)}>
            <Star className={`w-3.5 h-3.5 ${filters.pinnedOnly ? 'fill-current' : ''}`} aria-hidden="true" /><span>仅看收藏</span>
          </button>

          <form onSubmit={handleSearchSubmit} className="flex items-center gap-2 flex-1 min-w-[210px] max-w-md">
            <label htmlFor={searchInputId} className="visually-hidden">搜索提示词或角色名</label>
            <div className="relative flex-1 min-w-0">
              <Search className="w-3.5 h-3.5 text-[#9C8F84] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
              <input
                id={searchInputId} type="search" name="q" data-testid="gallery-search-input" value={searchDraft}
                onChange={(e) => { setSearchDraft(e.target.value); if (e.target.value === '' && filters.q) setFilters((p) => ({ ...p, q: '' })); }}
                onKeyDown={handleSearchKeyDown}
                placeholder="搜索提示词或角色名，按回车筛选…"
                enterKeyHint="search" autoCorrect="off" autoCapitalize="none" spellCheck={false}
                className={`w-full min-w-0 rounded-xl border border-[#DDD3C5] bg-white pl-8 pr-8 py-1.5 text-base sm:text-xs text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] ${RING}`}
              />
              {(searchDraft || filters.q) && (
                <button type="button" aria-label="清空搜索关键词" onClick={() => { setSearchDraft(''); setFilters((p) => ({ ...p, q: '' })); }} className={`absolute right-2 top-1/2 -translate-y-1/2 p-1 rounded-md text-[#8C7F74] hover:text-[#2C2520] cursor-pointer ${RING}`}>
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              )}
            </div>
            <button type="submit" className={`rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3 py-1.5 text-xs font-medium text-[#B35B3D] transition-colors cursor-pointer shrink-0 ${RING}`}>搜索</button>
          </form>
        </div>
      </search>

      {loadError && (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-3 text-xs text-[#9E2F2A]">
          <span>加载生图记录失败：{loadError}</span>
          <button type="button" onClick={() => void loadHistory(0, false)} className={`rounded-lg border border-[#EBC4B5] bg-white px-3 py-1 font-medium hover:bg-[#FDF5F4] cursor-pointer ${RING}`}>重试</button>
        </div>
      )}

      {loading && items.length === 0 ? (
        <div className="rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] py-14 flex items-center justify-center text-sm text-[#7D7066]">
          <Loader2 className="w-4 h-4 mr-2 animate-spin text-[#C86D4E]" aria-hidden="true" />正在加载生图记录…
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] py-14 px-6 text-center space-y-3">
          <Images className="w-8 h-8 text-[#C8B9AA] mx-auto" aria-hidden="true" />
          <p className="text-sm font-medium text-[#5A4F47]">当前筛选下暂无生图记录</p>
          <p className="text-xs text-[#8C7F74]">在聊天、服饰参考或角色参考图中生成的图片都会自动收录在这里。</p>
          {hasActiveFilter && (
            <button type="button" onClick={() => { setFilters(INIT_FILTERS); setSearchDraft(''); }} className={`inline-flex items-center gap-1 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3.5 py-1.5 text-xs font-medium text-[#B35B3D] cursor-pointer ${RING}`}>重置全部筛选</button>
          )}
        </div>
      ) : (
        <>
          <ul
            role="list"
            className={
              filters.kind === 'chat_scene'
                ? 'grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3 sm:gap-4'
                : 'grid grid-cols-2 md:grid-cols-3 xl:grid-cols-4 gap-2.5 sm:gap-4'
            }
          >
            {items.map((item, itemIdx) => {
              const kindMeta = KIND_MAP[item.kind] ?? FALLBACK_KIND;
              const backendLabel = BACKEND_LABELS[item.backend_type] ?? item.backend_type;
              const charLabel = resolveCharName(item);
              const originRoute = !item.message_recalled ? roomKeyToRoute(item.room_key, item.message_id) : null;
              const isExpanded = Boolean(expandedIds[item.id]);
              const promptPanelId = `gallery-prompt-${item.id}`;
              const cardTitle = `${charLabel ? `${charLabel} · ` : ''}${kindMeta.label}`;
              const busyKind = busyMap[item.id];
              const charRefDegrade = getGalleryCharRefDegrade(item);
              const isSceneFilter = filters.kind === 'chat_scene';
              const aspectRatio = resolveGalleryAspectRatio(item, measuredRatios);
              const frameMode = getGalleryFrameMode(item, aspectRatio, isSceneFilter);
              const isContainedFrame = frameMode !== 'portrait-cover';
              const stageAspectCls = isSceneFilter ? 'aspect-[4/3] sm:aspect-[16/10]' : 'aspect-[4/5]';
              const stageSurfaceCls =
                frameMode === 'garment-contain'
                  ? 'bg-gradient-to-b from-[#FAF6F0] to-[#F2EAE0] border-b border-[#EFE8DC]'
                  : frameMode === 'scene-contain'
                    ? 'bg-gradient-to-b from-[#F5EFE6] to-[#EDE5D9] border-b border-[#EFE8DC]'
                    : 'bg-[#F4EFE6]';

              return (
                <li key={item.id} data-testid={`gallery-card-${item.id}`} className="tide-cv-item rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] overflow-hidden shadow-xs flex flex-col min-w-0">
                  <div
                    data-frame-mode={frameMode}
                    className={`relative ${stageAspectCls} ${stageSurfaceCls} overflow-hidden`}
                  >
                    <button
                      type="button"
                      onClick={() => setLightboxIndex(itemIdx)}
                      aria-label={`查看大图：${cardTitle}`}
                      className={`absolute inset-0 w-full h-full cursor-zoom-in group ${
                        isContainedFrame
                          ? 'flex items-center justify-center p-2 sm:p-2.5'
                          : 'block'
                      } ${RING}`}
                    >
                      {brokenIds[item.id] ? (
                        <div className="w-full h-full flex flex-col items-center justify-center gap-1.5 text-[#8C7F74] px-3 text-center">
                          <ImageOff className="w-6 h-6 text-[#C86D4E]" aria-hidden="true" /><span className="text-[11px]">预览加载失败</span>
                        </div>
                      ) : (
                        <img
                          src={item.url}
                          alt={`${cardTitle}生图预览`}
                          loading="lazy"
                          decoding="async"
                          onLoad={(e) => {
                            if (item.width && item.height) return;
                            const { naturalWidth, naturalHeight } = e.currentTarget;
                            if (naturalWidth > 0 && naturalHeight > 0) {
                              const nextRatio = naturalWidth / naturalHeight;
                              setMeasuredRatios((prev) =>
                                prev[item.id] === nextRatio ? prev : { ...prev, [item.id]: nextRatio },
                              );
                            }
                          }}
                          onError={() => setBrokenIds((p) => ({ ...p, [item.id]: true }))}
                          className={
                            isContainedFrame
                              ? 'max-w-full max-h-full w-auto h-auto object-contain rounded-lg shadow-[0_2px_10px_rgba(44,37,32,0.10)] motion-safe:transition-transform motion-safe:duration-300 motion-safe:group-hover:scale-[1.02]'
                              : 'w-full h-full object-cover object-top motion-safe:transition-transform motion-safe:duration-300 motion-safe:group-hover:scale-[1.03]'
                          }
                        />
                      )}
                    </button>

                    <div className="pointer-events-none absolute top-2 left-2 right-11 flex flex-wrap gap-1">
                      <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-semibold backdrop-blur-xs ${kindMeta.badgeCls}`}>{kindMeta.label}</span>
                      <span className="inline-flex items-center rounded-full border border-white/25 bg-[#2C2520]/75 px-2 py-0.5 text-[10px] font-medium text-[#FAF7F2] backdrop-blur-xs">{backendLabel}</span>
                    </div>

                    <button
                      type="button" data-testid={`gallery-pin-${item.id}`} disabled={busyKind === 'pin'}
                      aria-pressed={item.pinned} aria-label={item.pinned ? `取消收藏 ${cardTitle}` : `置顶收藏 ${cardTitle}`}
                      title={item.pinned ? '已置顶收藏，清空缓存时将保留' : '置顶收藏（清空缓存时保留）'}
                      onClick={() => void handleTogglePin(item)}
                      className={`absolute top-2 right-2 w-8 h-8 rounded-full border flex items-center justify-center transition-colors cursor-pointer backdrop-blur-xs disabled:opacity-60 ${RING} ${
                        item.pinned ? 'border-[#F2CE85] bg-[#FFF4D6]/95 text-[#C7831A]' : 'border-white/30 bg-[#2C2520]/55 text-white/90 hover:bg-[#2C2520]/80'
                      }`}
                    >
                      {busyKind === 'pin' ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <Star className={`w-4 h-4 ${item.pinned ? 'fill-current' : ''}`} aria-hidden="true" />}
                    </button>
                  </div>

                  <div className="p-2.5 sm:p-3 flex-1 flex flex-col gap-1.5 sm:gap-2 min-w-0">
                    <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] text-[#7D7066]">
                      <span className="font-semibold text-[#2C2520] truncate">{charLabel || '未绑定角色'}</span>
                      <span className="shrink-0">{formatCreatedAt(item.created_at)}</span>
                    </div>

                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-[#8C7F74]">
                      {Boolean(item.width && item.height) && <span>{item.width}×{item.height}</span>}
                      <span>{formatImageByteSize(item.bytes)}</span>
                      {item.pinned && <span className="text-[#B57618] font-medium">已收藏保留</span>}
                    </div>

                    {charRefDegrade && (
                      <div className="flex flex-col items-start gap-1 min-w-0">
                        {renderGalleryCharRefDegradedBadge(charRefDegrade, 'card')}
                        {charRefDegrade.reason && (
                          <p
                            data-testid="gallery-img-charref-reason"
                            title={charRefDegrade.reason}
                            className="w-full min-w-0 rounded-lg border border-[#E8CE8E] bg-[#FFFBEB] px-2 py-1 text-[10px] leading-relaxed text-[#7C4309] line-clamp-2 break-words [overflow-wrap:anywhere]"
                          >
                            降级原因：{charRefDegrade.reason}
                          </p>
                        )}
                      </div>
                    )}

                    <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] px-2 sm:px-2.5 py-1.5 text-[11px] text-[#5A4F47]">
                      <button type="button" aria-expanded={isExpanded} aria-controls={isExpanded ? promptPanelId : undefined} onClick={() => setExpandedIds((p) => ({ ...p, [item.id]: !p[item.id] }))} className={`w-full flex items-center justify-between gap-1.5 text-left cursor-pointer rounded-md ${RING}`}>
                        <span className="truncate flex-1 min-w-0">{item.prompt || '（无提示词记录）'}</span>
                        {isExpanded ? <ChevronUp className="w-3.5 h-3.5 shrink-0 text-[#8C7F74]" aria-hidden="true" /> : <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[#8C7F74]" aria-hidden="true" />}
                      </button>
                      {isExpanded && (
                        <div id={promptPanelId} className="mt-2 pt-2 border-t border-[#E8E0D5] space-y-1.5 break-words">
                          <p className="whitespace-pre-wrap leading-relaxed text-[#2C2520]">{item.prompt || '（无提示词记录）'}</p>
                          {charRefDegrade?.reason && (
                            <p className="rounded-lg border border-[#E8CE8E] bg-[#FFFBEB] px-2 py-1 text-[10px] leading-relaxed text-[#7C4309] break-words [overflow-wrap:anywhere]">
                              参考图降级详情：{charRefDegrade.reason}
                            </p>
                          )}
                          <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[10px] text-[#7D7066]">
                            <span>模型：{item.model_id || '—'}</span>
                            <span>Seed：{item.seed ?? '—'}</span>
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="mt-auto pt-1 grid grid-cols-2 gap-1 sm:flex sm:flex-wrap sm:items-center sm:gap-1.5">
                      {originRoute && (
                        <Link to={originRoute} data-testid={`gallery-origin-${item.id}`} aria-label={`原对话（${cardTitle}）`} className={`${ACT_BASE} border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] text-[#5A4F47]`}>
                          <ExternalLink className="w-3 h-3 shrink-0" aria-hidden="true" /><span className="truncate">原对话</span>
                        </Link>
                      )}
                      <button type="button" data-testid={`gallery-set-bg-${item.id}`} aria-label={`设为底图（${cardTitle}）`} onClick={() => setSetBgTarget(item)} className={`${ACT_BASE} border-[#CFE0D4] bg-[#EEF5F0] hover:bg-[#E1EFE6] text-[#355A44]`}>
                        <ImagePlus className="w-3 h-3 shrink-0" aria-hidden="true" /><span className="truncate">设为底图</span>
                      </button>
                      {item.character_id && (
                        <button type="button" data-testid={`gallery-adopt-ref-${item.id}`} disabled={busyKind === 'adopt'} aria-label={`设为参考图（${charLabel || item.character_id}）`} onClick={() => void handleAdoptRef(item, charLabel)} className={`${ACT_BASE} border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] text-[#B35B3D]`}>
                          {busyKind === 'adopt' ? <Loader2 className="w-3 h-3 shrink-0 animate-spin" aria-hidden="true" /> : <Sparkles className="w-3 h-3 shrink-0" aria-hidden="true" />}
                          <span className="truncate"><span className="hidden sm:inline">设为</span>参考图</span>
                        </button>
                      )}
                      <button type="button" data-testid={`gallery-postcard-${item.id}`} disabled={busyKind === 'postcard'} aria-label={`导出明信片（${cardTitle}）`} onClick={() => void handleExportPostcard(item, cardTitle)} className={`${ACT_BASE} border-[#EBD2AD] bg-[#FEF6EB] hover:bg-[#FBEAD3] text-[#8E571B]`}>
                        {busyKind === 'postcard' ? <Loader2 className="w-3 h-3 shrink-0 motion-safe:animate-spin" aria-hidden="true" /> : <Stamp className="w-3 h-3 shrink-0" aria-hidden="true" />}
                        <span className="truncate">明信片</span>
                      </button>
                      <button type="button" data-testid={`gallery-delete-${item.id}`} aria-label={`删除 ${cardTitle}`} onClick={() => setDeleteTarget(item)} className={`sm:ml-auto ${ACT_BASE} border-[#E8E0D5] bg-white hover:border-[#F3C4C1] hover:bg-[#FDF0EF] hover:text-[#A63530] text-[#7D7066]`}>
                        <Trash2 className="w-3 h-3 shrink-0" aria-hidden="true" /><span className="truncate">删除</span>
                      </button>
                    </div>
                  </div>
                </li>
              );
            })}
          </ul>

          {stats.hasMore && (
            <div className="flex justify-center pt-2">
              <button type="button" data-testid="gallery-load-more-btn" disabled={loadingMore} onClick={() => void loadHistory(items.length, true)} className={`inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] disabled:opacity-50 px-5 py-2 text-xs font-medium text-[#5A4F47] shadow-xs transition-colors cursor-pointer ${RING}`}>
                {loadingMore && <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
                <span>{loadingMore ? '正在加载…' : '加载更多'}</span>
              </button>
            </div>
          )}
        </>
      )}

      <ImageLightbox
        src={activeLightbox?.src ?? null}
        alt={activeLightbox?.alt ?? '大图预览'}
        caption={activeLightbox?.caption}
        metaNode={activeLightbox?.metaNode}
        items={lightboxItems}
        initialIndex={lightboxIndex ?? 0}
        onIndexChange={setLightboxIndex}
        onClose={() => setLightboxIndex(null)}
      />

      <SetBackgroundDialog
        item={setBgTarget}
        places={places}
        busy={settingBg}
        onConfirm={(role, targetId, floorId) => void handleConfirmSetBg(role, targetId, floorId)}
        onClose={() => setSetBgTarget(null)}
      />

      <ConfirmDialog
        open={Boolean(deleteTarget)} title="删除这条生图记录？" confirmLabel="确认删除" danger busy={deleting}
        testId="gallery-delete-dialog" confirmTestId="gallery-delete-confirm-btn"
        description={
          deleteTarget?.message_id !== null && deleteTarget?.message_id !== undefined
            ? '该图关联了一条聊天消息，删除后将同步从聊天气泡移除，且无法恢复。确认删除吗？'
            : '删除后图片文件与记录将永久移除，无法恢复。确认删除吗？'
        }
        onConfirm={() => void handleConfirmDelete()} onCancel={() => setDeleteTarget(null)}
      />

      <ConfirmDialog
        open={clearConfirmOpen} title="清空所有未收藏的生图记录？" confirmLabel="清空未收藏" danger busy={clearing}
        testId="gallery-clear-dialog" confirmTestId="gallery-clear-confirm-btn"
        description="将清理所有未置顶收藏的图片与本地缓存，已置顶收藏（★）的图片会完整保留。若包含关联聊天消息的图片，也会同步从对应聊天气泡移除。"
        onConfirm={() => void handleConfirmClearUnpinned()} onCancel={() => setClearConfirmOpen(false)}
      />
    </div>
  );
}

export default GalleryPage;
