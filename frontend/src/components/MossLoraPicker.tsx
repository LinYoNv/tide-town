import { useEffect, useId, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Star,
  Trash2,
} from 'lucide-react';
import {
  MOSS_FAVORITE_LORAS_EVENT,
  MOSS_FAVORITE_LORAS_STORAGE_KEY,
  MOSS_MAX_LORA_MIX,
  classifyMossLoraCategory,
  formatMossCatalogVersionShort,
  getMossLoraDefaultStrength,
  isAnimeEditLora,
  isValidMossLoraStrength,
  loadMossFavoriteLoraNames,
  toggleMossFavoriteLoraName,
  type MossLoraCatalogItem,
  type MossLoraCatalogResponse,
  type MossLoraCategory,
  type MossLoraSelection,
} from '../lib/mossImageHelpers';

export interface MossLoraPickerProps {
  selectedLoras: MossLoraSelection[];
  onChange: (nextLoras: MossLoraSelection[]) => void;
  catalog: MossLoraCatalogResponse | null;
  fetching: boolean;
  error: string | null;
  onFetchCatalog: () => Promise<MossLoraCatalogResponse | void> | void;
  onAcceptSlotReplacement?: (slot: number, item: MossLoraCatalogItem) => void;
  currentGroup: string;
  is4k?: boolean;
  enableCharReference?: boolean;
}

type ScopeFilter = 'all' | 'public' | 'hidden' | 'edit' | 'favorites';
type CategoryFilter = 'all' | MossLoraCategory;

const PAGE_SIZE = 24;

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const INPUT_CLS =
  'w-full min-w-0 rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-xs text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] disabled:bg-[#F3EFE9] disabled:text-[#9C8F84]';

const pillCls = (active: boolean) =>
  `inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
    active
      ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs'
      : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
  }`;

const FILTER_CATEGORIES: ReadonlyArray<{ id: CategoryFilter; label: string }> = [
  { id: 'all', label: '全部分类' },
  { id: '风格渲染', label: '风格渲染' },
  { id: '光影与氛围', label: '光影与氛围' },
  { id: '画师', label: '画师' },
  { id: '细节修正与构图', label: '细节修正与构图' },
];

function StrengthNumberInput({
  id,
  value,
  min,
  max,
  step,
  invalid,
  ariaLabel,
  onCommit,
}: {
  id: string;
  value: number;
  min: number;
  max: number;
  step: number;
  invalid: boolean;
  ariaLabel: string;
  onCommit: (next: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);

  return (
    <input
      id={id}
      type="number"
      min={min}
      max={max}
      step={step}
      aria-label={ariaLabel}
      aria-invalid={invalid}
      value={draft ?? String(value)}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        if (raw.trim() === '' || raw === '-' || raw === '.' || raw === '-.') return;
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) {
          onCommit(parsed);
        }
      }}
      onBlur={() => setDraft(null)}
      className={`w-20 shrink-0 rounded-lg border bg-white px-2 py-1 text-xs tabular-nums text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
        invalid ? 'border-[#D96B64]' : 'border-[#DDD3C5]'
      }`}
    />
  );
}

export function MossLoraPicker({
  selectedLoras,
  onChange,
  catalog,
  fetching,
  error,
  onFetchCatalog,
  onAcceptSlotReplacement,
  currentGroup,
  is4k = false,
  enableCharReference = true,
}: MossLoraPickerProps) {
  const searchInputId = useId();
  const showUnavailableId = useId();
  const baseStrengthId = useId();

  const [searchQuery, setSearchQuery] = useState('');
  const [scopeFilter, setScopeFilter] = useState<ScopeFilter>('all');
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>('all');
  const [showUnavailable, setShowUnavailable] = useState(false);
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);
  const [favoriteNames, setFavoriteNames] = useState<string[]>(() => loadMossFavoriteLoraNames());
  const [actionNotice, setActionNotice] = useState<string | null>(null);

  useEffect(() => {
    const syncFavorites = (event?: Event) => {
      if (event instanceof CustomEvent && Array.isArray(event.detail?.names)) {
        setFavoriteNames(event.detail.names as string[]);
        return;
      }
      setFavoriteNames(loadMossFavoriteLoraNames());
    };
    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === MOSS_FAVORITE_LORAS_STORAGE_KEY) {
        syncFavorites();
      }
    };
    window.addEventListener(MOSS_FAVORITE_LORAS_EVENT, syncFavorites);
    window.addEventListener('storage', onStorage);
    return () => {
      window.removeEventListener(MOSS_FAVORITE_LORAS_EVENT, syncFavorites);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const favoriteNameSet = useMemo(() => new Set(favoriteNames), [favoriteNames]);
  const catalogItems = catalog?.items ?? [];
  const maxMix = catalog?.max_mix && catalog.max_mix > 0 ? catalog.max_mix : MOSS_MAX_LORA_MIX;

  const catalogBySlot = useMemo(() => {
    const map = new Map<number, MossLoraCatalogItem>();
    for (const item of catalogItems) {
      map.set(item.slot, item);
    }
    return map;
  }, [catalogItems]);

  const availableItems = useMemo(
    () => catalogItems.filter((item) => item.available),
    [catalogItems],
  );

  const unavailableCount = catalogItems.length - availableItems.length;

  const availableByName = useMemo(() => {
    const map = new Map<string, MossLoraCatalogItem>();
    for (const item of availableItems) {
      const trimmed = item.name.trim();
      if (trimmed && !map.has(trimmed)) {
        map.set(trimmed, item);
      }
    }
    return map;
  }, [availableItems]);

  const matchedFavorites = useMemo(
    () =>
      favoriteNames
        .map((name) => availableByName.get(name))
        .filter((item): item is MossLoraCatalogItem => Boolean(item)),
    [favoriteNames, availableByName],
  );

  const selectedSlotSet = useMemo(
    () => new Set(selectedLoras.map((item) => item.slot)),
    [selectedLoras],
  );

  const scopeCounts = useMemo(() => {
    const source = showUnavailable ? catalogItems : availableItems;
    let publicCount = 0;
    let hiddenCount = 0;
    let editCount = 0;
    let favCount = 0;
    for (const item of source) {
      if (item.scope === 'hidden') hiddenCount += 1;
      else publicCount += 1;
      if (item.kind === 'edit') editCount += 1;
      if (item.name.trim() && favoriteNameSet.has(item.name.trim())) favCount += 1;
    }
    return {
      all: source.length,
      public: publicCount,
      hidden: hiddenCount,
      edit: editCount,
      favorites: favCount,
    };
  }, [availableItems, catalogItems, favoriteNameSet, showUnavailable]);

  const normalizedQuery = searchQuery.trim().toLowerCase().replace(/^#/, '');

  const filteredItems = useMemo(() => {
    const source = showUnavailable ? catalogItems : availableItems;
    return source.filter((item) => {
      if (scopeFilter === 'public' && item.scope !== 'public') return false;
      if (scopeFilter === 'hidden' && item.scope !== 'hidden') return false;
      if (scopeFilter === 'edit' && item.kind !== 'edit') return false;
      if (
        scopeFilter === 'favorites' &&
        (!item.name.trim() || !favoriteNameSet.has(item.name.trim()))
      ) {
        return false;
      }
      if (categoryFilter !== 'all') {
        const category = classifyMossLoraCategory(item.name, item.kind);
        if (category !== categoryFilter) return false;
      }
      if (normalizedQuery) {
        const matchesSlot = String(item.slot).includes(normalizedQuery);
        const matchesName = item.name.toLowerCase().includes(normalizedQuery);
        if (!matchesSlot && !matchesName) return false;
      }
      return true;
    });
  }, [
    availableItems,
    catalogItems,
    categoryFilter,
    favoriteNameSet,
    normalizedQuery,
    scopeFilter,
    showUnavailable,
  ]);

  const handleToggleFavorite = (name: string) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    setFavoriteNames(toggleMossFavoriteLoraName(trimmed));
  };

  const handleRemoveSlot = (slot: number) => {
    setActionNotice(null);
    onChange(selectedLoras.filter((item) => item.slot !== slot));
  };

  const handleMoveSlot = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= selectedLoras.length) return;
    const next = [...selectedLoras];
    const [moved] = next.splice(index, 1);
    next.splice(target, 0, moved);
    onChange(next);
  };

  const handleStrengthChange = (slot: number, strength: number) => {
    onChange(
      selectedLoras.map((item) =>
        item.slot === slot ? { ...item, strength } : item,
      ),
    );
  };

  const handleAcceptReplacement = (slot: number, item: MossLoraCatalogItem) => {
    setActionNotice(null);
    if (onAcceptSlotReplacement) {
      onAcceptSlotReplacement(slot, item);
      return;
    }

    const replacement: MossLoraSelection = {
      slot: item.slot,
      strength: getMossLoraDefaultStrength(item),
      name: item.name,
      kind: item.kind,
      scope: item.scope,
      edit_format: item.edit_format ?? null,
      max_references: item.max_references ?? null,
    };

    let removedOtherEdit = false;
    const next = selectedLoras
      .map((sel) => (sel.slot === slot ? replacement : sel))
      .filter((sel) => {
        if (item.kind === 'edit' && sel.slot !== slot) {
          const meta = catalogBySlot.get(sel.slot);
          if ((meta?.kind ?? sel.kind) === 'edit') {
            removedOtherEdit = true;
            return false;
          }
        }
        return true;
      });
    onChange(next);
    if (removedOtherEdit) {
      setActionNotice(
        `已确认将 #${slot} 替换为人物一致性编辑 LoRA「${item.name}」，并自动移除了另一项编辑 LoRA。`,
      );
    }
  };

  const handleToggleCatalogItem = (item: MossLoraCatalogItem) => {
    if (selectedSlotSet.has(item.slot)) {
      handleRemoveSlot(item.slot);
      return;
    }
    if (!item.available) return;

    const newSelection: MossLoraSelection = {
      slot: item.slot,
      strength: getMossLoraDefaultStrength(item),
      name: item.name,
      kind: item.kind,
      scope: item.scope,
      edit_format: item.edit_format ?? null,
      max_references: item.max_references ?? null,
    };

    if (item.kind === 'edit') {
      const existingEdit = selectedLoras.find((sel) => {
        const meta = catalogBySlot.get(sel.slot);
        return (meta?.kind ?? sel.kind) === 'edit';
      });
      if (existingEdit) {
        const next = selectedLoras.map((sel) =>
          sel.slot === existingEdit.slot ? newSelection : sel,
        );
        onChange(next);
        setActionNotice(
          `人物一致性编辑 LoRA 最多同时启用 1 个，已自动将 #${existingEdit.slot} 替换为 #${item.slot} ${item.name}`,
        );
        return;
      }
    }

    if (selectedLoras.length >= maxMix) {
      setActionNotice(`最多同时混用 ${maxMix} 个 LoRA，请先移除部分已选项再添加`);
      return;
    }

    setActionNotice(null);
    onChange([...selectedLoras, newSelection]);
  };

  const atMixLimit = selectedLoras.length >= maxMix;
  const effectiveError =
    error || (catalog && !catalog.ok && catalog.message ? catalog.message : null);
  const effectiveGroupLabel = (catalog?.group || currentGroup).trim() || '密钥默认';
  const shortCatalogVersion = formatMossCatalogVersionShort(catalog?.catalog_version ?? '');
  const hasVisibleEditItem = filteredItems.some((item) => item.kind === 'edit');

  return (
    <div className="space-y-3 min-w-0" data-testid="imggen-moss-lora-picker">
      {/* 顶部目录状态与免费拉取操作条 */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] px-3 py-2.5">
        <div className="min-w-0 space-y-1">
          {catalog && catalog.ok ? (
            <>
              <div className="flex flex-wrap items-center gap-1.5 text-xs text-[#2C2520]">
                <span className="font-semibold tabular-nums">目录共 {catalog.total} 项</span>
                <span className="inline-flex items-center rounded-full border border-[#C9E0CF] bg-[#ECF4EE] px-2 py-0.5 text-[10px] font-medium text-[#355A44] tabular-nums">
                  公共 {catalog.public_count}
                </span>
                <span className="inline-flex items-center rounded-full border border-[#E4D4EC] bg-[#F5EEF8] px-2 py-0.5 text-[10px] font-medium text-[#7A4C8F] tabular-nums">
                  隐藏扩展 {catalog.hidden_count}
                </span>
                <span className="inline-flex items-center rounded-full border border-[#D3DFEC] bg-[#EEF2F7] px-2 py-0.5 text-[10px] font-medium text-[#3F5872] tabular-nums">
                  人物一致性 {catalog.edit_count}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] text-[#7D7066]">
                <span>分组：{effectiveGroupLabel}</span>
                {shortCatalogVersion && (
                  <span
                    title={`目录版本：${catalog.catalog_version}`}
                    className="font-mono text-[10px] text-[#8C7F74]"
                  >
                    版本 {shortCatalogVersion}
                  </span>
                )}
              </div>
            </>
          ) : (
            <p className="text-[11px] text-[#7D7066] leading-relaxed">
              点击右侧按钮可免费拉取当前密钥与分组可见的 LoRA 目录；融合密钥如需查看隐藏扩展项，请先将上方分组设为{' '}
              <code className="font-mono text-[#5A4F47]">MOSS</code>。
            </p>
          )}
        </div>

        <button
          type="button"
          data-testid="imggen-moss-fetch-loras"
          disabled={fetching}
          onClick={() => void onFetchCatalog()}
          className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-[#B35B3D] motion-safe:transition-colors cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${fetching ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          {fetching ? '正在拉取目录…' : catalog ? '刷新 LoRA 目录（免费）' : '拉取 LoRA 目录（免费）'}
        </button>
      </div>

      {/* 拉取失败提示 */}
      {effectiveError && (
        <div
          role="alert"
          data-testid="imggen-moss-lora-error"
          className="rounded-xl border border-[#F3C4C1] bg-[#FDF0EF] px-3 py-2 text-xs text-[#9E2F2A] space-y-1"
        >
          <div className="flex items-start gap-1.5 font-medium">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
            <span className="break-words">LoRA 目录拉取失败：{effectiveError}</span>
          </div>
          <p className="text-[11px] text-[#9E2F2A]/75 leading-relaxed">
            请核对 API Key、线路地址与分组；若使用融合密钥拉取隐藏扩展 LoRA，请将上方「计费 / LoRA 分组」填写为{' '}
            <code className="font-mono">MOSS</code> 后重试。
          </p>
        </div>
      )}

      {/* 交互状态提示（如编辑 LoRA 自动替换） */}
      {actionNotice && (
        <div
          role="status"
          data-testid="imggen-moss-lora-status"
          className="rounded-xl border border-[#F3D1A7] bg-[#FEF3E6] px-3 py-2 text-xs text-[#8F4F14]"
        >
          {actionNotice}
        </div>
      )}

      {/* 已选 LoRA 列表 */}
      {selectedLoras.length > 0 && (
        <div className="space-y-2" data-testid="imggen-moss-selected-loras">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-[#2C2520] tabular-nums">
              已选 LoRA（{selectedLoras.length} / {maxMix}）
            </span>
            <button
              type="button"
              data-testid="imggen-moss-lora-clear-all"
              onClick={() => {
                setActionNotice(null);
                onChange([]);
              }}
              className={`inline-flex items-center gap-1 rounded-lg border border-[#E8D0CE] bg-white hover:bg-[#FDF0EF] px-2.5 py-1 text-[11px] font-medium text-[#A63530] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
            >
              <Trash2 className="w-3 h-3" aria-hidden="true" />
              清空全部
            </button>
          </div>

          <div className="space-y-2">
            {selectedLoras.map((sel, idx) => {
              const catalogItem = catalogBySlot.get(sel.slot);
              const catalogChecked = Boolean(catalog && catalog.ok);
              const unavailableInCatalog =
                catalogChecked && (!catalogItem || !catalogItem.available);
              const nameChangedInCatalog =
                catalogChecked &&
                Boolean(catalogItem?.available) &&
                Boolean(
                  sel.name &&
                    sel.name.trim() &&
                    catalogItem?.name &&
                    sel.name.trim() !== catalogItem.name.trim(),
                );
              const kindChangedInCatalog =
                catalogChecked &&
                Boolean(catalogItem?.available) &&
                Boolean(sel.kind && catalogItem?.kind && sel.kind !== catalogItem.kind);
              const slotDrifted = nameChangedInCatalog || kindChangedInCatalog;

              // Protect original identity until the user explicitly confirms replacement.
              const displayName =
                (slotDrifted ? sel.name : catalogItem?.name) ||
                sel.name ||
                catalogItem?.name ||
                `#${sel.slot}`;
              const scope =
                (slotDrifted ? sel.scope : catalogItem?.scope) ??
                sel.scope ??
                catalogItem?.scope ??
                'public';
              const kind =
                (slotDrifted ? sel.kind : catalogItem?.kind) ??
                sel.kind ??
                catalogItem?.kind ??
                'standard';
              const isEdit = kind === 'edit';
              const animeEdit = isAnimeEditLora({
                slot: sel.slot,
                kind,
                edit_format: slotDrifted
                  ? sel.edit_format
                  : (catalogItem?.edit_format ?? sel.edit_format),
                max_references: slotDrifted
                  ? sel.max_references
                  : (catalogItem?.max_references ?? sel.max_references),
              });
              const recommendedStrength = getMossLoraDefaultStrength(
                !slotDrifted && catalogItem
                  ? catalogItem
                  : { default_strength: isEdit ? 1 : 0.6, kind },
              );
              const favName = (
                (slotDrifted ? sel.name : catalogItem?.name) ||
                sel.name ||
                ''
              ).trim();
              const isFav = Boolean(favName && favoriteNameSet.has(favName));
              const conflictWith4k = isEdit && is4k;
              const missingCharRef = isEdit && !enableCharReference;
              const strengthInvalid = !isValidMossLoraStrength(sel.strength, kind);
              const sliderMin = isEdit ? 0.05 : -2;
              const sliderVal = Math.min(2, Math.max(sliderMin, Number.isFinite(sel.strength) ? sel.strength : recommendedStrength));
              const strengthInputId = `${baseStrengthId}-${sel.slot}`;

              return (
                <div
                  key={sel.slot}
                  data-testid={`imggen-moss-selected-lora-${sel.slot}`}
                  className={`rounded-xl border p-3 space-y-2 ${
                    unavailableInCatalog || conflictWith4k
                      ? 'border-[#F3C4C1] bg-[#FDF0EF]'
                      : slotDrifted
                        ? 'border-[#F3D1A7] bg-[#FEF3E6]'
                        : 'border-[#E8E0D5] bg-[#FFFDFA]'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2 min-w-0">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                        <span className="text-[11px] font-semibold text-[#7D7066] tabular-nums">
                          {idx + 1}.
                        </span>
                        <span className="rounded-md bg-[#F3EFE9] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#5A4F47] tabular-nums">
                          #{sel.slot}
                        </span>
                        <span
                          title={displayName}
                          className="text-xs font-medium text-[#2C2520] break-words"
                        >
                          {displayName}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-1">
                        {scope === 'hidden' ? (
                          <span className="inline-flex items-center rounded-full border border-[#E4D4EC] bg-[#F5EEF8] px-2 py-0.5 text-[10px] font-medium text-[#7A4C8F]">
                            隐藏扩展
                          </span>
                        ) : (
                          <span className="inline-flex items-center rounded-full border border-[#C9E0CF] bg-[#ECF4EE] px-2 py-0.5 text-[10px] font-medium text-[#355A44]">
                            公共
                          </span>
                        )}
                        {isEdit && (
                          <span className="inline-flex items-center rounded-full border border-[#D3DFEC] bg-[#EEF2F7] px-2 py-0.5 text-[10px] font-medium text-[#3F5872]">
                            人物一致性
                          </span>
                        )}
                        {animeEdit && (
                          <span className="inline-flex items-center rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2 py-0.5 text-[10px] font-medium text-[#B35B3D]">
                            单参考图 · 自动升 max + sgm_uniform
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-0.5 shrink-0">
                      <button
                        type="button"
                        disabled={!favName}
                        aria-pressed={isFav}
                        aria-label={isFav ? `取消收藏 ${displayName}` : `收藏 ${displayName}`}
                        title={!favName ? '无名称 LoRA 暂不支持收藏' : isFav ? '取消收藏' : '收藏到快捷栏'}
                        onClick={() => handleToggleFavorite(favName)}
                        className={`rounded-lg p-1.5 hover:bg-[#F5EFE6] disabled:opacity-40 cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <Star
                          className={`w-3.5 h-3.5 ${
                            isFav ? 'text-[#C78D30] fill-current' : 'text-[#8C7F74]'
                          }`}
                          aria-hidden="true"
                        />
                      </button>
                      <button
                        type="button"
                        disabled={idx === 0}
                        aria-label={`上移 #${sel.slot}`}
                        title="上移混合顺序"
                        onClick={() => handleMoveSlot(idx, -1)}
                        className={`rounded-lg p-1.5 text-[#7D7066] hover:bg-[#F5EFE6] hover:text-[#2C2520] disabled:opacity-35 cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === selectedLoras.length - 1}
                        aria-label={`下移 #${sel.slot}`}
                        title="下移混合顺序"
                        onClick={() => handleMoveSlot(idx, 1)}
                        className={`rounded-lg p-1.5 text-[#7D7066] hover:bg-[#F5EFE6] hover:text-[#2C2520] disabled:opacity-35 cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        aria-label={`移除 #${sel.slot}`}
                        title="移除此 LoRA"
                        onClick={() => handleRemoveSlot(sel.slot)}
                        className={`rounded-lg p-1.5 text-[#7D7066] hover:bg-[#FDF0EF] hover:text-[#A63530] cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </div>

                  {unavailableInCatalog && (
                    <p role="alert" className="text-[11px] font-medium text-[#9E2F2A]">
                      槽位 #{sel.slot} 在最新目录中不可用（可能已下架、槽号重排或当前分组无权限），请移除或切换分组后重新拉取。
                    </p>
                  )}

                  {slotDrifted && catalogItem && (
                    <div
                      role="alert"
                      data-testid={`imggen-moss-lora-drift-${sel.slot}`}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#F3D1A7] bg-[#FFFDFA] px-2.5 py-2 text-[11px] text-[#8F4F14]"
                    >
                      <span className="flex items-start gap-1.5 min-w-0 flex-1 leading-relaxed">
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                        <span className="break-words">
                          {nameChangedInCatalog
                            ? `目录槽位已变更为「${catalogItem.name}」（原为「${sel.name}」${
                                kindChangedInCatalog
                                  ? `，类型 ${sel.kind} → ${catalogItem.kind}`
                                  : ''
                              }），为防误用请确认替换或移除。`
                            : `目录槽位「${catalogItem.name}」类型已变更（原为 ${sel.kind} → 当前 ${catalogItem.kind}），为防误用请确认替换或移除。`}
                        </span>
                      </span>
                      <button
                        type="button"
                        data-testid={`imggen-moss-lora-accept-${sel.slot}`}
                        onClick={() => handleAcceptReplacement(sel.slot, catalogItem)}
                        className={`rounded-lg border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-2.5 py-1 text-[11px] font-medium text-[#B35B3D] motion-safe:transition-colors cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                      >
                        确认替换为当前项
                      </button>
                    </div>
                  )}

                  {conflictWith4k && (
                    <p role="alert" className="text-[11px] font-medium text-[#9E2F2A]">
                      4K 画幅（&gt; 2048×2048）与人物一致性编辑 LoRA 冲突；提交生图时将自动跳过该编辑 LoRA，如需生效请切回 ≤ 2K 尺寸。
                    </p>
                  )}

                  {missingCharRef && !conflictWith4k && (
                    <p role="status" className="text-[11px] text-[#8F4F14]">
                      当前已关闭角色参考图，人物一致性编辑 LoRA 仅在携带参考图编辑时生效。
                    </p>
                  )}

                  <div className="flex items-center gap-2">
                    <label
                      htmlFor={strengthInputId}
                      className="text-[11px] text-[#6E6259] shrink-0"
                    >
                      权重
                    </label>
                    <input
                      type="range"
                      min={sliderMin}
                      max={2}
                      step={0.05}
                      value={sliderVal}
                      aria-label={`调节 #${sel.slot} 权重`}
                      onChange={(e) => handleStrengthChange(sel.slot, Number(e.target.value))}
                      className="min-w-0 flex-1 accent-[#C86D4E] cursor-pointer"
                    />
                    <StrengthNumberInput
                      id={strengthInputId}
                      value={sel.strength}
                      min={sliderMin}
                      max={2}
                      step={0.05}
                      invalid={strengthInvalid}
                      ariaLabel={`#${sel.slot} 权重数值`}
                      onCommit={(next) => handleStrengthChange(sel.slot, next)}
                    />
                    <button
                      type="button"
                      aria-label={`恢复 #${sel.slot} 推荐权重 ${recommendedStrength}`}
                      title={`恢复推荐权重 ${recommendedStrength}`}
                      onClick={() => handleStrengthChange(sel.slot, recommendedStrength)}
                      className={`rounded-lg border border-[#E8E0D5] bg-white hover:bg-[#F5EFE6] p-1.5 text-[#7D7066] hover:text-[#2C2520] cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                    >
                      <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>

                  {strengthInvalid && (
                    <p role="alert" className="text-[11px] text-[#9E2F2A]">
                      {isEdit
                        ? '人物一致性编辑 LoRA 权重须大于 0 且不超过 2（建议 ≥ 0.05）。'
                        : '权重范围 −2 至 2，且不能为 0。'}
                    </p>
                  )}
                </div>
              );
            })}
          </div>

          <p className="text-[11px] text-[#7D7066] leading-relaxed">
            按从上到下顺序混合，默认采用推荐权重（未标注时为 0.6）；常规 LoRA 可填负值，人物一致性编辑 LoRA 须 &gt; 0 且最多同时选 1 个。
          </p>
        </div>
      )}

      {/* 已拉取目录浏览、收藏快捷栏与多维筛选 */}
      {catalog && catalog.ok && (
        <div className="space-y-3">
          {/* 收藏快捷栏 */}
          {matchedFavorites.length > 0 && (
            <div
              data-testid="imggen-moss-lora-favorites-bar"
              className="rounded-xl border border-[#EAE2D7] bg-[#FAF7F2] p-2.5 space-y-2"
            >
              <div className="flex items-center justify-between gap-2 text-[11px] text-[#6E6259]">
                <span className="inline-flex items-center gap-1 font-medium text-[#5A4F47]">
                  <Star className="w-3.5 h-3.5 text-[#C78D30] fill-current" aria-hidden="true" />
                  收藏快捷添加（按名称匹配，免疫槽号重排）
                </span>
                <span className="tabular-nums">{matchedFavorites.length}</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {matchedFavorites.map((item) => {
                  const isSelected = selectedSlotSet.has(item.slot);
                  const disabled = !isSelected && atMixLimit && item.kind !== 'edit';
                  return (
                    <button
                      key={item.slot}
                      type="button"
                      aria-pressed={isSelected}
                      disabled={disabled}
                      title={`#${item.slot} ${item.name}`}
                      onClick={() => handleToggleCatalogItem(item)}
                      className={`inline-flex items-center gap-1 max-w-full rounded-full border px-2.5 py-1 text-[11px] font-medium motion-safe:transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${FOCUS_RING_CLS} ${
                        isSelected
                          ? 'border-[#C86D4E] bg-[#C86D4E] text-white'
                          : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
                      }`}
                    >
                      {isSelected ? (
                        <Check className="w-3 h-3 shrink-0" aria-hidden="true" />
                      ) : (
                        <Plus className="w-3 h-3 shrink-0" aria-hidden="true" />
                      )}
                      <span className="truncate max-w-[200px]">{item.name}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* 搜索与筛选区 */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative min-w-0 flex-1">
                <label htmlFor={searchInputId} className="sr-only">
                  搜索 LoRA（支持名称或 #槽号）
                </label>
                <Search
                  className="w-3.5 h-3.5 text-[#8C7F74] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                  aria-hidden="true"
                />
                <input
                  id={searchInputId}
                  type="search"
                  data-testid="imggen-moss-lora-search"
                  value={searchQuery}
                  onChange={(e) => {
                    setSearchQuery(e.target.value);
                    setVisibleCount(PAGE_SIZE);
                  }}
                  placeholder="搜索 LoRA 名称或 #槽号（如 #85、水彩、画师）"
                  className={`${INPUT_CLS} pl-8`}
                />
              </div>

              {unavailableCount > 0 && (
                <label
                  htmlFor={showUnavailableId}
                  className="inline-flex items-center gap-1.5 text-[11px] text-[#6E6259] cursor-pointer select-none shrink-0"
                >
                  <input
                    id={showUnavailableId}
                    type="checkbox"
                    checked={showUnavailable}
                    onChange={(e) => {
                      setShowUnavailable(e.target.checked);
                      setVisibleCount(PAGE_SIZE);
                    }}
                    className="rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] focus:ring-[#C86D4E]"
                  />
                  显示未挂载 ({unavailableCount})
                </label>
              )}
            </div>

            {/* 作用域过滤胶囊 */}
            <div
              role="group"
              aria-label="按作用域筛选 LoRA"
              className="flex flex-wrap gap-1.5"
            >
              {(
                [
                  { id: 'all', label: `全部 ${scopeCounts.all}` },
                  { id: 'public', label: `公共 ${scopeCounts.public}` },
                  { id: 'hidden', label: `隐藏扩展 ${scopeCounts.hidden}` },
                  { id: 'edit', label: `人物一致性 ${scopeCounts.edit}` },
                  { id: 'favorites', label: `仅收藏 ${scopeCounts.favorites}` },
                ] as Array<{ id: ScopeFilter; label: string }>
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  data-testid={`imggen-moss-lora-scope-${tab.id}`}
                  aria-pressed={scopeFilter === tab.id}
                  onClick={() => {
                    setScopeFilter(tab.id);
                    if (tab.id === 'edit') {
                      setCategoryFilter('all');
                    }
                    setVisibleCount(PAGE_SIZE);
                  }}
                  className={pillCls(scopeFilter === tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* 分类过滤胶囊 */}
            <div
              role="group"
              aria-label="按分类筛选 LoRA"
              className="flex flex-wrap gap-1.5"
            >
              {FILTER_CATEGORIES.map((cat) => (
                <button
                  key={cat.id}
                  type="button"
                  data-testid={`imggen-moss-lora-cat-${cat.id}`}
                  aria-pressed={categoryFilter === cat.id}
                  onClick={() => {
                    setCategoryFilter(cat.id);
                    if (cat.id !== 'all' && scopeFilter === 'edit') {
                      setScopeFilter('all');
                    }
                    setVisibleCount(PAGE_SIZE);
                  }}
                  className={pillCls(categoryFilter === cat.id)}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          </div>

          {/* 人物一致性规则提醒 */}
          {hasVisibleEditItem && (
            <p className="text-[11px] text-[#6E6259] leading-relaxed">
              提示：人物一致性编辑 LoRA 每次最多启用 1 个（选择另一个时将自动替换），须携带参考图且不支持 4K；
              <strong className="text-[#5A4F47]">#85 二次元人物一致性</strong> 仅支持单参考图且服务端自动升至 max 档 + sgm_uniform。
            </p>
          )}

          {/* 可选目录列表 */}
          {filteredItems.length === 0 ? (
            <p
              role="status"
              className="rounded-xl border border-dashed border-[#DDD3C5] bg-[#FFFDFA] px-4 py-5 text-center text-xs text-[#7D7066]"
            >
              {scopeFilter === 'favorites'
                ? '暂无匹配的收藏 LoRA，点击目录右侧星标即可收藏。'
                : '没有符合当前筛选条件的 LoRA。'}
            </p>
          ) : (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-[11px] text-[#7D7066] tabular-nums">
                <span>
                  匹配 {filteredItems.length} 项 · 当前显示{' '}
                  {Math.min(visibleCount, filteredItems.length)} 项
                </span>
                {atMixLimit && (
                  <span className="text-[#9E3F24] font-medium">已达混用上限 {maxMix} 项</span>
                )}
              </div>

              <div className="grid grid-cols-1 gap-1.5" data-testid="imggen-moss-lora-list">
                {filteredItems.slice(0, visibleCount).map((item) => {
                  const isSelected = selectedSlotSet.has(item.slot);
                  const trimmedName = item.name.trim();
                  const isFav = Boolean(trimmedName && favoriteNameSet.has(trimmedName));
                  const isEdit = item.kind === 'edit';
                  const animeEdit = isAnimeEditLora(item);
                  const recStrength = getMossLoraDefaultStrength(item);
                  const disabled = !isSelected && (!item.available || (atMixLimit && !isEdit));

                  return (
                    <div key={item.slot} className="flex items-center gap-1.5 min-w-0">
                      <button
                        type="button"
                        data-testid={`imggen-moss-lora-item-${item.slot}`}
                        aria-pressed={isSelected}
                        disabled={disabled}
                        onClick={() => handleToggleCatalogItem(item)}
                        className={`flex min-w-0 flex-1 items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left motion-safe:transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${FOCUS_RING_CLS} ${
                          isSelected
                            ? 'border-[#C86D4E] bg-[#FFF8F4] ring-1 ring-[#C86D4E]/15'
                            : 'border-[#E8E0D5] bg-[#FFFDFA] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
                        }`}
                      >
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <span className="rounded-md bg-[#F3EFE9] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#5A4F47] tabular-nums shrink-0">
                              #{item.slot}
                            </span>
                            <span className="text-xs font-medium text-[#2C2520] break-words">
                              {item.name}
                            </span>
                          </div>
                          <div className="flex flex-wrap items-center gap-1">
                            {item.scope === 'hidden' && (
                              <span className="inline-flex items-center rounded-full border border-[#E4D4EC] bg-[#F5EEF8] px-1.5 py-0.5 text-[10px] font-medium text-[#7A4C8F]">
                                隐藏扩展
                              </span>
                            )}
                            {isEdit && (
                              <span className="inline-flex items-center rounded-full border border-[#D3DFEC] bg-[#EEF2F7] px-1.5 py-0.5 text-[10px] font-medium text-[#3F5872]">
                                人物一致性
                              </span>
                            )}
                            {animeEdit && (
                              <span className="inline-flex items-center rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-1.5 py-0.5 text-[10px] font-medium text-[#B35B3D]">
                                单参考图 · 自动升 max + sgm_uniform
                              </span>
                            )}
                            {item.available && recStrength !== 0.6 && (
                              <span className="text-[10px] text-[#7D7066] tabular-nums">
                                推荐权重 {recStrength}
                              </span>
                            )}
                            {!item.available && (
                              <span className="text-[10px] font-medium text-[#9E2F2A]">未挂载</span>
                            )}
                          </div>
                        </div>

                        <span
                          aria-hidden="true"
                          className={`inline-flex h-6 w-6 items-center justify-center rounded-full border shrink-0 ${
                            isSelected
                              ? 'border-[#C86D4E] bg-[#C86D4E] text-white'
                              : 'border-[#DDD3C5] bg-white text-[#7D7066]'
                          }`}
                        >
                          {isSelected ? (
                            <Check className="w-3.5 h-3.5" />
                          ) : (
                            <Plus className="w-3.5 h-3.5" />
                          )}
                        </span>
                      </button>

                      <button
                        type="button"
                        data-testid={`imggen-moss-lora-fav-${item.slot}`}
                        disabled={!trimmedName}
                        aria-pressed={isFav}
                        aria-label={isFav ? `取消收藏 #${item.slot}` : `收藏 #${item.slot}`}
                        title={!trimmedName ? '无名称 LoRA 暂不支持收藏' : isFav ? '取消收藏' : '收藏到快捷栏'}
                        onClick={() => handleToggleFavorite(trimmedName)}
                        className={`rounded-xl border border-[#E8E0D5] bg-[#FFFDFA] hover:bg-[#F5EFE6] p-2.5 disabled:opacity-40 cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                      >
                        <Star
                          className={`w-3.5 h-3.5 ${
                            isFav ? 'text-[#C78D30] fill-current' : 'text-[#8C7F74]'
                          }`}
                          aria-hidden="true"
                        />
                      </button>
                    </div>
                  );
                })}
              </div>

              {/* 分页展开控制 */}
              {filteredItems.length > visibleCount && (
                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    data-testid="imggen-moss-lora-show-more"
                    onClick={() => setVisibleCount((prev) => prev + PAGE_SIZE)}
                    className={`rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#F5EFE6] px-3.5 py-1.5 text-xs font-medium text-[#5A4F47] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    展开更多（+{Math.min(PAGE_SIZE, filteredItems.length - visibleCount)}）
                  </button>
                  <button
                    type="button"
                    data-testid="imggen-moss-lora-show-all"
                    onClick={() => setVisibleCount(filteredItems.length)}
                    className={`rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3.5 py-1.5 text-xs font-medium text-[#B35B3D] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    展开全部（剩余 {filteredItems.length - visibleCount} 项）
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default MossLoraPicker;
