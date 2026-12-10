import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react';
import { Check, ChevronDown, KeyRound, X } from 'lucide-react';

export interface ModelComboboxGroup {
  groupId: string | null;
  groupLabel: string;
  options: string[];
}

export interface ModelComboboxProps {
  value: string;
  onChange: (value: string) => void;
  options: string[];
  groupedOptions?: ModelComboboxGroup[];
  selectedGroupId?: string | null;
  onSelectOption?: (modelId: string, groupId: string | null) => void;
  placeholder?: string;
  emptyPlaceholder?: string;
  testId?: string;
  disabled?: boolean;
  ariaLabel?: string;
}

interface ComboboxEntry {
  key: string;
  model: string;
  groupId: string | null;
  groupLabel: string | null;
}

interface NormalizedGroup {
  groupKey: string;
  groupId: string | null;
  groupLabel: string;
  options: string[];
}

function dedupeModels(rawList: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of rawList) {
    const item = typeof raw === 'string' ? raw.trim() : '';
    if (item && !seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}

export function ModelCombobox({
  value,
  onChange,
  options,
  groupedOptions,
  selectedGroupId,
  onSelectOption,
  placeholder = '下拉选择或手输模型 ID',
  emptyPlaceholder = '输入模型 ID（如 gemini-2.5-pro）',
  testId,
  disabled = false,
  ariaLabel,
}: ModelComboboxProps) {
  const listboxId = useId();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const [open, setOpen] = useState(false);
  const [isFiltering, setIsFiltering] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState(-1);
  const [dropUp, setDropUp] = useState(false);
  const [alignRight, setAlignRight] = useState(false);

  const normalizedFlatOptions = useMemo(() => dedupeModels(options), [options]);

  const normalizedGroups = useMemo<NormalizedGroup[]>(() => {
    if (!Array.isArray(groupedOptions) || groupedOptions.length < 2) {
      return [];
    }
    return groupedOptions.map((grp, idx) => ({
      groupKey: `${grp.groupId ?? '__null__'}::${idx}`,
      groupId: grp.groupId ?? null,
      groupLabel: (grp.groupLabel || '').trim() || `分组 ${idx + 1}`,
      options: dedupeModels(Array.isArray(grp.options) ? grp.options : []),
    }));
  }, [groupedOptions]);

  const groupedTotalCount = useMemo(
    () => normalizedGroups.reduce((sum, g) => sum + g.options.length, 0),
    [normalizedGroups],
  );

  const isGroupedMode = normalizedGroups.length >= 2 && groupedTotalCount > 0;

  const allEntries = useMemo<ComboboxEntry[]>(() => {
    if (isGroupedMode) {
      const entries: ComboboxEntry[] = [];
      for (const grp of normalizedGroups) {
        for (const model of grp.options) {
          entries.push({
            key: `${grp.groupKey}::${model}`,
            model,
            groupId: grp.groupId,
            groupLabel: grp.groupLabel,
          });
        }
      }
      return entries;
    }
    return normalizedFlatOptions.map((model) => ({
      key: model,
      model,
      groupId: null,
      groupLabel: null,
    }));
  }, [isGroupedMode, normalizedFlatOptions, normalizedGroups]);

  const allModelSet = useMemo(() => new Set(allEntries.map((e) => e.model)), [allEntries]);

  const totalOptionCount = allEntries.length;
  const hasOptions = totalOptionCount > 0;
  const trimmedValue = value.trim();

  const { displayedGroups, displayedEntries } = useMemo(() => {
    if (isGroupedMode) {
      const needle = isFiltering && trimmedValue ? trimmedValue.toLowerCase() : '';
      const groups: Array<NormalizedGroup & { items: Array<{ entry: ComboboxEntry; flatIndex: number }> }> = [];
      const entries: ComboboxEntry[] = [];

      for (const grp of normalizedGroups) {
        const matchedModels = needle
          ? grp.options.filter((m) => m.toLowerCase().includes(needle))
          : grp.options;

        if (needle && matchedModels.length === 0) {
          continue;
        }

        const items: Array<{ entry: ComboboxEntry; flatIndex: number }> = [];
        for (const model of matchedModels) {
          const entry: ComboboxEntry = {
            key: `${grp.groupKey}::${model}`,
            model,
            groupId: grp.groupId,
            groupLabel: grp.groupLabel,
          };
          const flatIndex = entries.length;
          entries.push(entry);
          items.push({ entry, flatIndex });
        }

        groups.push({
          ...grp,
          options: matchedModels,
          items,
        });
      }

      return { displayedGroups: groups, displayedEntries: entries };
    }

    const filtered =
      !isFiltering || !trimmedValue
        ? allEntries
        : allEntries.filter((e) => e.model.toLowerCase().includes(trimmedValue.toLowerCase()));

    return {
      displayedGroups: [],
      displayedEntries: filtered,
    };
  }, [allEntries, isFiltering, isGroupedMode, normalizedGroups, trimmedValue]);

  const isEntrySelected = useCallback(
    (entry: ComboboxEntry): boolean => {
      if (entry.model !== value) return false;
      if (isGroupedMode && selectedGroupId !== undefined) {
        return entry.groupId === selectedGroupId;
      }
      return true;
    },
    [isGroupedMode, selectedGroupId, value],
  );

  const findSelectedIndex = useCallback(
    (entries: ComboboxEntry[]): number => {
      const exactIdx = entries.findIndex((entry) => isEntrySelected(entry));
      if (exactIdx >= 0) return exactIdx;
      if (value) {
        return entries.findIndex((entry) => entry.model === value);
      }
      return -1;
    },
    [isEntrySelected, value],
  );

  const showCustomHint = useMemo(() => {
    if (!trimmedValue) return false;
    return !allModelSet.has(trimmedValue);
  }, [allModelSet, trimmedValue]);

  const showMenu = open && !disabled && hasOptions;

  const updateMenuPlacement = useCallback(() => {
    const el = containerRef.current;
    if (!el || typeof window === 'undefined') return;
    const rect = el.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    const spaceAbove = rect.top;
    setDropUp(spaceBelow < 240 && spaceAbove > spaceBelow);
    const minMenuWidth = Math.max(rect.width, 320);
    const overflowsRight = rect.left + minMenuWidth > window.innerWidth - 16;
    const isNarrowRightCol = rect.width < 260 && rect.left > window.innerWidth / 2;
    setAlignRight(overflowsRight || isNarrowRightCol);
  }, []);

  const closeMenu = useCallback(() => {
    setOpen(false);
    setIsFiltering(false);
    setHighlightedIndex(-1);
  }, []);

  const openFullList = useCallback(() => {
    if (disabled || !hasOptions) return;
    updateMenuPlacement();
    setIsFiltering(false);
    setOpen(true);
    const selectedIdx = findSelectedIndex(allEntries);
    setHighlightedIndex(selectedIdx >= 0 ? selectedIdx : 0);
  }, [allEntries, disabled, findSelectedIndex, hasOptions, updateMenuPlacement]);

  // Close when clicking or focusing outside the combobox
  useEffect(() => {
    if (!open) return;

    const handlePointerOutside = (event: MouseEvent) => {
      if (!containerRef.current?.contains(event.target as Node)) {
        closeMenu();
      }
    };

    const handleFocusOutside = (event: FocusEvent) => {
      if (!containerRef.current?.contains(event.target as Node)) {
        closeMenu();
      }
    };

    document.addEventListener('mousedown', handlePointerOutside);
    document.addEventListener('focusin', handleFocusOutside);
    return () => {
      document.removeEventListener('mousedown', handlePointerOutside);
      document.removeEventListener('focusin', handleFocusOutside);
    };
  }, [open, closeMenu]);

  // Keep highlighted option within bounds when filtered list changes
  useEffect(() => {
    optionRefs.current.length = displayedEntries.length;
    if (!showMenu) return;
    if (displayedEntries.length === 0) {
      setHighlightedIndex(-1);
      return;
    }
    setHighlightedIndex((prev) => {
      if (prev >= 0 && prev < displayedEntries.length) return prev;
      const selectedIdx = findSelectedIndex(displayedEntries);
      return selectedIdx >= 0 ? selectedIdx : 0;
    });
  }, [displayedEntries, findSelectedIndex, showMenu]);

  // Scroll active option into view on keyboard navigation
  useEffect(() => {
    if (!showMenu || highlightedIndex < 0) return;
    optionRefs.current[highlightedIndex]?.scrollIntoView({ block: 'nearest' });
  }, [highlightedIndex, showMenu]);

  const handleSelectEntry = (entry: ComboboxEntry) => {
    onChange(entry.model);
    onSelectOption?.(entry.model, entry.groupId);
    closeMenu();
  };

  const handleSelectCustom = (modelId: string) => {
    onChange(modelId);
    closeMenu();
  };

  const handleInputChange = (nextVal: string) => {
    onChange(nextVal);
    const hasQuery = nextVal.trim().length > 0;
    setIsFiltering(hasQuery);
    if (hasOptions) {
      updateMenuPlacement();
      setOpen(true);
      setHighlightedIndex(0);
    } else if (!hasQuery) {
      setOpen(false);
    }
  };

  const handleClear = () => {
    onChange('');
    setIsFiltering(false);
    if (hasOptions) {
      updateMenuPlacement();
      setOpen(true);
      setHighlightedIndex(0);
    } else {
      setOpen(false);
    }
    inputRef.current?.focus();
  };

  const handleToggleChevron = () => {
    if (disabled || !hasOptions) return;
    if (open) {
      closeMenu();
    } else {
      openFullList();
      inputRef.current?.focus();
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (disabled) return;

    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (!open) {
        openFullList();
        return;
      }
      if (displayedEntries.length > 0) {
        setHighlightedIndex((prev) =>
          prev < 0 || prev >= displayedEntries.length - 1 ? 0 : prev + 1,
        );
      }
      return;
    }

    if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) {
        if (hasOptions) {
          updateMenuPlacement();
          setIsFiltering(false);
          setOpen(true);
          setHighlightedIndex(allEntries.length - 1);
        }
        return;
      }
      if (displayedEntries.length > 0) {
        setHighlightedIndex((prev) =>
          prev <= 0 ? displayedEntries.length - 1 : prev - 1,
        );
      }
      return;
    }

    if (e.key === 'Enter') {
      if (e.nativeEvent.isComposing || e.keyCode === 229) {
        return;
      }
      if (showMenu) {
        e.preventDefault();
        if (highlightedIndex >= 0 && highlightedIndex < displayedEntries.length) {
          handleSelectEntry(displayedEntries[highlightedIndex]);
        } else {
          if (trimmedValue) {
            onChange(trimmedValue);
          }
          closeMenu();
        }
      }
      return;
    }

    if (e.key === 'Escape') {
      if (open) {
        e.preventDefault();
        closeMenu();
      }
      return;
    }

    if (e.key === 'Tab') {
      if (open) {
        closeMenu();
      }
    }
  };

  const hasClearBtn = !disabled && value.length > 0;
  const rightPadClass =
    hasOptions && hasClearBtn
      ? 'pr-12'
      : hasOptions || hasClearBtn
        ? 'pr-8'
        : 'pr-3';

  const renderOptionButton = (entry: ComboboxEntry, idx: number) => {
    const isSelected = isEntrySelected(entry);
    const isHighlighted = idx === highlightedIndex;
    return (
      <button
        key={entry.key}
        ref={(el) => {
          optionRefs.current[idx] = el;
        }}
        type="button"
        role="option"
        aria-selected={isSelected}
        data-testid="model-combobox-option"
        data-value={entry.model}
        data-group-id={entry.groupId ?? ''}
        onMouseDown={(e) => e.preventDefault()}
        onMouseEnter={() => setHighlightedIndex(idx)}
        onClick={() => handleSelectEntry(entry)}
        className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-xl text-left text-xs font-mono transition-colors cursor-pointer ${
          isSelected
            ? `bg-[#FCEEE8] text-[#B35B3D] font-medium ${
                isHighlighted ? 'ring-1 ring-[#E8BFA9]' : ''
              }`
            : isHighlighted
              ? 'bg-[#FAF7F2] text-[#2C2520]'
              : 'text-[#2C2520] hover:bg-[#FAF7F2]'
        }`}
      >
        <span className="truncate" title={entry.model}>
          {entry.model}
        </span>
        {isSelected && <Check className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" />}
      </button>
    );
  };

  return (
    <div ref={containerRef} className={`relative w-full ${showMenu ? 'z-40' : ''}`}>
      <div className="relative flex items-center">
        <input
          ref={inputRef}
          type="text"
          role="combobox"
          aria-label={ariaLabel}
          aria-autocomplete="list"
          aria-expanded={showMenu}
          aria-controls={showMenu ? listboxId : undefined}
          autoComplete="off"
          spellCheck={false}
          disabled={disabled}
          data-testid={testId}
          value={value}
          onChange={(e) => handleInputChange(e.target.value)}
          onFocus={() => {
            if (!open && hasOptions) {
              openFullList();
            }
          }}
          onClick={() => {
            if (!open && hasOptions) {
              openFullList();
            }
          }}
          onKeyDown={handleKeyDown}
          placeholder={hasOptions ? placeholder : emptyPlaceholder}
          className={`w-full pl-3 ${rightPadClass} py-2 rounded-xl border text-xs font-mono text-[#2C2520] placeholder:text-[#A3968A] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E] disabled:opacity-50 ${
            showMenu
              ? 'bg-white border-[#C86D4E] ring-2 ring-[#C86D4E]/15'
              : 'bg-[#FAF7F2] border-[#E8E0D5] focus:bg-white focus:border-[#C86D4E] focus:ring-2 focus:ring-[#C86D4E]/15'
          }`}
        />

        {(hasClearBtn || (hasOptions && !disabled)) && (
          <div className="absolute right-1 top-1/2 -translate-y-1/2 flex items-center">
            {hasClearBtn && (
              <button
                type="button"
                tabIndex={-1}
                data-testid="model-combobox-clear"
                aria-label="清空模型 ID"
                onMouseDown={(e) => e.preventDefault()}
                onClick={handleClear}
                className="p-1 rounded-lg text-[#9C8F84] hover:text-[#2C2520] hover:bg-[#EFE9DF] transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}

            {hasOptions && !disabled && (
              <button
                type="button"
                tabIndex={-1}
                data-testid="model-combobox-toggle"
                aria-label={showMenu ? '收起模型列表' : '展开模型列表'}
                onMouseDown={(e) => e.preventDefault()}
                onClick={handleToggleChevron}
                className="p-1 rounded-lg text-[#8C7F74] hover:text-[#B35B3D] hover:bg-[#FCEEE8]/70 transition-colors cursor-pointer"
              >
                <ChevronDown
                  className={`w-3.5 h-3.5 transition-transform duration-150 ${
                    showMenu ? 'rotate-180 text-[#C86D4E]' : ''
                  }`}
                />
              </button>
            )}
          </div>
        )}
      </div>

      {showMenu && (
        <div
          id={listboxId}
          role="listbox"
          data-testid="model-combobox-menu"
          className={`absolute ${alignRight ? 'right-0' : 'left-0'} z-40 ${
            dropUp ? 'bottom-full mb-1.5' : 'top-full mt-1.5'
          } min-w-full sm:min-w-[max(100%,260px)] max-w-[min(26rem,calc(100vw-2rem))] bg-white border border-[#E8E0D5] rounded-2xl shadow-[0_10px_28px_rgba(44,37,32,0.12)] overflow-hidden`}
        >
          {hasOptions && (
            <div className="px-3 py-1.5 bg-[#FCFBF8] border-b border-[#F2ECE3] flex items-center justify-between gap-3 text-[11px] text-[#8C7F74]">
              <span className="whitespace-nowrap shrink-0">
                {isFiltering
                  ? `匹配模型 (${displayedEntries.length}/${totalOptionCount})`
                  : isGroupedMode
                    ? `按 Key 分组 (${totalOptionCount} · ${normalizedGroups.length} 组)`
                    : `全部已存模型 (${totalOptionCount})`}
              </span>
              {isFiltering ? (
                <button
                  type="button"
                  tabIndex={-1}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    setIsFiltering(false);
                    const selectedIdx = findSelectedIndex(allEntries);
                    setHighlightedIndex(selectedIdx >= 0 ? selectedIdx : 0);
                  }}
                  className="text-[#B35B3D] hover:underline font-medium whitespace-nowrap shrink-0 cursor-pointer"
                >
                  显示全部
                </button>
              ) : (
                <span className="text-[10px] text-[#A3968A] whitespace-nowrap shrink-0">
                  输入可筛选
                </span>
              )}
            </div>
          )}

          <div className="max-h-64 overflow-y-auto p-1.5 space-y-1">
            {displayedEntries.length > 0 ? (
              isGroupedMode ? (
                displayedGroups.map((grp, grpIdx) => (
                  <div
                    key={grp.groupKey}
                    className={grpIdx > 0 ? 'pt-1 border-t border-[#F2ECE3]' : ''}
                  >
                    <div
                      data-testid="model-combobox-group-header"
                      data-group-id={grp.groupId ?? ''}
                      className="px-2.5 py-1 mb-0.5 rounded-lg bg-[#F7F2EA] text-[10px] font-semibold text-[#7A6B5D] flex items-center justify-between gap-2"
                    >
                      <span className="inline-flex items-center gap-1 min-w-0 truncate">
                        <KeyRound className="w-3 h-3 text-[#C86D4E] shrink-0" />
                        <span className="truncate">{grp.groupLabel}</span>
                      </span>
                      <span className="text-[10px] font-normal text-[#9C8F84] shrink-0">
                        {grp.items.length} 个
                      </span>
                    </div>

                    {grp.items.length > 0 ? (
                      <div className="space-y-0.5">
                        {grp.items.map(({ entry, flatIndex }) =>
                          renderOptionButton(entry, flatIndex),
                        )}
                      </div>
                    ) : (
                      <div className="px-3 py-1.5 text-[11px] text-[#A3968A] italic">
                        该分组暂无已存模型
                      </div>
                    )}
                  </div>
                ))
              ) : (
                <div className="space-y-0.5">
                  {displayedEntries.map((entry, idx) => renderOptionButton(entry, idx))}
                </div>
              )
            ) : (
              <div className="px-3 py-2 text-[11px] text-[#9C8F84]">
                已存模型中无匹配项
              </div>
            )}
          </div>

          {showCustomHint && (
            <div className="p-1.5 border-t border-[#F2ECE3] bg-[#FCFBF8]">
              <button
                type="button"
                data-testid="model-combobox-custom-option"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleSelectCustom(trimmedValue)}
                className="w-full flex items-center justify-between gap-2 px-3 py-2 rounded-xl text-left text-xs text-[#6E6259] hover:bg-[#FAF7F2] hover:text-[#2C2520] transition-colors cursor-pointer"
              >
                <span className="truncate">
                  使用手输模型：
                  <span className="font-mono font-medium text-[#B35B3D]">
                    {trimmedValue}
                  </span>
                </span>
                <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#F2ECE3] text-[#6E6259] shrink-0">
                  自定义
                </span>
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
