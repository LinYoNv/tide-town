import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  AlertCircle,
  BedDouble,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  FileText,
  Loader2,
  RotateCcw,
  Save,
  Shirt,
  UserRound,
  X,
} from 'lucide-react';
import { ApiError, api } from '../lib/api';
import type { Character, CharacterDefaultRoutine, CharacterUpsertPayload, TownPlace } from '../lib/types';
import { useAppStore } from '../stores/appStore';

export const KNOWN_ROUTINE_KEYS = new Set(['bedroom_room_id', 'wake_hour', 'sleep_hour', 'favorite_rooms', 'default_outfit']);
export const PRIVATE_BEDROOM_IDS = new Set(['home_my_bedroom', 'home_char_a_bedroom', 'home_char_b_bedroom']);
export const DEFAULT_OUTFIT_MAX_CHARS = 80;
export const APPEARANCE_TAGS_MAX_CHARS = 500;
export const ROUTINE_HOUR_OPTIONS: Array<{ value: string; label: string }> = Array.from(
  { length: 24 },
  (_, h) => ({ value: String(h), label: `${String(h).padStart(2, '0')}:00` }),
);

export interface RoomMeta { placeId: string; placeName: string; roomName: string; fullLabel: string; }
export interface RoutineSummaryBadges {
  bedroomName: string | null; sleepWakeText: string | null;
  favRoomNames: string[]; defaultOutfit: string | null; hasAny: boolean;
}
export interface CharacterFormState {
  editingId: string | null; name: string; aliasesText: string; short_bio: string; persona_text: string;
  appearance_tags: string; room_id: string; activity_text: string; enabled: boolean; routine_bedroom_room_id: string;
  routine_wake_hour: string; routine_sleep_hour: string; routine_favorite_rooms: string[];
  routine_default_outfit: string; routine_extra: Record<string, unknown>;
}
export const EMPTY_CHAR_FORM: CharacterFormState = {
  editingId: null, name: '', aliasesText: '', short_bio: '', persona_text: '', appearance_tags: '', room_id: '',
  activity_text: '', enabled: true, routine_bedroom_room_id: '', routine_wake_hour: '',
  routine_sleep_hour: '', routine_favorite_rooms: [], routine_default_outfit: '', routine_extra: {},
};

export interface CharacterFormFocusRequest {
  field: 'name' | 'persona_text' | 'appearance_tags';
  seq: number;
}

export interface CharacterFormPanelProps {
  mode: 'create' | 'edit';
  character?: Character | null;
  places: TownPlace[];
  /** Visual container mode: 'inline' renders a single flat storybook card; 'dialog' fits flush inside a native <dialog>. */
  variant?: 'inline' | 'dialog';
  /** Optional external heading ID so a host <dialog aria-labelledby> can bind directly to the form heading. */
  titleId?: string;
  /** Focus the character name field automatically when mounted (e.g. inside create modal). */
  autoFocusName?: boolean;
  /** Optional imperative focus request (e.g. jump straight to appearance_tags from CharacterRefDrawer). */
  focusFieldRequest?: CharacterFormFocusRequest | null;
  /** Optional external inline error message displayed inside the form (never obscured by modal backdrop). */
  submitError?: string | null;
  onSaved: (saved: Character) => void | Promise<void>;
  onCancel?: () => void;
  onDirtyChange?: (dirty: boolean) => void;
  onSavingChange?: (saving: boolean) => void;
}

type ValidatedField = 'name' | 'persona_text' | 'appearance_tags' | 'routine_default_outfit';

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full px-3 py-2.5 rounded-xl bg-[#FAF7F2]/80 focus:bg-white border border-[#E5DACB] text-base sm:text-sm text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] motion-safe:transition-colors';
const ROUTINE_INPUT_CLS =
  'w-full px-3 py-2 rounded-xl bg-[#FAF7F2]/80 focus:bg-white border border-[#E5DACB] text-sm sm:text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] motion-safe:transition-colors';
const LABEL_CLS = 'block text-xs font-medium text-[#5C5148] mb-1';
const SECTION_LEGEND_CLS =
  'flex items-center gap-1.5 text-xs font-bold text-[#3E352E] tracking-wide';
const ERROR_TEXT_CLS = 'mt-1.5 flex items-center gap-1.5 text-xs text-[#A63530]';

const isValidHour = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 23;
const filterRoomIds = (raw: unknown): string[] =>
  Array.isArray(raw) ? raw.filter((id): id is string => typeof id === 'string' && id.trim() !== '') : [];

function formatFormApiError(err: unknown, fallbackMessage: string): string {
  if (err instanceof ApiError) {
    const msg = err.message || fallbackMessage;
    return err.code ? `[${err.code}] ${msg}` : msg;
  }
  if (err instanceof Error) {
    return err.message || fallbackMessage;
  }
  return fallbackMessage;
}

export const isPrivateBedroomRoom = (
  room: { id: string; name: string; room_role?: string | null },
  userBedroomRoomId?: string | null,
): boolean => {
  if (room.room_role === 'user_bedroom' || room.room_role === 'char_bedroom') return true;
  if (userBedroomRoomId && room.id === userBedroomRoomId) return true;
  if (
    room.room_role === 'living' ||
    room.room_role === 'kitchen' ||
    room.room_role === 'bath' ||
    room.room_role === 'public' ||
    room.room_role === 'private_excluded'
  ) {
    return false;
  }
  return PRIVATE_BEDROOM_IDS.has(room.id) || room.name.includes('卧室');
};

export const isUserBedroomRoom = (
  room: { id: string; room_role?: string | null },
  userBedroomRoomId?: string | null,
): boolean => {
  if (room.room_role === 'user_bedroom') return true;
  if (userBedroomRoomId) return room.id === userBedroomRoomId;
  return room.id === 'home_my_bedroom';
};

export const isSecretBasementRoom = (room: {
  id: string;
  name?: string | null;
  floor_id?: string | null;
  room_role?: string | null;
  auto_schedule_excluded?: boolean;
}): boolean => {
  if (room.room_role === 'private_excluded' || room.auto_schedule_excluded === true) {
    return true;
  }
  const id = room.id.trim().toLowerCase();
  const floorId = (room.floor_id ?? '').trim().toLowerCase();
  const name = (room.name ?? '').trim();
  return (
    id === 'home_secret_basement' ||
    id.includes('secret_basement') ||
    id.includes('basement') ||
    /^b\d+$/.test(floorId) ||
    name.includes('地下室') ||
    name.includes('密室')
  );
};
const pickDefaultCreateRoomId = (places: TownPlace[]): string => {
  for (const pl of places) {
    const candidate = pl.rooms.find((r) => !isSecretBasementRoom(r));
    if (candidate) return candidate.id;
  }
  return places[0]?.rooms[0]?.id ?? '';
};
export const bedroomSortRank = (
  room: { id: string; name: string; room_role?: string | null },
  userBedroomRoomId?: string | null,
): number => {
  if (isUserBedroomRoom(room, userBedroomRoomId)) return 3;
  if (room.id === 'home_char_a_bedroom') return 0;
  if (room.id === 'home_char_b_bedroom') return 1;
  if (room.room_role === 'char_bedroom') return 1;
  return 2;
};
export const formatRoutineHour = (hour: number): string => `${String(hour).padStart(2, '0')}:00`;
export const parseRoutineHourToFormValue = (val: unknown): string => (isValidHour(val) ? String(val) : '');
export const extractUnknownRoutineFields = (routine?: CharacterDefaultRoutine): Record<string, unknown> =>
  routine && typeof routine === 'object'
    ? Object.fromEntries(Object.entries(routine).filter(([k]) => !KNOWN_ROUTINE_KEYS.has(k)))
    : {};
export const parseAliasesText = (raw: string): string[] =>
  Array.from(new Set(raw.split(/[,，、\n]+/).map((s) => s.trim()).filter(Boolean)));

export function buildRoutinePayload(form: CharacterFormState): CharacterDefaultRoutine {
  const next: CharacterDefaultRoutine = { ...form.routine_extra };
  if (form.routine_bedroom_room_id.trim()) next.bedroom_room_id = form.routine_bedroom_room_id.trim();
  const wake = form.routine_wake_hour !== '' ? Number.parseInt(form.routine_wake_hour, 10) : NaN;
  if (isValidHour(wake)) next.wake_hour = wake;
  const sleep = form.routine_sleep_hour !== '' ? Number.parseInt(form.routine_sleep_hour, 10) : NaN;
  if (isValidHour(sleep)) next.sleep_hour = sleep;
  const favRooms = Array.from(new Set(form.routine_favorite_rooms.map((s) => s.trim()).filter(Boolean)));
  if (favRooms.length > 0) next.favorite_rooms = favRooms;
  if (form.routine_default_outfit.trim()) next.default_outfit = form.routine_default_outfit.trim();
  return next;
}

export function buildRoomMetaById(places: TownPlace[]): Map<string, RoomMeta> {
  const map = new Map<string, RoomMeta>();
  for (const pl of places) for (const r of pl.rooms) {
    map.set(r.id, { placeId: pl.id, placeName: pl.name, roomName: r.name, fullLabel: `${pl.name} · ${r.name}` });
  }
  return map;
}

export function getRoutineSummaryBadges(ch: Character, roomMetaById: Map<string, RoomMeta>): RoutineSummaryBadges {
  const r = ch.default_routine;
  const bedroomId = typeof r?.bedroom_room_id === 'string' && r.bedroom_room_id ? r.bedroom_room_id : null;
  const bedroomName = bedroomId ? (roomMetaById.get(bedroomId)?.roomName ?? bedroomId) : null;
  const wake = isValidHour(r?.wake_hour) ? r.wake_hour : null;
  const sleep = isValidHour(r?.sleep_hour) ? r.sleep_hour : null;
  const sleepWakeText =
    wake !== null && sleep !== null ? `${formatRoutineHour(wake)}起 · ${formatRoutineHour(sleep)}睡`
      : wake !== null ? `${formatRoutineHour(wake)} 起床` : sleep !== null ? `${formatRoutineHour(sleep)} 入睡` : null;
  const favRoomNames = filterRoomIds(r?.favorite_rooms).map((id) => roomMetaById.get(id)?.roomName ?? id);
  const defaultOutfit = typeof r?.default_outfit === 'string' && r.default_outfit.trim() ? r.default_outfit.trim() : null;
  return {
    bedroomName, sleepWakeText, favRoomNames, defaultOutfit,
    hasAny: Boolean(bedroomName || sleepWakeText || favRoomNames.length > 0 || defaultOutfit),
  };
}

function buildFormState(mode: 'create' | 'edit', ch: Character | null | undefined, places: TownPlace[]): CharacterFormState {
  if (mode === 'edit' && ch) {
    const r = ch.default_routine ?? {};
    return {
      editingId: ch.id, name: ch.name, aliasesText: (ch.aliases ?? []).join(', '),
      short_bio: ch.short_bio ?? '',
      persona_text: ch.persona_text ?? '', // CRITICAL: never .trim() persona_text
      appearance_tags: ch.appearance_tags ?? '', // CRITICAL: never .trim() appearance_tags
      room_id: ch.room_id ?? '', activity_text: ch.activity_text ?? '', enabled: ch.enabled,
      routine_bedroom_room_id: typeof r.bedroom_room_id === 'string' ? r.bedroom_room_id : '',
      routine_wake_hour: parseRoutineHourToFormValue(r.wake_hour),
      routine_sleep_hour: parseRoutineHourToFormValue(r.sleep_hour),
      routine_favorite_rooms: filterRoomIds(r.favorite_rooms),
      routine_default_outfit: typeof r.default_outfit === 'string' ? r.default_outfit : '',
      routine_extra: extractUnknownRoutineFields(r),
    };
  }
  return { ...EMPTY_CHAR_FORM, room_id: pickDefaultCreateRoomId(places) };
}

const SCALAR_KEYS: Array<keyof Omit<CharacterFormState, 'routine_favorite_rooms' | 'routine_extra'>> = [
  'name', 'aliasesText', 'short_bio', 'persona_text', 'appearance_tags', 'room_id', 'activity_text',
  'enabled', 'routine_bedroom_room_id', 'routine_wake_hour', 'routine_sleep_hour', 'routine_default_outfit',
];
const isFormModified = (a: CharacterFormState, b: CharacterFormState): boolean =>
  SCALAR_KEYS.some((k) => a[k] !== b[k]) ||
  a.routine_favorite_rooms.length !== b.routine_favorite_rooms.length ||
  a.routine_favorite_rooms.some((id, i) => id !== b.routine_favorite_rooms[i]);

export function CharacterFormPanel({
  mode,
  character = null,
  places,
  variant = 'inline',
  titleId: externalTitleId,
  autoFocusName = false,
  focusFieldRequest = null,
  submitError = null,
  onSaved,
  onCancel,
  onDirtyChange,
  onSavingChange,
}: CharacterFormPanelProps) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const formId = useId();

  const [baseline, setBaseline] = useState<CharacterFormState>(() => buildFormState(mode, character, places));
  const [form, setForm] = useState<CharacterFormState>(() => buildFormState(mode, character, places));
  const [routineOpen, setRoutineOpen] = useState(true);
  const [saving, setSaving] = useState(false);
  const [internalSubmitError, setInternalSubmitError] = useState<string | null>(null);

  // Post-interaction validation state (mirrors native :user-invalid semantics + ARIA sync)
  const [interacted, setInteracted] = useState<Partial<Record<ValidatedField, boolean>>>({});
  const [blurred, setBlurred] = useState<Partial<Record<ValidatedField, boolean>>>({});
  const [submitAttempted, setSubmitAttempted] = useState(false);
  const [liveAnnouncement, setLiveAnnouncement] = useState('');

  const nameInputRef = useRef<HTMLInputElement | null>(null);
  const personaInputRef = useRef<HTMLTextAreaElement | null>(null);
  const appearanceTagsInputRef = useRef<HTMLTextAreaElement | null>(null);
  const outfitInputRef = useRef<HTMLInputElement | null>(null);
  const announceTimerRef = useRef<number | null>(null);

  const onDirtyChangeRef = useRef(onDirtyChange);
  onDirtyChangeRef.current = onDirtyChange;
  const onSavingChangeRef = useRef(onSavingChange);
  onSavingChangeRef.current = onSavingChange;
  const dirty = useMemo(() => isFormModified(form, baseline), [form, baseline]);

  const clearLiveAnnouncement = () => {
    if (announceTimerRef.current !== null) {
      window.clearTimeout(announceTimerRef.current);
      announceTimerRef.current = null;
    }
    setLiveAnnouncement('');
  };

  const scheduleLiveAnnouncement = (message: string) => {
    if (typeof window === 'undefined') return;
    if (announceTimerRef.current !== null) window.clearTimeout(announceTimerRef.current);
    setLiveAnnouncement('');
    // Brief delay so screen readers announce the newly focused control before the blur error
    announceTimerRef.current = window.setTimeout(() => {
      setLiveAnnouncement(message);
      announceTimerRef.current = null;
    }, 450);
  };

  const resetValidationState = () => {
    setInteracted({});
    setBlurred({});
    setSubmitAttempted(false);
    setInternalSubmitError(null);
    clearLiveAnnouncement();
  };

  const setField = <K extends keyof CharacterFormState>(key: K, value: CharacterFormState[K]) => {
    setForm((f) => ({ ...f, [key]: value }));
    setInternalSubmitError(null);
    const validatedKey: ValidatedField | null =
      key === 'name' || key === 'persona_text' || key === 'appearance_tags' || key === 'routine_default_outfit'
        ? key
        : null;
    if (validatedKey) {
      setInteracted((prev) => (prev[validatedKey] ? prev : { ...prev, [validatedKey]: true }));
      clearLiveAnnouncement();
    }
  };

  const applySnapshot = (next: CharacterFormState) => { setBaseline(next); setForm(next); };

  // Keep native Constraint Validation aligned for whitespace-only required values (without mutating persona_text)
  useEffect(() => {
    nameInputRef.current?.setCustomValidity(
      form.name.length > 0 && !form.name.trim() ? '请填写角色名称（不能仅为空白字符）' : '',
    );
  }, [form.name]);

  useEffect(() => {
    personaInputRef.current?.setCustomValidity(
      form.persona_text.length > 0 && !form.persona_text.trim() ? '请填写完整角色人设文本（不能仅为空白字符）' : '',
    );
  }, [form.persona_text]);

  useEffect(() => {
    applySnapshot(buildFormState(mode, character, places));
    setRoutineOpen(true);
    resetValidationState();
    onDirtyChangeRef.current?.(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, character?.id]);

  useEffect(() => {
    if (dirty) return;
    if (mode === 'create' && !form.room_id) {
      const defaultRoomId = pickDefaultCreateRoomId(places);
      if (defaultRoomId) {
        applySnapshot({ ...form, room_id: defaultRoomId });
        return;
      }
    }
    if (mode === 'edit' && character) {
      const incoming = buildFormState('edit', character, places);
      if (isFormModified(incoming, baseline)) applySnapshot(incoming);
    }
  }, [mode, character, places, dirty, form, baseline]);

  useEffect(() => { onDirtyChangeRef.current?.(dirty); }, [dirty]);
  useEffect(() => { onSavingChangeRef.current?.(saving); }, [saving]);
  useEffect(() => () => {
    if (announceTimerRef.current !== null) window.clearTimeout(announceTimerRef.current);
    onDirtyChangeRef.current?.(false);
    onSavingChangeRef.current?.(false);
  }, []);

  // Optional initial name focus (e.g. inside create modal)
  useEffect(() => {
    if (!autoFocusName || typeof window === 'undefined') return;
    const raf = window.requestAnimationFrame(() => {
      nameInputRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(raf);
  }, [autoFocusName]);

  // Optional imperative focus jump (e.g. "编辑外貌词" from CharacterRefDrawer)
  useEffect(() => {
    if (!focusFieldRequest || typeof window === 'undefined') return;
    const reducedMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const timer = window.setTimeout(() => {
      const target =
        focusFieldRequest.field === 'appearance_tags'
          ? appearanceTagsInputRef.current
          : focusFieldRequest.field === 'persona_text'
            ? personaInputRef.current
            : nameInputRef.current;
      if (!target) return;
      target.scrollIntoView({
        behavior: reducedMotion ? 'auto' : 'smooth',
        block: 'center',
      });
      target.focus({ preventScroll: true });
    }, 60);
    return () => window.clearTimeout(timer);
  }, [focusFieldRequest?.seq, focusFieldRequest?.field]);

  const showFieldError = (field: ValidatedField) =>
    Boolean(submitAttempted || (interacted[field] && blurred[field]));

  const nameError = showFieldError('name') && !form.name.trim() ? '请填写角色名称' : null;
  const personaError = showFieldError('persona_text') && !form.persona_text.trim() ? '请填写完整角色人设文本' : null;
  const appearanceTagsError =
    showFieldError('appearance_tags') && form.appearance_tags.length > APPEARANCE_TAGS_MAX_CHARS
      ? `永久外貌视觉标签不能超过 ${APPEARANCE_TAGS_MAX_CHARS} 个字符`
      : null;
  const outfitError =
    showFieldError('routine_default_outfit') && form.routine_default_outfit.trim().length > DEFAULT_OUTFIT_MAX_CHARS
      ? `默认穿搭风格不能超过 ${DEFAULT_OUTFIT_MAX_CHARS} 字`
      : null;

  const handleFieldBlur = (field: ValidatedField) => {
    setBlurred((prev) => (prev[field] ? prev : { ...prev, [field]: true }));
    if (!interacted[field] && !submitAttempted) return;
    if (field === 'name' && !form.name.trim()) {
      scheduleLiveAnnouncement('角色名称：请填写角色名称');
    } else if (field === 'persona_text' && !form.persona_text.trim()) {
      scheduleLiveAnnouncement('完整纯文本人设：请填写完整角色人设文本');
    } else if (field === 'appearance_tags' && form.appearance_tags.length > APPEARANCE_TAGS_MAX_CHARS) {
      scheduleLiveAnnouncement(`永久外貌视觉标签：不能超过 ${APPEARANCE_TAGS_MAX_CHARS} 个字符`);
    } else if (field === 'routine_default_outfit' && form.routine_default_outfit.trim().length > DEFAULT_OUTFIT_MAX_CHARS) {
      scheduleLiveAnnouncement(`默认穿搭风格：不能超过 ${DEFAULT_OUTFIT_MAX_CHARS} 字`);
    }
  };

  const activeWorld = useAppStore((s) => s.activeWorld);
  const worldShortName =
    activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  const userBedroomRoomId = activeWorld?.user_bedroom_room_id ?? null;

  const {
    roomMetaById,
    bedroomOptions,
    bedroomGroupLabel,
    otherPlaceRoomGroups,
    selectableBedroomIds,
    publicRoomCandidates,
  } = useMemo(() => {
    const bedroomOptions: Array<{ id: string; name: string; room_role?: string | null }> = [];
    const otherPlaceRoomGroups: Array<{ placeId: string; placeName: string; rooms: Array<{ id: string; name: string }> }> = [];
    const publicRoomCandidates: Array<{ id: string; name: string; placeName: string }> = [];
    const selectableBedroomIds = new Set<string>();
    const homePlace =
      (activeWorld?.home_place_id
        ? places.find((p) => p.id === activeWorld.home_place_id)
        : undefined) ??
      places.find((p) => p.category === 'residential') ??
      places.find((p) => p.id === 'home');
    const bedroomGroupLabel = homePlace ? `${homePlace.name}的卧室` : '专属卧室';

    for (const pl of places) {
      const nonBedrooms = pl.rooms.filter(
        (r) => !isPrivateBedroomRoom(r, userBedroomRoomId) && !isSecretBasementRoom(r),
      );
      for (const r of pl.rooms) {
        if (isPrivateBedroomRoom(r, userBedroomRoomId)) {
          bedroomOptions.push({ id: r.id, name: r.name, room_role: r.room_role });
          selectableBedroomIds.add(r.id);
        } else if (!isSecretBasementRoom(r)) {
          publicRoomCandidates.push({ id: r.id, name: r.name, placeName: pl.name });
          selectableBedroomIds.add(r.id);
        }
      }
      if (nonBedrooms.length > 0) otherPlaceRoomGroups.push({ placeId: pl.id, placeName: pl.name, rooms: nonBedrooms });
    }
    bedroomOptions.sort(
      (a, b) => bedroomSortRank(a, userBedroomRoomId) - bedroomSortRank(b, userBedroomRoomId),
    );
    return {
      roomMetaById: buildRoomMetaById(places),
      bedroomOptions,
      bedroomGroupLabel,
      otherPlaceRoomGroups,
      selectableBedroomIds,
      publicRoomCandidates,
    };
  }, [places, activeWorld?.home_place_id, userBedroomRoomId]);

  const toggleFavoriteRoom = (roomId: string) =>
    setForm((p) => ({
      ...p,
      routine_favorite_rooms: p.routine_favorite_rooms.includes(roomId)
        ? p.routine_favorite_rooms.filter((id) => id !== roomId) : [...p.routine_favorite_rooms, roomId],
    }));

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (saving) return;
    const name = form.name.trim();
    const fail = (message: string) => {
      setSubmitAttempted(true);
      clearLiveAnnouncement();
      pushToast({ type: 'error', code: 'VALIDATION_ERROR', message });
    };
    if (!name) {
      fail('请填写角色名称');
      nameInputRef.current?.focus();
      return;
    }
    if (!form.persona_text.trim()) {
      fail('请填写完整角色人设文本');
      personaInputRef.current?.focus();
      return;
    }
    if (form.appearance_tags.length > APPEARANCE_TAGS_MAX_CHARS) {
      fail(`永久外貌视觉标签不能超过 ${APPEARANCE_TAGS_MAX_CHARS} 个字符`);
      appearanceTagsInputRef.current?.focus();
      return;
    }
    if (form.routine_default_outfit.trim().length > DEFAULT_OUTFIT_MAX_CHARS) {
      setRoutineOpen(true);
      fail(`默认穿搭风格不能超过 ${DEFAULT_OUTFIT_MAX_CHARS} 字`);
      window.requestAnimationFrame(() => outfitInputRef.current?.focus());
      return;
    }
    setSaving(true);
    setInternalSubmitError(null);
    try {
      // CRITICAL: Submit persona_text and appearance_tags verbatim without .trim(); never send model override fields.
      const payload: CharacterUpsertPayload = {
        name,
        aliases: parseAliasesText(form.aliasesText),
        short_bio: form.short_bio,
        persona_text: form.persona_text,
        appearance_tags: form.appearance_tags,
        default_routine: buildRoutinePayload(form),
        room_id: form.room_id || null,
        activity_text: form.activity_text,
        enabled: form.enabled,
      };
      const saved = mode === 'edit' && form.editingId
        ? await api.updateCharacter(form.editingId, payload)
        : await api.createCharacter(payload);
      applySnapshot(buildFormState(mode, mode === 'edit' ? saved : null, places));
      resetValidationState();
      onDirtyChangeRef.current?.(false);
      await onSaved(saved);
    } catch (err) {
      setInternalSubmitError(formatFormApiError(err, '保存角色失败'));
      pushApiError(err, '保存角色失败');
    } finally {
      setSaving(false);
    }
  };

  const wakeNum = form.routine_wake_hour !== '' ? Number.parseInt(form.routine_wake_hour, 10) : NaN;
  const sleepNum = form.routine_sleep_hour !== '' ? Number.parseInt(form.routine_sleep_hour, 10) : NaN;
  const isNightOwl = !Number.isNaN(wakeNum) && !Number.isNaN(sleepNum) && sleepNum < wakeNum;
  const favRoomPills = [
    ...publicRoomCandidates.map((r) => ({ id: r.id, label: `${r.placeName} · ${r.name}`, testId: `char-routine-fav-room-${r.id}` })),
    ...form.routine_favorite_rooms.filter((id) => !publicRoomCandidates.some((r) => r.id === id))
      .map((id) => ({ id, label: roomMetaById.get(id)?.fullLabel ?? id, testId: undefined })),
  ];

  const titleId = externalTitleId ?? `${formId}-title`;
  const nameId = `${formId}-name`;
  const nameErrorId = `${formId}-name-error`;
  const aliasesId = `${formId}-aliases`;
  const aliasesHintId = `${formId}-aliases-hint`;
  const shortBioId = `${formId}-short-bio`;
  const shortBioHintId = `${formId}-short-bio-hint`;
  const roomId = `${formId}-room`;
  const activityId = `${formId}-activity`;
  const personaId = `${formId}-persona`;
  const personaHintId = `${formId}-persona-hint`;
  const personaErrorId = `${formId}-persona-error`;
  const appearanceTagsId = `${formId}-appearance-tags`;
  const appearanceTagsHintId = `${formId}-appearance-tags-hint`;
  const appearanceTagsErrorId = `${formId}-appearance-tags-error`;
  const routinePanelId = `${formId}-routine-panel`;
  const bedroomId = `${formId}-routine-bedroom`;
  const wakeId = `${formId}-routine-wake`;
  const sleepId = `${formId}-routine-sleep`;
  const favRoomsLabelId = `${formId}-fav-rooms-label`;
  const outfitId = `${formId}-routine-outfit`;
  const outfitErrorId = `${formId}-routine-outfit-error`;
  const enabledId = `${formId}-enabled`;

  const handleReset = () => {
    setForm(baseline);
    resetValidationState();
  };

  const isDialog = variant === 'dialog';
  const resolvedSubmitError = submitError || internalSubmitError;

  return (
    <form
      data-testid="character-form"
      aria-labelledby={titleId}
      noValidate
      onSubmit={(e) => void handleSubmit(e)}
      className={
        isDialog
          ? 'flex flex-col min-h-0 flex-1 max-h-[calc(85dvh-var(--sat)-var(--sab))] overflow-y-auto tide-thin-scrollbar bg-[#FFFDFA]'
          : 'bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl shadow-[0_2px_14px_rgba(44,37,32,0.04)]'
      }
    >
      <div aria-live="polite" className="visually-hidden">
        {liveAnnouncement}
      </div>

      {/* Flat Header Bar */}
      <div
        className={`flex items-center justify-between gap-3 px-4 sm:px-6 py-3.5 sm:py-4 border-b border-[#EFE8DC] ${
          isDialog ? '' : 'rounded-t-3xl'
        }`}
      >
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {isDialog ? (
            <h1 id={titleId} className="text-sm sm:text-base font-bold text-[#2C2520] leading-snug [text-wrap:balance]">
              创建新角色
            </h1>
          ) : (
            <h2 id={titleId} className="text-sm sm:text-base font-bold text-[#2C2520] leading-snug [text-wrap:balance]">
              {mode === 'edit' ? `编辑人设与作息 · ${character?.name ?? ''}` : '创建新角色'}
            </h2>
          )}
          {dirty && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FDF4E2] border border-[#E8C97D] text-[10px] font-semibold text-[#9A6520] shrink-0">
              <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-[#D69B2D]" />
              <span>有未保存修改</span>
            </span>
          )}
        </div>
        {onCancel && (
          <button
            type="button"
            disabled={saving}
            onClick={onCancel}
            aria-label="关闭角色表单"
            className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-xl text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#F5EFE6] disabled:opacity-50 shrink-0 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        )}
      </div>

      {/* Flat 3-Section Storybook Form Body */}
      <div className="px-4 sm:px-6 py-4 sm:py-5 space-y-6">
        {/* Section 1: Basic Info */}
        <fieldset className="border-0 p-0 m-0 min-w-0 space-y-3.5">
          <legend className="w-full p-0 mb-3">
            <span className={SECTION_LEGEND_CLS}>
              <UserRound className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>基础信息</span>
            </span>
          </legend>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            <div className="min-w-0">
              <label htmlFor={nameId} className={LABEL_CLS}>
                角色名称 <span className="text-[#C2413B]" aria-hidden="true">*</span>
              </label>
              <input
                ref={nameInputRef}
                id={nameId}
                name="name"
                type="text"
                data-testid="char-input-name"
                required
                autoFocus={autoFocusName}
                enterKeyHint="next"
                aria-invalid={nameError ? 'true' : 'false'}
                aria-describedby={nameError ? nameErrorId : undefined}
                value={form.name}
                placeholder="例如 穗乃果 / 林雾"
                onChange={(e) => setField('name', e.target.value)}
                onBlur={() => handleFieldBlur('name')}
                className={`${INPUT_CLS} tide-validated-field`}
              />
              {nameError && (
                <p id={nameErrorId} className={ERROR_TEXT_CLS}>
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{nameError}</span>
                </p>
              )}
            </div>

            <div className="min-w-0">
              <label htmlFor={aliasesId} className="block text-xs font-medium text-[#5C5148]">
                昵称 / 别名
              </label>
              <p id={aliasesHintId} className="text-[11px] text-[#8C7F74] mb-1">
                逗号分隔，用于 @ 提及识别
              </p>
              <input
                id={aliasesId}
                name="aliases"
                type="text"
                data-testid="char-input-aliases"
                enterKeyHint="next"
                aria-describedby={aliasesHintId}
                value={form.aliasesText}
                placeholder="例如 小穗, 穗酱"
                onChange={(e) => setField('aliasesText', e.target.value)}
                className={INPUT_CLS}
              />
            </div>

            <div className="sm:col-span-2 min-w-0">
              <label htmlFor={shortBioId} className="block text-xs font-medium text-[#5C5148]">
                简短摘要（short_bio）
              </label>
              <p id={shortBioHintId} className="text-[11px] text-[#8C7F74] mb-1">
                展示在{worldShortName}地图与角色名片中
              </p>
              <input
                id={shortBioId}
                name="short_bio"
                type="text"
                data-testid="char-input-shortbio"
                enterKeyHint="next"
                aria-describedby={shortBioHintId}
                value={form.short_bio}
                placeholder="一句话介绍角色气质或身份"
                onChange={(e) => setField('short_bio', e.target.value)}
                className={INPUT_CLS}
              />
            </div>

            <div className="min-w-0">
              <label htmlFor={roomId} className={LABEL_CLS}>当前所在房间</label>
              <select
                id={roomId}
                name="room_id"
                data-testid="char-input-room"
                value={form.room_id}
                onChange={(e) => setField('room_id', e.target.value)}
                className={INPUT_CLS}
              >
                <option value="">（暂未分配房间）</option>
                {places.map((pl) => (
                  <optgroup key={pl.id} label={pl.name}>
                    {pl.rooms.map((r) => (
                      <option key={r.id} value={r.id}>{pl.name} · {r.name}</option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </div>

            <div className="min-w-0">
              <label htmlFor={activityId} className={LABEL_CLS}>当前活动状态（activity_text）</label>
              <input
                id={activityId}
                name="activity_text"
                type="text"
                data-testid="char-input-activity"
                enterKeyHint="next"
                value={form.activity_text}
                placeholder="例如 正在窗边泡红茶、整理书架…"
                onChange={(e) => setField('activity_text', e.target.value)}
                className={INPUT_CLS}
              />
            </div>

            <div className="sm:col-span-2 flex items-center gap-2.5 pt-0.5">
              <input
                id={enabledId}
                name="enabled"
                type="checkbox"
                data-testid="char-input-enabled"
                checked={form.enabled}
                onChange={(e) => setField('enabled', e.target.checked)}
                className={`w-4 h-4 accent-[#5E836D] cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
              />
              <label htmlFor={enabledId} className="text-xs font-medium text-[#2C2520] cursor-pointer">
                启用该角色
                <span className="ml-1.5 font-normal text-[#8C7F74]">
                  （停用后不参与{worldShortName}日程与自主走动）
                </span>
              </label>
            </div>
          </div>
        </fieldset>

        {/* Section 2: Persona & Appearance */}
        <div className="border-t border-[#EFE8DC] pt-5">
          <fieldset className="border-0 p-0 m-0 min-w-0 space-y-4">
            <legend className="w-full p-0 mb-3">
              <span className={SECTION_LEGEND_CLS}>
                <FileText className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <span>人设与外貌</span>
              </span>
            </legend>

          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <label htmlFor={personaId} className="text-xs font-medium text-[#5C5148]">
                完整纯文本人设（persona_text）<span className="text-[#C2413B]" aria-hidden="true">*</span>
              </label>
              <span className="text-[11px] font-mono text-[#9C8F84] tabular-nums">
                {form.persona_text.length.toLocaleString()} chars
              </span>
            </div>
            <p id={personaHintId} className="text-[11px] text-[#8C7F74] mb-1.5">
              原样保存，绝不裁剪空白与换行
            </p>
            <textarea
              ref={personaInputRef}
              id={personaId}
              name="persona_text"
              rows={isDialog ? 8 : 12}
              data-testid="char-input-persona"
              required
              aria-invalid={personaError ? 'true' : 'false'}
              aria-describedby={personaError ? `${personaHintId} ${personaErrorId}` : personaHintId}
              value={form.persona_text}
              onChange={(e) => setField('persona_text', e.target.value)}
              onBlur={() => handleFieldBlur('persona_text')}
              placeholder="粘贴或书写角色的完整设定、说话习惯、经历与边界。所有空格、缩进、空行都会原字保留…"
              className="w-full px-3.5 py-3 rounded-2xl bg-[#FAF7F2]/80 focus:bg-white border border-[#E5DACB] text-sm font-mono text-[#2C2520] placeholder:text-[#A3968A] leading-relaxed resize-y focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] motion-safe:transition-colors tide-validated-field"
            />
            {form.persona_text.trim().length > 4000 && !/<Role_Profile>/i.test(form.persona_text) && (
              <p role="status" data-testid="char-role-profile-hint" className="mt-2 rounded-xl border border-[#E8D9BD] bg-[#FBF6E9] px-3 py-2 text-xs leading-relaxed text-[#725A32]">
                检测到超长角色卡且未包含 <code className="font-mono">&lt;Role_Profile&gt;</code> 标签：建议填写上方「一句话简介」或角色核心卡，或用 <code className="font-mono">&lt;Role_Profile&gt;...&lt;/Role_Profile&gt;</code> 包裹核心人设，帮助日程规划与主动消息更精准理解角色。
              </p>
            )}
            {personaError && (
              <p id={personaErrorId} className={ERROR_TEXT_CLS}>
                <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{personaError}</span>
              </p>
            )}
          </div>

          <div className="min-w-0">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <label htmlFor={appearanceTagsId} className="text-xs font-medium text-[#5C5148]">
                永久外貌视觉标签（用于生图保持同脸/发色/体态）
              </label>
              <span className="text-[11px] font-mono text-[#9C8F84] tabular-nums">
                {form.appearance_tags.length}/{APPEARANCE_TAGS_MAX_CHARS}
              </span>
            </div>
            <p id={appearanceTagsHintId} className="text-[11px] text-[#8C7F74] mb-1.5">
              英文逗号分隔，仅描述发色/发型/瞳色/物种特征等固定外貌，不含可换衣物；上传角色参考图后也可自动提取
            </p>
            <textarea
              ref={appearanceTagsInputRef}
              id={appearanceTagsId}
              name="appearance_tags"
              rows={2}
              data-testid="char-input-appearance-tags"
              maxLength={APPEARANCE_TAGS_MAX_CHARS}
              autoCapitalize="none"
              autoCorrect="off"
              spellCheck={false}
              aria-invalid={appearanceTagsError ? 'true' : 'false'}
              aria-describedby={
                appearanceTagsError
                  ? `${appearanceTagsHintId} ${appearanceTagsErrorId}`
                  : appearanceTagsHintId
              }
              value={form.appearance_tags}
              onChange={(e) => setField('appearance_tags', e.target.value)}
              onBlur={() => handleFieldBlur('appearance_tags')}
              placeholder="例如：1girl, long silver hair, twin braids, amber eyes, fair skin, gentle smile"
              className="w-full px-3.5 py-2.5 rounded-2xl bg-[#FAF7F2]/80 focus:bg-white border border-[#E5DACB] text-xs sm:text-[13px] font-mono text-[#2C2520] placeholder:text-[#A3968A] leading-relaxed resize-y focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] motion-safe:transition-colors tide-validated-field"
            />
            {appearanceTagsError && (
              <p id={appearanceTagsErrorId} className={ERROR_TEXT_CLS}>
                <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{appearanceTagsError}</span>
              </p>
            )}
          </div>
          </fieldset>
        </div>

        {/* Section 3: Daily Routine & Room Preferences (Flat Collapsible Group) */}
        <div className="border-t border-[#EFE8DC] pt-5">
          <fieldset className="border-0 p-0 m-0 min-w-0 space-y-3.5">
            <legend className="w-full p-0 mb-1">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <span className={SECTION_LEGEND_CLS}>
                  <Clock className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                  <span>日常作息与房间偏好（选填）</span>
                </span>
                <p className="text-[11px] font-normal text-[#8C7F74] mt-0.5 leading-snug">
                  留空将由日程规划师结合人设与天气自动安排，不影响聊天约定动态改写
                </p>
              </div>
              <button
                type="button"
                data-testid="char-routine-toggle"
                aria-expanded={routineOpen}
                aria-controls={routinePanelId}
                onClick={() => setRoutineOpen((v) => !v)}
                className={`inline-flex items-center gap-1 min-h-8 px-2.5 py-1 rounded-xl bg-[#FAF7F2] hover:bg-[#F3ECE1] border border-[#E8E0D5] text-[11px] font-medium text-[#6E6259] shrink-0 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <span>{routineOpen ? '收起' : '展开'}</span>
                {routineOpen ? (
                  <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
                ) : (
                  <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
                )}
              </button>
            </div>
          </legend>

          {routineOpen && (
            <div id={routinePanelId} className="space-y-4 pt-2">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="min-w-0">
                  <label htmlFor={bedroomId} className="flex items-center gap-1 text-xs font-medium text-[#5C5148] mb-1">
                    <BedDouble className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>专属卧室</span>
                  </label>
                  <select
                    id={bedroomId}
                    name="routine_bedroom_room_id"
                    data-testid="char-routine-bedroom"
                    value={form.routine_bedroom_room_id}
                    onChange={(e) => setField('routine_bedroom_room_id', e.target.value)}
                    className={ROUTINE_INPUT_CLS}
                  >
                    <option value="">自动分配（独立卧室）</option>
                    {bedroomOptions.length > 0 && (
                      <optgroup label={bedroomGroupLabel}>
                        {bedroomOptions.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.name}{isUserBedroomRoom(r, userBedroomRoomId) ? '（用户卧室）' : ''}
                          </option>
                        ))}
                      </optgroup>
                    )}
                    {otherPlaceRoomGroups.map((grp) => (
                      <optgroup key={grp.placeId} label={grp.placeName}>
                        {grp.rooms.map((r) => (
                          <option key={r.id} value={r.id}>{grp.placeName} · {r.name}</option>
                        ))}
                      </optgroup>
                    ))}
                    {form.routine_bedroom_room_id && !selectableBedroomIds.has(form.routine_bedroom_room_id) && (
                      <option value={form.routine_bedroom_room_id}>
                        {roomMetaById.get(form.routine_bedroom_room_id)?.fullLabel ?? `已配置房间（${form.routine_bedroom_room_id}）`}
                      </option>
                    )}
                  </select>
                </div>

                {([
                  ['起床时间', wakeId, 'char-routine-wake-hour', 'routine_wake_hour'],
                  ['入睡时间', sleepId, 'char-routine-sleep-hour', 'routine_sleep_hour'],
                ] as const).map(([label, controlId, testId, field]) => (
                  <div key={field} className="min-w-0">
                    <label htmlFor={controlId} className={LABEL_CLS}>{label}</label>
                    <select
                      id={controlId}
                      name={field}
                      data-testid={testId}
                      value={form[field]}
                      onChange={(e) => setField(field, e.target.value)}
                      className={ROUTINE_INPUT_CLS}
                    >
                      <option value="">按人设自动</option>
                      {ROUTINE_HOUR_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>

              {isNightOwl && (
                <p className="text-[11px] text-[#8A5D1F] bg-[#FDF6E4] border border-[#EFE0B8] rounded-xl px-3 py-1.5">
                  已启用跨午夜夜猫子作息：次日 {formatRoutineHour(sleepNum)} 入睡，{formatRoutineHour(wakeNum)} 起床
                </p>
              )}

              <div>
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <span id={favRoomsLabelId} className="text-xs font-medium text-[#5C5148]">
                    常去公共房间偏好
                    {form.routine_favorite_rooms.length > 0 && (
                      <span className="ml-1.5 text-[11px] font-normal text-[#B35B3D] tabular-nums">
                        已选 {form.routine_favorite_rooms.length} 处
                      </span>
                    )}
                  </span>
                  {form.routine_favorite_rooms.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setField('routine_favorite_rooms', [])}
                      className={`px-1.5 py-0.5 rounded-md text-[11px] text-[#8C7F74] hover:text-[#B35B3D] cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
                    >
                      清空已选
                    </button>
                  )}
                </div>
                <div
                  role="group"
                  aria-labelledby={favRoomsLabelId}
                  data-testid="char-routine-favorite-rooms"
                  className="flex flex-wrap gap-1.5"
                >
                  {favRoomPills.length === 0 ? (
                    <span className="text-[11px] text-[#9C8F84]">暂无可选公共房间</span>
                  ) : (
                    favRoomPills.map((pill) => {
                      const selected = form.routine_favorite_rooms.includes(pill.id);
                      return (
                        <button
                          key={pill.id}
                          type="button"
                          data-testid={pill.testId}
                          aria-pressed={selected}
                          onClick={() => toggleFavoriteRoom(pill.id)}
                          className={`inline-flex items-center gap-1 px-2.5 py-1 min-h-8 max-w-full rounded-full border text-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                            selected
                              ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] font-medium'
                              : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B4]'
                          }`}
                        >
                          {selected && <Check className="w-3 h-3 shrink-0" aria-hidden="true" />}
                          <span className="truncate">{pill.label}</span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between gap-2 mb-1">
                  <label htmlFor={outfitId} className="flex items-center gap-1 text-xs font-medium text-[#5C5148]">
                    <Shirt className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>默认穿搭风格</span>
                  </label>
                  <span className="text-[11px] font-mono text-[#9C8F84] tabular-nums">
                    {form.routine_default_outfit.length}/{DEFAULT_OUTFIT_MAX_CHARS}
                  </span>
                </div>
                <input
                  ref={outfitInputRef}
                  id={outfitId}
                  name="routine_default_outfit"
                  type="text"
                  data-testid="char-routine-outfit"
                  maxLength={DEFAULT_OUTFIT_MAX_CHARS}
                  enterKeyHint="done"
                  aria-invalid={outfitError ? 'true' : 'false'}
                  aria-describedby={outfitError ? outfitErrorId : undefined}
                  value={form.routine_default_outfit}
                  onChange={(e) => setField('routine_default_outfit', e.target.value)}
                  onBlur={() => handleFieldBlur('routine_default_outfit')}
                  placeholder="留空则按人设与天气自由发挥，例：哥特黑红长裙"
                  className={`${INPUT_CLS} tide-validated-field`}
                />
                {outfitError && (
                  <p id={outfitErrorId} className={ERROR_TEXT_CLS}>
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>{outfitError}</span>
                  </p>
                )}
              </div>
            </div>
          )}
          </fieldset>
        </div>
      </div>

      {/* Frosted Sticky Bottom Action Bar (with inline submit error alert never hidden behind modal backdrop) */}
      <div
        className={`sticky z-20 bg-[#FFFDFA]/92 backdrop-blur-md border-t border-[#EAE1D3] ${
          isDialog
            ? 'bottom-0'
            : 'bottom-[calc(3.5rem+var(--sab))] [@media(min-width:1024px)_and_(orientation:landscape)]:bottom-0 rounded-b-3xl'
        }`}
      >
        {resolvedSubmitError && (
          <div
            role="alert"
            data-testid="char-form-submit-error"
            className="flex items-start justify-between gap-2 px-4 sm:px-6 py-2.5 bg-[#FDF0EF] border-b border-[#F3C4C1] text-xs text-[#9E2F2A]"
          >
            <div className="flex items-start gap-2 min-w-0">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span className="break-words leading-relaxed">{resolvedSubmitError}</span>
            </div>
            {!submitError && (
              <button
                type="button"
                onClick={() => setInternalSubmitError(null)}
                aria-label="关闭错误提示"
                className={`min-w-6 min-h-6 inline-flex items-center justify-center p-1 rounded-md text-[#9E2F2A]/75 hover:text-[#9E2F2A] hover:bg-[#F9DCDA] shrink-0 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 sm:px-6 py-3">
          <div className="min-w-0 hidden sm:flex items-center gap-1.5 text-[11px] text-[#8C7F74]">
            {dirty ? (
              <>
                <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-[#D69B2D] shrink-0" />
                <span className="text-[#9A6520] font-medium">存在未保存修改</span>
              </>
            ) : (
              <span>{mode === 'edit' ? '所有修改均未保存前可随时还原' : '创建后自动切换到该角色档案'}</span>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2 ml-auto">
            {mode === 'edit' && dirty && (
              <button
                type="button"
                data-testid="char-reset-btn"
                disabled={saving}
                onClick={handleReset}
                className={`inline-flex items-center gap-1 min-h-9 px-3 py-1.5 rounded-xl bg-white border border-[#E5DACB] text-xs font-medium text-[#6E6259] hover:bg-[#F5EFE6] disabled:opacity-50 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <RotateCcw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>还原修改</span>
              </button>
            )}
            {onCancel && (
              <button
                type="button"
                data-testid="char-cancel-btn"
                disabled={saving}
                onClick={onCancel}
                className={`inline-flex items-center justify-center min-h-9 px-3.5 py-1.5 rounded-xl bg-white border border-[#E5DACB] text-xs font-medium text-[#6E6259] hover:bg-[#F5EFE6] disabled:opacity-50 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                取消
              </button>
            )}
            <button
              type="submit"
              data-testid="char-submit-btn"
              disabled={saving || (mode === 'edit' && !character)}
              aria-busy={saving || undefined}
              className={`inline-flex items-center justify-center gap-1.5 min-h-9 px-4 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-semibold shadow-xs cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
            >
              {saving ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
              ) : (
                <Save className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>
                {saving
                  ? mode === 'edit' ? '保存中…' : '创建中…'
                  : mode === 'edit' ? '保存修改' : '创建角色'}
              </span>
            </button>
          </div>
        </div>
      </div>
    </form>
  );
}
