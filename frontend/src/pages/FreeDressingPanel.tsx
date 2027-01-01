import { useEffect, useRef, useState } from 'react';
import {
  BookmarkPlus,
  Check,
  ChevronDown,
  Copy,
  Layers,
  Lock,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Shirt,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { splitLegacyOutfit } from '../lib/splitLegacyOutfit';
import { apiRequest } from '../lib/api';
import { createWardrobeItem, WARDROBE_CATEGORIES, WARDROBE_CATEGORY_META } from '../lib/wardrobeApi';
import { ConfirmDialog } from '../components/ConfirmDialog';

const slots = {
  top: '上衣', bottom: '下装', one_piece: '连体装', outerwear: '外套', footwear: '鞋子',
  socks: '袜子', headwear: '头饰', eyewear: '眼镜', accessory: '配饰',
};
type Slot = keyof typeof slots;
type Piece = { slot: Slot; name: string; description: string; visual_tags: string };
type Collection = { free_dressing: boolean; ai_dressing: boolean; pieces: (Piece & { id: string })[] };
type Draft = { pieces: Piece[]; set_fields: Pick<Piece, 'description' | 'visual_tags'> | null };
type Snapshot = Draft & {
  legacy?: { description: string; visual_tags: string; category: string } | null;
  weather_status?: string;
  version: string; locked: boolean; category: string; removed: Piece[] };
type WearChange = { slot: Slot; worn: boolean } | { pieces: Piece[]; category: string };
type PendingConfirm = {
  action: 'replace-draft' | 'wear-over-removed';
  // Version snapshot taken when the dialog opened: a background refresh while it
  // is open must not silently rebase the wear onto a newer outfit.
  expectedVersion?: string;
};

const empty: Draft = { pieces: [], set_fields: null };

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const draftFieldCls =
  'w-full min-w-0 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] px-2.5 py-2 text-xs text-[#2C2520] placeholder:text-[#8C7F74] outline-none transition-colors focus:border-[#C86D4E] focus:bg-white';
const btnCls =
  'inline-flex items-center justify-center gap-1 rounded-lg border border-[#E8E0D5] bg-white px-2.5 py-1.5 text-xs font-medium text-[#534A43] transition-colors hover:bg-[#FAF7F2] disabled:cursor-not-allowed disabled:opacity-45';
const accentBtnCls =
  'inline-flex items-center justify-center gap-1 rounded-lg border border-[#F3D8CC] bg-[#FCEEE8] px-2.5 py-1.5 text-xs font-medium text-[#B35B3D] transition-colors hover:bg-[#F7DFD3] disabled:cursor-not-allowed disabled:opacity-45';
const primaryBtnCls =
  'inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#C86D4E] px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#B35B3D] disabled:cursor-not-allowed disabled:opacity-45';
const saveBtnCls =
  'inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#F3D8CC] bg-[#FCEEE8] px-3.5 py-2 text-xs font-semibold text-[#B35B3D] transition-colors hover:bg-[#F7DFD3] disabled:cursor-not-allowed disabled:opacity-45';

function Toggle({ checked, disabled, onClick, label }: {
  checked: boolean;
  disabled?: boolean;
  onClick: () => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-label={label}
      aria-checked={checked}
      disabled={disabled}
      onClick={onClick}
      className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
        checked ? 'border-[#C86D4E] bg-[#C86D4E]' : 'border-[#E8E0D5] bg-[#E8E0D5]'
      }`}
    >
      <span
        className={`inline-block h-4.5 w-4.5 rounded-full bg-white shadow-sm transition-transform ${
          checked ? 'translate-x-5.5' : 'translate-x-0.5'
        }`}
      />
    </button>
  );
}

export function FreeDressingPanel({ characterId, outfit, onSaved }: {
  characterId: string; outfit: object | null; onSaved: () => void;
}) {
  const url = `/api/wardrobe/free/${encodeURIComponent(characterId)}`;
  const [data, setData] = useState<Collection>();
  const [draft, setDraft] = useState<Draft>(empty);
  const [slot, setSlot] = useState<Slot>('top');
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [tags, setTags] = useState('');
  const [setNameInput, setSetNameInput] = useState('');
  const [allowWeather, setAllowWeather] = useState(false);
  const [category, setCategory] = useState('outdoor');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [messageTone, setMessageTone] = useState<'ok' | 'err'>('ok');
  const [open, setOpen] = useState(false);
  const [current, setCurrent] = useState<Snapshot>();
  const [readError, setReadError] = useState('');
  const [revision, setRevision] = useState(0);
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirm | null>(null);
  const readId = useRef(0);
  const splitSeqRef = useRef(0);

  // A pending confirmation only ever belongs to the character it was raised for.
  useEffect(() => {
    setPendingConfirm(null);
    setCurrent(undefined);
    ++splitSeqRef.current;
  }, [characterId]);

  // The parent reloads its outfit after manual changes and town events. Never
  // let an older GET replace a successful wear response or edit the draft.
  useEffect(() => {
    const id = ++readId.current;
    setReadError('');
    if (!open || !data?.free_dressing) {
      // Keep the last good snapshot on screen rather than flashing the reading
      // placeholder again; only a character switch clears it.
      return;
    }
    const controller = new AbortController();
    void apiRequest<Snapshot>(`${url}/current`, { signal: controller.signal })
      .then(value => { if (id === readId.current) setCurrent(value); })
      .catch(err => {
        if (id !== readId.current) return;
        // Keep the last good snapshot on screen: only surface the error.
        setReadError(err instanceof Error ? err.message : '读取当前穿戴失败');
      });
    return () => { ++readId.current; controller.abort(); };
  }, [open, data?.free_dressing, data?.ai_dressing, url, outfit, revision]);

  function wear(change: WearChange, expectedVersionOverride?: string) {
    if (!current || current.locked) return;
    void run(async () => {
      try {
        const next = await apiRequest<Snapshot>(`${url}/wear`, {
          method: 'POST',
          body: JSON.stringify({
            version: expectedVersionOverride ?? current.version,
            ...change,
            ...('pieces' in change && allowWeather ? { allow_weather: true } : {}),
          }),
        });
        ++readId.current;
        setCurrent(next);
        setAllowWeather(false);
        setReadError('');
        setMessageTone('ok');
        setMessage('slot' in change ? (change.worn ? '已穿回原单品' : '已脱下，可随时穿回') : '已穿上这套搭配');
      } catch (err) {
        // A stale version or a lost response must not trigger a blind retry.
        ++readId.current;
        setRevision(n => n + 1);
        throw err;
      } finally {
        onSaved();
      }
    });
  }

  // Consent belongs only to this exact draft and character.
  useEffect(() => { setAllowWeather(false); }, [draft, characterId, category]);

  function splitCurrent() {
    const legacy = current?.legacy;
    if (busy || !legacy || draft.pieces.length) return;
    const seq = ++splitSeqRef.current;
    const pieces = splitLegacyOutfit(legacy.description, legacy.visual_tags);
    void run(async () => {
      if (!pieces.length) throw new Error('未识别到明确单品，请按原文手动添加。');
      const result = await apiRequest<Draft>(`${url}/preview`, {
        method: 'POST', body: JSON.stringify({ base: [], equip: pieces, remove: [] }),
      }).catch(err => {
        if (seq === splitSeqRef.current) throw err;
      });
      if (seq !== splitSeqRef.current || !result) return;
      setDraft(result);
      setCategory(legacy.category || 'outdoor');
      setMessageTone('ok');
      setMessage('已拆到草稿，请对照原文检查遗漏和部位，确认后再穿上。');
    });
  }

  function copyCurrent() {
    if (!current?.pieces.length) return;
    if (draft.pieces.length) {
      setPendingConfirm({ action: 'replace-draft', expectedVersion: current.version });
      return;
    }
    applyCurrentDraft();
  }

  function applyCurrentDraft() {
    if (!current?.pieces.length) return;
    setDraft({ pieces: current.pieces, set_fields: current.set_fields });
    setCategory(current.category);
    setMessageTone('ok');
    setMessage('已复制正在穿的单品，修改草稿不会影响当前穿戴');
  }

  function confirmPending() {
    const pending = pendingConfirm;
    setPendingConfirm(null);
    if (!pending) return;
    if (pending.action === 'replace-draft') {
      applyCurrentDraft();
      return;
    }
    wear({ pieces: draft.pieces, category }, pending.expectedVersion);
  }

  async function run(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setMessage('');
    try {
      await action();
    } catch (err) {
      setMessageTone('err');
      setMessage(err instanceof Error ? err.message : '操作失败，请检查连接后重试');
    } finally {
      setBusy(false);
    }
  }

  function load() {
    void run(async () => { setData(await apiRequest<Collection>(url)); });
  }

  function toggle() {
    if (!data) return;
    void run(async () => {
      const pref = await apiRequest<{ free_dressing: boolean }>(url, {
        method: 'PUT', body: JSON.stringify({ free_dressing: !data.free_dressing }),
      });
      setData((prev) => (prev ? { ...prev, free_dressing: pref.free_dressing, ai_dressing: false } : prev));
      setMessageTone('ok');
      setMessage(pref.free_dressing ? '已为此角色开启自由穿搭' : '已关闭，收藏的单品仍会保留');
    });
  }

  function toggleAI() {
    if (!data?.free_dressing) return;
    void run(async () => {
      const pref = await apiRequest<{ ai_dressing: boolean }>(`${url}/ai`, {
        method: 'PUT', body: JSON.stringify({ ai_dressing: !data.ai_dressing }),
      });
      setData((prev) => (prev ? { ...prev, ai_dressing: pref.ai_dressing } : prev));
      setMessageTone('ok');
      setMessage(pref.ai_dressing ? '已允许此角色在聊天中调整单品' : '已关闭 AI 自主穿搭，仍可手动搭配');
    });
  }

  function preview(equip: Piece[], remove: Slot[] = []) {
    void run(async () => {
      const result = await apiRequest<Draft>(`${url}/preview`, {
        method: 'POST', body: JSON.stringify({ base: draft.pieces, equip, remove }),
      });
      setDraft(result);
      if (equip.length) {
        setName(''); setDescription(''); setTags('');
      }
    });
  }

  function collect(piece: Piece) {
    if (!data) return;
    void run(async () => {
      const saved = await apiRequest<Collection['pieces'][number]>(`${url}/pieces`, {
        method: 'POST', body: JSON.stringify(piece),
      });
      setData((prev) =>
        prev ? { ...prev, pieces: [saved, ...prev.pieces.filter(p => p.id !== saved.id)] } : prev,
      );
      setMessageTone('ok');
      setMessage(`已收藏「${saved.name}」`);
    });
  }

  const fields = draft.set_fields;
  const tooLong = fields && (Array.from(fields.description).length > 300 || Array.from(fields.visual_tags).length > 300);

  function save() {
    if (!fields || tooLong || !setNameInput.trim()) return;
    void run(async () => {
      await createWardrobeItem({ character_id: characterId, name: setNameInput.trim(), category, ...fields });
      setMessageTone('ok');
      setMessage(`已保存「${setNameInput.trim()}」，可在套装列表中选择穿戴`);
      setSetNameInput('');
      onSaved();
    });
  }

  const freeOn = !!data?.free_dressing;
  const aiOn = !!(data?.free_dressing && data?.ai_dressing);
  const wornCount = current?.pieces.length ?? 0;
  const removedCount = current?.removed.length ?? 0;

  return (
    <details
      className="group rounded-2xl border border-[#E8E0D5] bg-[#FFFDFA] text-sm text-[#534A43] shadow-[0_2px_12px_rgba(44,37,32,0.03)] transition-colors sm:rounded-3xl"
      onToggle={e => {
        setOpen(e.currentTarget.open);
        if (e.currentTarget.open) load();
      }}
    >
      <summary className={`flex cursor-pointer list-none items-center justify-between gap-3 rounded-2xl px-4 py-3.5 select-none sm:rounded-3xl [&::-webkit-details-marker]:hidden ${FOCUS_RING_CLS}`}>
        <div className="flex min-w-0 items-center gap-2.5">
          <span className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border ${
            freeOn ? 'border-[#F3D8CC] bg-[#FCEEE8] text-[#B35B3D]' : 'border-[#E8E0D5] bg-[#FAF7F2] text-[#8C7F74]'
          }`}>
            <Layers className="h-4 w-4" />
          </span>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-semibold text-[#2C2520]">自由穿搭</span>
              {data && (
                <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                  freeOn ? 'border-[#F3D8CC] bg-[#FCEEE8] text-[#B35B3D]' : 'border-[#E8E0D5] bg-[#FAF7F2] text-[#8C7F74]'
                }`}>
                  {freeOn ? '已开启' : '已关闭'}
                </span>
              )}
              {aiOn && (
                <span className="inline-flex items-center gap-0.5 rounded-full border border-[#F3D8CC] bg-[#FCEEE8] px-2 py-0.5 text-[11px] font-medium text-[#B35B3D]">
                  <Sparkles className="h-2.5 w-2.5" /> AI 自主
                </span>
              )}
            </div>
            <p className="mt-0.5 truncate text-[11px] text-[#8C7F74]">
              {!data
                ? '单品组合、穿脱记录与收藏'
                : freeOn
                  ? current
                    ? `穿戴 ${wornCount} 件${removedCount > 0 ? ` · 已脱 ${removedCount} 件` : ''} · 收藏 ${data.pieces.length} 件`
                    : `收藏 ${data.pieces.length} 件 · 展开调整单品搭配`
                  : '仅对当前角色生效 · 展开可开启自由搭配'}
            </p>
          </div>
        </div>
        <ChevronDown className="h-4 w-4 shrink-0 text-[#8C7F74] transition-transform duration-200 group-open:rotate-180" />
      </summary>

      <fieldset disabled={busy} className="min-w-0 space-y-3 border-t border-[#EFE8DC] px-3.5 pt-3.5 pb-4 sm:px-4">
        {!data ? (
          <div className="flex flex-col items-center gap-2 rounded-2xl border border-[#EFE8DC] bg-[#FAF7F2] px-3 py-4 text-center">
            <span className="text-xs text-[#8C7F74]">{busy ? '正在读取角色设置…' : '尚未读取自由穿搭设置'}</span>
            <button type="button" className={accentBtnCls} onClick={load}>
              <RefreshCw className="h-3 w-3" />
              读取角色设置
            </button>
          </div>
        ) : (
          <>
            {/* Settings Card */}
            <div className="overflow-hidden rounded-2xl border border-[#E8E0D5] bg-[#FAF7F2]">
              <div className="flex items-center justify-between gap-3 px-3.5 py-3">
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#2C2520]">自由穿搭</div>
                  <p className="mt-0.5 text-[11px] leading-relaxed text-[#8C7F74]">
                    仅对当前角色生效，按部位自由搭配与独立穿脱。
                  </p>
                </div>
                <Toggle checked={freeOn} label="自由穿搭" onClick={toggle} />
              </div>

              {freeOn && (
                <div className="flex items-center justify-between gap-3 border-t border-[#EFE8DC] px-3.5 py-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                      <Sparkles className="h-3.5 w-3.5 text-[#B35B3D]" />
                      AI 自主穿搭
                    </div>
                    <p className="mt-0.5 text-[11px] leading-relaxed text-[#8C7F74]">
                      聊天时可调整当前自由搭配中的单品，包括复穿收藏。锁定时暂停，关闭自由穿搭后需重新授权。
                    </p>
                  </div>
                  <Toggle checked={!!data.ai_dressing} label="AI 自主穿搭" onClick={toggleAI} />
                </div>
              )}
            </div>

            {freeOn && (
              <>
                {/* Current Outfit Layers */}
                <section aria-label="当前穿戴" className="rounded-2xl border border-[#E8E0D5] bg-[#FAF7F2] p-3">
                  <div className="mb-2.5 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <Shirt className="h-3.5 w-3.5 text-[#B35B3D]" />
                      <h3 className="text-xs font-semibold text-[#2C2520]">当前穿戴</h3>
                      {current && (wornCount > 0 || removedCount > 0) && (
                        <span className="rounded-full border border-[#E8E0D5] bg-white px-2 py-0.5 text-[10px] text-[#8C7F74]">
                          {wornCount} 穿{removedCount > 0 ? ` · ${removedCount} 脱` : ''}
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      className={btnCls}
                      onClick={() => { load(); setRevision(n => n + 1); }}
                    >
                      <RefreshCw className="h-3 w-3" />
                      刷新
                    </button>
                  </div>

                  {readError ? (
                    <p role="alert" className="rounded-xl border border-[#F3D8CC] bg-[#FCEEE8] px-3 py-2 text-xs text-[#B35B3D]">
                      {readError}
                    </p>
                  ) : !current ? (
                    <p className="rounded-xl border border-dashed border-[#E8E0D5] bg-white px-3 py-4 text-center text-xs text-[#8C7F74]">
                      正在读取当前穿戴…
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {current.weather_status && (
                        <p role="status" className="rounded-lg border border-[#E8E0D5] bg-[#FAF7F2] px-3 py-2 text-xs text-[#534A43]">
                          天气穿搭 · {current.weather_status}
                        </p>
                      )}
                      {current.legacy && (
                        <div className="space-y-2 text-xs leading-relaxed">
                          <p className="break-words">原套装：{current.legacy.description || current.legacy.visual_tags}</p>
                          {current.legacy.description && current.legacy.visual_tags && (
                            <p className="break-words text-[11px] text-[#534A43]">视觉标签：{current.legacy.visual_tags}</p>
                          )}
                          <button type="button" disabled={busy || !!draft.pieces.length} onClick={splitCurrent}
                            className="rounded-lg border border-[#F3D8CC] px-3 py-2 text-[#B35B3D] disabled:opacity-50">
                            {draft.pieces.length ? '请先处理已有草稿' : '拆分到草稿'}
                          </button>
                          <p>按文字识别，可能遗漏。请核对后再穿上，不会修改原衣橱套装。</p>
                        </div>
                      )}
                      {current.locked && (
                        <div className="flex items-center gap-1.5 rounded-xl border border-[#F3D8CC] bg-[#FCEEE8] px-3 py-2 text-xs text-[#B35B3D]">
                          <Lock className="h-3.5 w-3.5 shrink-0" />
                          <span>穿搭已锁定，请先在衣橱解锁。仍可编辑或收藏草稿。</span>
                        </div>
                      )}

                      {!current.pieces.length && !current.removed.length && (
                        <p className="rounded-xl border border-dashed border-[#E8E0D5] bg-white px-3 py-4 text-center text-xs text-[#8C7F74]">
                          暂无可单独调整的衣物。穿上草稿后，可在这里逐件穿脱。
                        </p>
                      )}

                      {[...current.pieces, ...current.removed].map((p, i) => {
                        const off = i >= current.pieces.length;
                        return (
                          <div
                            key={p.slot}
                            className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2 transition-colors ${
                              off
                                ? 'border-dashed border-[#E8E0D5] bg-[#F2ECE3]'
                                : 'border-[#EFE8DC] bg-white'
                            }`}
                          >
                            <div className="min-w-0 flex-1 break-words">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="rounded-md border border-[#E8E0D5] bg-[#FAF7F2] px-1.5 py-0.5 text-[10px] font-medium text-[#8C7F74]">
                                  {slots[p.slot]}
                                </span>
                                <span className={`break-all text-xs font-medium ${off ? 'text-[#8C7F74] line-through' : 'text-[#2C2520]'}`}>
                                  {p.name}
                                </span>
                                <span className={`rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                                  off
                                    ? 'border border-[#E8E0D5] bg-white text-[#8C7F74]'
                                    : 'border border-[#F3D8CC] bg-[#FCEEE8] text-[#B35B3D]'
                                }`}>
                                  {off ? '已脱下' : '穿戴中'}
                                </span>
                              </div>
                            </div>
                            <div className="flex shrink-0 gap-1.5">
                              <button
                                type="button"
                                className={btnCls}
                                aria-label={`收藏${p.name}`}
                                onClick={() => collect(p)}
                              >
                                <BookmarkPlus className="h-3 w-3" />
                                收藏
                              </button>
                              <button
                                type="button"
                                className={off ? accentBtnCls : btnCls}
                                disabled={current.locked}
                                aria-label={`${off ? '穿回' : '脱下'}${p.name}`}
                                onClick={() => wear({ slot: p.slot, worn: off })}
                              >
                                {off && <RotateCcw className="h-3 w-3" />}
                                {off ? '穿回' : '脱下'}
                              </button>
                            </div>
                          </div>
                        );
                      })}

                      {current.pieces.length > 0 && (
                        <button className={`${btnCls} w-full`} type="button" onClick={copyCurrent}>
                          <Copy className="h-3 w-3" />
                          复制正在穿的单品到草稿
                        </button>
                      )}
                    </div>
                  )}
                </section>

                {/* Favorites Quick Pick */}
                {data.pieces.length > 0 && (
                  <div className="rounded-2xl border border-[#E8E0D5] bg-[#FAF7F2] p-3">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#2C2520]">从收藏加入</span>
                      <span className="rounded-full border border-[#E8E0D5] bg-white px-2 py-0.5 text-[10px] text-[#8C7F74]">
                        {data.pieces.length} 件
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {data.pieces.map(({ id, slot: s, name: n, description: d, visual_tags }) => (
                        <button
                          type="button"
                          key={id}
                          className="inline-flex max-w-full items-center gap-1 rounded-full border border-[#E8E0D5] bg-white px-2.5 py-1 text-xs text-[#2C2520] transition-colors hover:border-[#EBC5B3] hover:bg-[#FCEEE8] hover:text-[#B35B3D]"
                          title={d}
                          aria-label={`${slots[s]} · ${n}`}
                          onClick={() => preview([{ slot: s, name: n, description: d, visual_tags }])}
                        >
                          <span className="shrink-0 text-[10px] text-[#8C7F74]">{slots[s]}</span>
                          <span className="truncate">{n}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Draft Composer */}
                <section aria-label="搭配草稿" className="rounded-2xl border border-[#E8E0D5] bg-[#FAF7F2] p-3">
                  <div className="mb-2.5 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <Layers className="h-3.5 w-3.5 text-[#B35B3D]" />
                      <h3 className="text-xs font-semibold text-[#2C2520]">搭配草稿</h3>
                      <span className="rounded-full border border-[#E8E0D5] bg-white px-2 py-0.5 text-[10px] text-[#8C7F74]">
                        {draft.pieces.length} 件
                      </span>
                    </div>
                    {draft.pieces.length > 0 && (
                      <button
                        type="button"
                        className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-[#8C7F74] transition-colors hover:bg-[#F2ECE3] hover:text-[#534A43]"
                        onClick={() => setDraft(empty)}
                      >
                        <Trash2 className="h-3 w-3" />
                        清空
                      </button>
                    )}
                  </div>

                  {/* Draft Pieces & Actions (shown first so changes are visible immediately) */}
                  {draft.pieces.length > 0 && (
                    <div className="mb-3 space-y-2">
                      <div className="overflow-hidden rounded-xl border border-[#E8E0D5] bg-white">
                        {draft.pieces.map((p, idx) => (
                          <div
                            key={p.slot}
                            className={`flex items-center justify-between gap-2 px-3 py-2.5 ${
                              idx > 0 ? 'border-t border-[#EFE8DC]' : ''
                            }`}
                          >
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5">
                                <span className="shrink-0 rounded-md border border-[#E8E0D5] bg-[#FAF7F2] px-1.5 py-0.5 text-[10px] font-medium text-[#8C7F74]">
                                  {slots[p.slot]}
                                </span>
                                <span className="truncate text-xs font-medium text-[#2C2520]">{p.name}</span>
                              </div>
                              {p.description && (
                                <p className="mt-0.5 truncate text-[11px] text-[#8C7F74]">{p.description}</p>
                              )}
                            </div>
                            <div className="flex shrink-0 items-center gap-1">
                              <button
                                type="button"
                                className="inline-flex items-center gap-1 rounded-lg border border-[#E8E0D5] bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#534A43] transition-colors hover:border-[#EBC5B3] hover:bg-[#FCEEE8] hover:text-[#B35B3D]"
                                onClick={() => collect(p)}
                              >
                                <BookmarkPlus className="h-3 w-3" />
                                收藏
                              </button>
                              <button
                                type="button"
                                className="inline-flex items-center gap-1 rounded-lg border border-[#E8E0D5] bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#8C7F74] transition-colors hover:border-[#EBC5B3] hover:bg-[#FCEEE8] hover:text-[#B35B3D]"
                                onClick={() => preview([], [p.slot])}
                              >
                                <Trash2 className="h-3 w-3" />
                                移除
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>

                      <label className="flex items-center gap-2 text-xs leading-relaxed text-[#534A43]">
                        <input type="checkbox" className="accent-[#C86D4E]" checked={allowWeather} disabled={busy}
                          onChange={e => setAllowWeather(e.target.checked)} />
                        穿上本次草稿后允许天气调节外套（需开启自主穿搭和真实天气）
                      </label>
                      {fields && (
                        <div className="space-y-2.5 rounded-xl border border-[#E8E0D5] bg-white p-3">
                          <div>
                            <div className="mb-1 flex items-center justify-between gap-2">
                              <span className="text-[11px] font-medium text-[#8C7F74]">组合预览</span>
                              <span className={`text-[10px] ${tooLong ? 'font-medium text-[#B35B3D]' : 'text-[#8C7F74]'}`}>
                                描述 {Array.from(fields.description).length}/300 · 标签 {Array.from(fields.visual_tags).length}/300
                              </span>
                            </div>
                            <p className="break-all text-xs leading-relaxed text-[#534A43]">{fields.description}</p>
                            {fields.visual_tags && (
                              <p className="mt-1 break-all text-[11px] text-[#8C7F74]">视觉标签：{fields.visual_tags}</p>
                            )}
                          </div>

                          {tooLong && (
                            <p role="alert" className="rounded-lg border border-[#F3D8CC] bg-[#FCEEE8] px-2.5 py-1.5 text-[11px] text-[#B35B3D]">
                              组合后的描述和标签各限 300 字，请先缩短单品信息再穿戴或保存。
                            </p>
                          )}

                          <button
                            type="button"
                            className={`${primaryBtnCls} w-full py-2.5`}
                            disabled={!current || current.locked || !!tooLong}
                            onClick={() => {
                              if (current?.removed.length) {
                                setPendingConfirm({ action: 'wear-over-removed', expectedVersion: current.version });
                                return;
                              }
                              wear({ pieces: draft.pieces, category });
                            }}
                          >
                            <Shirt className="h-3.5 w-3.5" />
                            穿上这套搭配
                          </button>

                          <div className="space-y-2 border-t border-[#EFE8DC] pt-2.5">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[11px] font-medium text-[#534A43]">保存为衣橱套装</span>
                              <span className="text-[10px] text-[#8C7F74]">不修改原套装</span>
                            </div>
                            <div className="grid grid-cols-[5.5rem_minmax(0,1fr)] gap-2">
                              <select
                                className={draftFieldCls}
                                aria-label="套装分类"
                                value={category}
                                onChange={e => setCategory(e.target.value)}
                              >
                                {WARDROBE_CATEGORIES.map(c => (
                                  <option key={c} value={c}>{WARDROBE_CATEGORY_META[c].label}</option>
                                ))}
                              </select>
                              <input
                                className={draftFieldCls}
                                aria-label="新套装名称"
                                placeholder="给这套起个名字"
                                maxLength={64}
                                value={setNameInput}
                                onChange={e => setSetNameInput(e.target.value)}
                              />
                            </div>
                            <button
                              type="button"
                              className={`${saveBtnCls} w-full py-2`}
                              disabled={!setNameInput.trim() || !!tooLong}
                              onClick={save}
                            >
                              <Save className="h-3.5 w-3.5" />
                              保存为新套装
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Add Form */}
                  <div className="rounded-xl border border-[#E8E0D5] bg-white p-3">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-[#534A43]">
                        {draft.pieces.length > 0 ? '继续添加 / 替换单品' : '添加第一件单品'}
                      </span>
                      <span className="text-[10px] text-[#8C7F74]">同部位自动替换</span>
                    </div>

                    <div className="space-y-2">
                      <div className="grid grid-cols-[6rem_minmax(0,1fr)] gap-2">
                        <select
                          aria-label="部位"
                          className={draftFieldCls}
                          value={slot}
                          onChange={e => setSlot(e.target.value as Slot)}
                        >
                          {Object.entries(slots).map(([key, label]) => (
                            <option key={key} value={key}>{label}</option>
                          ))}
                        </select>
                        <input
                          className={draftFieldCls}
                          aria-label="单品名称"
                          placeholder="单品名称（如米白针织衫）"
                          value={name}
                          maxLength={100}
                          onChange={e => setName(e.target.value)}
                        />
                      </div>
                      <input
                        className={draftFieldCls}
                        aria-label="单品描述"
                        placeholder="描述，如浅蓝色棉质长袖"
                        value={description}
                        maxLength={300}
                        onChange={e => setDescription(e.target.value)}
                      />
                      <input
                        className={draftFieldCls}
                        aria-label="视觉标签"
                        placeholder="视觉标签（选填，用于生图）"
                        value={tags}
                        maxLength={300}
                        onChange={e => setTags(e.target.value)}
                      />
                      <button
                        type="button"
                        className={`${accentBtnCls} w-full py-2 font-semibold`}
                        disabled={!name.trim() || !description.trim()}
                        onClick={() => preview([{ slot, name: name.trim(), description: description.trim(), visual_tags: tags.trim() }])}
                      >
                        <Plus className="h-3.5 w-3.5" />
                        加入预览
                      </button>
                    </div>
                  </div>

                  <p className="mt-2 px-0.5 text-[10px] leading-relaxed text-[#8C7F74]">
                    草稿仅在当前页面暂存，不会直接换衣。连体装与上下装会自动互斥。
                  </p>
                </section>
              </>
            )}
          </>
        )}

        {/* Status Message */}
        {(busy || message) && (
          <p
            role="status"
            className={`flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs break-words ${
              busy
                ? 'border-[#E8E0D5] bg-[#FAF7F2] text-[#8C7F74]'
                : messageTone === 'err'
                  ? 'border-[#F3D8CC] bg-[#FCEEE8] text-[#B35B3D]'
                  : 'border-[#E8E0D5] bg-[#FAF7F2] text-[#534A43]'
            }`}
          >
            {!busy && messageTone === 'ok' && <Check className="h-3.5 w-3.5 shrink-0 text-[#B35B3D]" />}
            <span className="min-w-0 break-words">{busy ? '处理中…' : message}</span>
          </p>
        )}
      </fieldset>

      <ConfirmDialog
        open={pendingConfirm !== null}
        title={pendingConfirm?.action === 'wear-over-removed' ? '替换当前穿戴' : '替换现有草稿'}
        description={
          pendingConfirm?.action === 'wear-over-removed'
            ? '穿上草稿后，已脱下的单品将不再能直接穿回。确认替换？'
            : '用正在穿的单品替换现有草稿？'
        }
        confirmLabel="确认替换"
        busy={busy}
        onConfirm={confirmPending}
        onCancel={() => setPendingConfirm(null)}
      />
    </details>
  );
}
