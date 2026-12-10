import type {
  ActiveChatDraft,
  ActiveChatGenerationsResponse,
  AirFollowupMode,
  TimelineMessage,
} from './types.ts';

export const DEFAULT_AIR_MAX_BOT_CHAIN = 2;
export const MIN_AIR_MAX_BOT_CHAIN = 0;
export const MAX_AIR_MAX_BOT_CHAIN = 4;

const MAX_CLOSED_DRAFT_IDS = 256;

export interface NormalizedAirRelayConfig {
  air_max_bot_chain: number;
  air_allow_banter: boolean;
  air_followup_mode: AirFollowupMode;
}

/**
 * Normalize multi-character relay settings with strict bounds and safe defaults
 * so legacy DB rows (missing keys) and extended backend values (e.g. 4) degrade cleanly.
 */
export function normalizeAirRelayConfig(
  raw: Record<string, unknown> | null | undefined,
): NormalizedAirRelayConfig {
  const src = raw ?? {};

  const rawChain = src.air_max_bot_chain;
  let airMaxBotChain = DEFAULT_AIR_MAX_BOT_CHAIN;
  if (typeof rawChain === 'number' && Number.isInteger(rawChain)) {
    airMaxBotChain = Math.max(MIN_AIR_MAX_BOT_CHAIN, Math.min(MAX_AIR_MAX_BOT_CHAIN, rawChain));
  } else if (typeof rawChain === 'string' && /^\s*-?\d+\s*$/.test(rawChain)) {
    const parsed = Number.parseInt(rawChain.trim(), 10);
    if (Number.isInteger(parsed)) {
      airMaxBotChain = Math.max(MIN_AIR_MAX_BOT_CHAIN, Math.min(MAX_AIR_MAX_BOT_CHAIN, parsed));
    }
  }

  const rawBanter = src.air_allow_banter;
  let airAllowBanter = true;
  if (typeof rawBanter === 'boolean') {
    airAllowBanter = rawBanter;
  } else if (rawBanter === 0 || rawBanter === 'false') {
    airAllowBanter = false;
  } else if (rawBanter === 1 || rawBanter === 'true') {
    airAllowBanter = true;
  }

  const airFollowupMode: AirFollowupMode =
    src.air_followup_mode === 'rule' ? 'rule' : 'judge';

  return {
    air_max_bot_chain: airMaxBotChain,
    air_allow_banter: airAllowBanter,
    air_followup_mode: airFollowupMode,
  };
}

export interface StreamFallbackMeta {
  replacedDraftId: string | null;
  fallbackUsed: boolean;
  fallbackFromModel: string | null;
  fallbackToModel: string | null;
}

export function extractStreamFallbackMeta(
  raw: Record<string, unknown> | null | undefined,
  inner?: Record<string, unknown> | null,
): StreamFallbackMeta {
  const src = raw ?? {};
  const nested =
    inner !== undefined
      ? inner
      : src.payload && typeof src.payload === 'object' && !Array.isArray(src.payload)
        ? (src.payload as Record<string, unknown>)
        : null;
  const pick = (key: string): unknown =>
    src[key] !== undefined ? src[key] : nested ? nested[key] : undefined;

  return {
    replacedDraftId: normalizeDraftId(pick('replaced_draft_id')),
    fallbackUsed: pick('fallback_used') === true,
    fallbackFromModel: readTrimmedField(pick('fallback_from_model')) ?? null,
    fallbackToModel: readTrimmedField(pick('fallback_to_model')) ?? null,
  };
}

export function formatModelFallbackToast(fallbackToModel?: string | null): string {
  const targetModel = fallbackToModel?.trim();
  return targetModel
    ? `主模型异常，已自动切换回退模型（${targetModel}）重新生成`
    : '主模型异常，已自动切换回退模型重新生成';
}

export function normalizeDraftId(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  return trimmed ? trimmed : null;
}

export function parseStreamTimestampMs(iso?: string | null): number | null {
  if (!iso || typeof iso !== 'string') return null;
  const raw = iso.trim();
  if (!raw) return null;
  // Normalize SQLite "YYYY-MM-DD HH:MM:SS" to UTC ISO string before Date.parse
  const normalized =
    /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}/.test(raw) && !/[zZ]|[+-]\d{2}:?\d{2}$/.test(raw)
      ? `${raw.replace(' ', 'T')}Z`
      : raw;
  const ms = Date.parse(normalized);
  return Number.isFinite(ms) ? ms : null;
}

export interface StreamDraftRecord {
  /** Stable map key: `draft:<draft_id>` when draftId is present, else `char:<characterId>`. */
  key: string;
  draftId: string | null;
  characterId: string;
  tempId: number;
  deltaSeq: number;
}

export type StartDraftResult =
  | { status: 'ignored_stale'; evictedTempIds: number[] }
  | { status: 'existing'; draft: StreamDraftRecord; evictedTempIds: number[] }
  | { status: 'created'; draft: StreamDraftRecord; evictedTempIds: number[] };

export type ApplyDeltaResult =
  | { status: 'ignored_stale' }
  | { status: 'deduped'; draft: StreamDraftRecord }
  | { status: 'applied'; draft: StreamDraftRecord; created: boolean };

export interface ConsumeDraftResult {
  matched: StreamDraftRecord | null;
  replaceTempId: number | null | undefined;
}

export interface ActiveSnapshotReconcileResult {
  active: boolean;
  runId: string | null;
  removedTempIds: Set<number>;
  updatedByTempId: Map<number, { content: string; thought_content: string }>;
  addedDrafts: Array<{ draft: ActiveChatDraft; record: StreamDraftRecord }>;
  pruneOrphanStreaming: boolean;
  survivingTempIds: Set<number>;
  shouldKeepSending: boolean;
}

function makeDraftKey(cid: string, draftId: string | null): string {
  return draftId ? `draft:${draftId}` : `char:${cid}`;
}

function readTrimmedField(val: unknown): string | undefined {
  if (typeof val !== 'string') return undefined;
  const trimmed = val.trim();
  return trimmed ? trimmed : undefined;
}

function parsePositiveMsgId(val: unknown): number {
  if (typeof val === 'number' && Number.isInteger(val) && val > 0) return val;
  if (typeof val === 'string' && /^\d+$/.test(val.trim())) {
    const parsed = Number.parseInt(val.trim(), 10);
    return parsed > 0 ? parsed : 0;
  }
  return 0;
}

/**
 * Per-room streaming draft registry keyed primarily by backend `draft_id`,
 * falling back to `character_id` only for legacy events without `draft_id`.
 *
 * Prevents same-character multi-bubble (`A -> B -> A`) cross-talk across:
 * - late/replayed WS events for a completed `draft_1` arriving while `draft_3` streams;
 * - WS reconnect / foreground catch-up where `draft_3` replaces an expired `draft_1`
 *   placeholder and must reset `delta_seq` to `draft_3`'s sequence space.
 */
export class StreamDraftRegistry {
  private byKey = new Map<string, StreamDraftRecord>();
  private byDraftId = new Map<string, StreamDraftRecord>();
  private activeKeyByChar = new Map<string, string>();
  private pendingDeltas = new Map<string, { thought: string; content: string }>();
  private closedDraftIds = new Set<string>();

  get size(): number {
    return this.byKey.size;
  }

  hasActiveDrafts(): boolean {
    return this.byKey.size > 0;
  }

  hasPendingDeltas(): boolean {
    return this.pendingDeltas.size > 0;
  }

  isClosed(rawDraftId: unknown): boolean {
    const did = normalizeDraftId(rawDraftId);
    return did !== null && this.closedDraftIds.has(did);
  }

  markClosed(rawDraftId: unknown): void {
    const did = normalizeDraftId(rawDraftId);
    if (!did) return;
    if (this.closedDraftIds.has(did)) return;
    this.closedDraftIds.add(did);
    while (this.closedDraftIds.size > MAX_CLOSED_DRAFT_IDS) {
      const oldest = this.closedDraftIds.values().next().value;
      if (oldest === undefined) break;
      this.closedDraftIds.delete(oldest);
    }
  }

  getByDraftId(rawDraftId: unknown): StreamDraftRecord | undefined {
    const did = normalizeDraftId(rawDraftId);
    return did ? this.byDraftId.get(did) : undefined;
  }

  getActiveByChar(cid: string): StreamDraftRecord | undefined {
    const key = this.activeKeyByChar.get(cid);
    return key ? this.byKey.get(key) : undefined;
  }

  getTempIdForChar(cid: string): number | undefined {
    return this.getActiveByChar(cid)?.tempId;
  }

  getSingleActiveCharacterId(): string | undefined {
    if (this.byKey.size !== 1) return undefined;
    return this.byKey.values().next().value?.characterId;
  }

  getActiveCharacterIds(): string[] {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const rec of this.byKey.values()) {
      if (!seen.has(rec.characterId)) {
        seen.add(rec.characterId);
        out.push(rec.characterId);
      }
    }
    return out;
  }

  clearPendingDeltas(): void {
    this.pendingDeltas.clear();
  }

  drainPendingDeltasByTempId(): Map<number, { thought: string; content: string }> {
    const updatesByTempId = new Map<number, { thought: string; content: string }>();
    if (this.pendingDeltas.size === 0) return updatesByTempId;
    const batch = new Map(this.pendingDeltas);
    this.pendingDeltas.clear();

    for (const [key, chunk] of batch.entries()) {
      const rec = this.byKey.get(key);
      if (!rec || (!chunk.thought && !chunk.content)) continue;
      const existing = updatesByTempId.get(rec.tempId);
      if (existing) {
        existing.thought += chunk.thought;
        existing.content += chunk.content;
      } else {
        updatesByTempId.set(rec.tempId, { thought: chunk.thought, content: chunk.content });
      }
    }
    return updatesByTempId;
  }

  private removeRecord(rec: StreamDraftRecord, markDraftClosed: boolean): void {
    this.byKey.delete(rec.key);
    this.pendingDeltas.delete(rec.key);
    if (rec.draftId && this.byDraftId.get(rec.draftId) === rec) {
      this.byDraftId.delete(rec.draftId);
    }
    if (this.activeKeyByChar.get(rec.characterId) === rec.key) {
      this.activeKeyByChar.delete(rec.characterId);
    }
    if (markDraftClosed && rec.draftId) {
      this.markClosed(rec.draftId);
    }
  }

  private upgradeLegacyRecordDraftId(rec: StreamDraftRecord, draftId: string): StreamDraftRecord {
    const oldKey = rec.key;
    const newKey = makeDraftKey(rec.characterId, draftId);
    const pending = this.pendingDeltas.get(oldKey);
    this.byKey.delete(oldKey);
    this.pendingDeltas.delete(oldKey);

    rec.key = newKey;
    rec.draftId = draftId;
    this.byKey.set(newKey, rec);
    this.byDraftId.set(draftId, rec);
    this.activeKeyByChar.set(rec.characterId, newKey);
    if (pending) {
      this.pendingDeltas.set(newKey, pending);
    }
    return rec;
  }

  startDraft(
    rawCid: string,
    rawDraftId: unknown,
    allocateTempId: () => number,
    initialDeltaSeq = 0,
    rawReplacedDraftId?: unknown,
  ): StartDraftResult {
    const cid = rawCid.trim();
    if (!cid) return { status: 'ignored_stale', evictedTempIds: [] };

    const did = normalizeDraftId(rawDraftId);
    const replacedDid = normalizeDraftId(rawReplacedDraftId);
    if (did && this.closedDraftIds.has(did)) {
      return { status: 'ignored_stale', evictedTempIds: [] };
    }

    const evictedTempIds: number[] = [];
    const evictedSet = new Set<number>();
    const evictRecord = (rec: StreamDraftRecord) => {
      if (!evictedSet.has(rec.tempId)) {
        evictedSet.add(rec.tempId);
        evictedTempIds.push(rec.tempId);
      }
      this.removeRecord(rec, true);
    };

    if (replacedDid && replacedDid !== did) {
      this.markClosed(replacedDid);
      const replacedRec = this.byDraftId.get(replacedDid);
      if (replacedRec) {
        evictRecord(replacedRec);
      }
    }

    if (did) {
      const existingById = this.byDraftId.get(did);
      if (existingById) {
        return { status: 'existing', draft: existingById, evictedTempIds };
      }
    }

    const prevForChar = this.getActiveByChar(cid);
    if (prevForChar) {
      if (!did) {
        if (replacedDid) {
          evictRecord(prevForChar);
        } else {
          return { status: 'existing', draft: prevForChar, evictedTempIds };
        }
      } else if (prevForChar.draftId === null) {
        if (replacedDid) {
          // Explicit 1B replacement must drop any half-streamed legacy bubble instead of upgrading it in-place.
          evictRecord(prevForChar);
        } else {
          this.upgradeLegacyRecordDraftId(prevForChar, did);
          return { status: 'existing', draft: prevForChar, evictedTempIds };
        }
      } else if (prevForChar.draftId !== did) {
        evictRecord(prevForChar);
      }
    }

    const record: StreamDraftRecord = {
      key: makeDraftKey(cid, did),
      draftId: did,
      characterId: cid,
      tempId: allocateTempId(),
      deltaSeq: Number.isFinite(initialDeltaSeq) ? initialDeltaSeq : 0,
    };
    this.byKey.set(record.key, record);
    if (did) {
      this.byDraftId.set(did, record);
    }
    this.activeKeyByChar.set(cid, record.key);
    return { status: 'created', draft: record, evictedTempIds };
  }

  applyDelta(params: {
    rawCid?: string;
    rawDraftId?: unknown;
    kind: 'thought' | 'content';
    delta: string;
    deltaSeq?: number | null;
    fallbackCharId?: string | null;
    allocateTempId: () => number;
  }): ApplyDeltaResult {
    if (!params.delta) return { status: 'ignored_stale' };

    const did = normalizeDraftId(params.rawDraftId);
    if (did && this.closedDraftIds.has(did)) {
      return { status: 'ignored_stale' };
    }

    let draft: StreamDraftRecord | undefined;
    let created = false;

    if (did) {
      draft = this.byDraftId.get(did);
      if (!draft) {
        const cid =
          params.rawCid?.trim() ||
          this.getSingleActiveCharacterId() ||
          params.fallbackCharId?.trim() ||
          '';
        if (!cid) return { status: 'ignored_stale' };

        const activeForChar = this.getActiveByChar(cid);
        if (activeForChar && activeForChar.draftId !== null && activeForChar.draftId !== did) {
          // Strict draft_id isolation: an unannounced delta carrying a mismatched draft_id
          // must NEVER overwrite or spawn alongside the character's active newer draft.
          return { status: 'ignored_stale' };
        }
        if (activeForChar && activeForChar.draftId === null) {
          draft = this.upgradeLegacyRecordDraftId(activeForChar, did);
        } else {
          const started = this.startDraft(cid, did, params.allocateTempId, 0);
          if (started.status === 'ignored_stale') {
            return { status: 'ignored_stale' };
          }
          draft = started.draft;
          created = started.status === 'created';
        }
      }
    } else {
      const cid =
        params.rawCid?.trim() ||
        this.getSingleActiveCharacterId() ||
        params.fallbackCharId?.trim() ||
        '';
      if (!cid) return { status: 'ignored_stale' };

      draft = this.getActiveByChar(cid);
      if (!draft) {
        const started = this.startDraft(cid, null, params.allocateTempId, 0);
        if (started.status === 'ignored_stale') {
          return { status: 'ignored_stale' };
        }
        draft = started.draft;
        created = started.status === 'created';
      }
    }

    if (params.deltaSeq !== undefined && params.deltaSeq !== null) {
      if (params.deltaSeq <= draft.deltaSeq) {
        return { status: 'deduped', draft };
      }
      draft.deltaSeq = params.deltaSeq;
    }

    const entry = this.pendingDeltas.get(draft.key) ?? { thought: '', content: '' };
    if (params.kind === 'thought') {
      entry.thought += params.delta;
    } else {
      entry.content += params.delta;
    }
    this.pendingDeltas.set(draft.key, entry);

    return { status: 'applied', draft, created };
  }

  consumeForCompletion(params: {
    cid?: string;
    rawDraftId?: unknown;
    alreadyPersisted?: boolean;
    skipStreamCleanup?: boolean;
    allowLegacyCharFallback?: boolean;
  }): ConsumeDraftResult {
    const did = normalizeDraftId(params.rawDraftId);
    if (did) {
      this.markClosed(did);
    }
    if (params.skipStreamCleanup) {
      return { matched: null, replaceTempId: null };
    }

    const cid = params.cid?.trim();
    if (did) {
      const exact = this.byDraftId.get(did);
      if (exact) {
        this.removeRecord(exact, true);
        return { matched: exact, replaceTempId: exact.tempId };
      }
      if (!params.alreadyPersisted && cid) {
        const active = this.getActiveByChar(cid);
        if (active && active.draftId === null) {
          this.removeRecord(active, true);
          return { matched: active, replaceTempId: active.tempId };
        }
      }
      // Explicit `null` forbids heuristic `sender_id` matching in `upsertPersistedMessage`
      // so a late event for `draft_1` can never delete an in-flight `draft_3` bubble.
      return { matched: null, replaceTempId: null };
    }

    if (params.alreadyPersisted || params.allowLegacyCharFallback === false) {
      return { matched: null, replaceTempId: null };
    }

    const targetCid = cid || this.getSingleActiveCharacterId();
    const active = targetCid ? this.getActiveByChar(targetCid) : undefined;
    if (active) {
      this.removeRecord(active, true);
      return { matched: active, replaceTempId: active.tempId };
    }

    return { matched: null, replaceTempId: undefined };
  }

  clearActiveAndMarkClosed(): Set<number> {
    const removedTempIds = new Set<number>();
    for (const rec of this.byKey.values()) {
      if (rec.tempId < 0) {
        removedTempIds.add(rec.tempId);
      }
      if (rec.draftId) {
        this.markClosed(rec.draftId);
      }
    }
    this.byKey.clear();
    this.byDraftId.clear();
    this.activeKeyByChar.clear();
    this.pendingDeltas.clear();
    return removedTempIds;
  }

  reset(): void {
    this.byKey.clear();
    this.byDraftId.clear();
    this.activeKeyByChar.clear();
    this.pendingDeltas.clear();
    this.closedDraftIds.clear();
  }

  reconcileActiveSnapshot(
    activeRes: ActiveChatGenerationsResponse,
    persistedMessages: ReadonlyArray<TimelineMessage>,
    opts: {
      prevRunId: string | null;
      allocateTempId: () => number;
    },
  ): ActiveSnapshotReconcileResult {
    if (!activeRes.active) {
      const removedTempIds = this.clearActiveAndMarkClosed();
      return {
        active: false,
        runId: null,
        removedTempIds,
        updatedByTempId: new Map(),
        addedDrafts: [],
        pruneOrphanStreaming: true,
        survivingTempIds: new Set(),
        shouldKeepSending: false,
      };
    }

    const isDifferentRun = Boolean(
      activeRes.run_id && opts.prevRunId && activeRes.run_id !== opts.prevRunId,
    );

    const liveServerDrafts: ActiveChatDraft[] = [];
    for (const draft of activeRes.drafts) {
      const cid = draft.character_id.trim();
      if (!cid) continue;
      // Guard against 1ms race where getActive saw a draft right before getTimeline saw its persisted row
      const draftStartedMs = parseStreamTimestampMs(draft.started_at);
      if (
        draftStartedMs !== null &&
        persistedMessages.some((m) => {
          if (m.id <= 0 || m.recalled_at || m.sender_type !== 'character' || m.sender_id !== cid) {
            return false;
          }
          const msgMs = parseStreamTimestampMs(m.created_at);
          return msgMs !== null && msgMs >= draftStartedMs;
        })
      ) {
        if (draft.draft_id) {
          this.markClosed(draft.draft_id);
        }
        continue;
      }
      liveServerDrafts.push(draft);
    }

    const serverDraftIds = new Set<string>();
    const serverLegacyCharIds = new Set<string>();
    for (const draft of liveServerDrafts) {
      const did = normalizeDraftId(draft.draft_id);
      if (did) {
        serverDraftIds.add(did);
      } else {
        serverLegacyCharIds.add(draft.character_id.trim());
      }
    }

    const removedTempIds = new Set<number>();
    if (isDifferentRun) {
      for (const tempId of this.clearActiveAndMarkClosed()) {
        removedTempIds.add(tempId);
      }
    } else {
      for (const local of Array.from(this.byKey.values())) {
        const stillLive =
          (local.draftId !== null && serverDraftIds.has(local.draftId)) ||
          (local.draftId === null && serverLegacyCharIds.has(local.characterId));
        if (!stillLive) {
          if (local.tempId < 0) {
            removedTempIds.add(local.tempId);
          }
          this.removeRecord(local, true);
        }
      }
    }

    const updatedByTempId = new Map<number, { content: string; thought_content: string }>();
    const addedDrafts: Array<{ draft: ActiveChatDraft; record: StreamDraftRecord }> = [];

    for (const draft of liveServerDrafts) {
      const cid = draft.character_id.trim();
      const did = normalizeDraftId(draft.draft_id);
      const serverSeq =
        typeof draft.delta_seq === 'number' && Number.isFinite(draft.delta_seq)
          ? draft.delta_seq
          : 0;
      const existing = did ? this.byDraftId.get(did) : this.getActiveByChar(cid);
      if (existing) {
        if (serverSeq > existing.deltaSeq) {
          existing.deltaSeq = serverSeq;
          this.pendingDeltas.delete(existing.key);
          updatedByTempId.set(existing.tempId, {
            content: draft.content ?? '',
            thought_content: draft.thought_content ?? '',
          });
        }
        continue;
      }

      const record: StreamDraftRecord = {
        key: makeDraftKey(cid, did),
        draftId: did,
        characterId: cid,
        tempId: opts.allocateTempId(),
        deltaSeq: serverSeq,
      };
      this.byKey.set(record.key, record);
      if (did) {
        this.byDraftId.set(did, record);
      }
      this.activeKeyByChar.set(cid, record.key);
      addedDrafts.push({ draft, record });
    }

    const survivingTempIds = new Set<number>();
    for (const rec of this.byKey.values()) {
      survivingTempIds.add(rec.tempId);
    }

    const shouldKeepSending = activeRes.drafts.length === 0 || survivingTempIds.size > 0;
    return {
      active: true,
      runId: shouldKeepSending ? (activeRes.run_id ?? opts.prevRunId) : null,
      removedTempIds,
      updatedByTempId,
      addedDrafts,
      pruneOrphanStreaming: true,
      survivingTempIds,
      shouldKeepSending,
    };
  }
}

/**
 * Pre-scan buffered WS events captured during room hydration so any `draft_id`
 * that already finished before the REST snapshot (`getTimeline` + `getActive`)
 * is marked closed before synchronous replay begins.
 */
export function markPreSnapshotClosedDrafts(
  registry: StreamDraftRegistry,
  bufferedEvents: ReadonlyArray<Record<string, unknown>>,
  persistedIds: ReadonlySet<number>,
  activeRes: ActiveChatGenerationsResponse | null,
): void {
  if (bufferedEvents.length === 0) return;

  const activeDraftIds = new Set<string>();
  const liveActiveByChar = new Map<string, string>();
  const activeRunId = activeRes?.active ? (activeRes.run_id ?? null) : null;

  if (activeRes?.active) {
    for (const draft of activeRes.drafts) {
      const did = normalizeDraftId(draft.draft_id);
      const cid = draft.character_id.trim();
      if (did) {
        activeDraftIds.add(did);
        if (cid) {
          liveActiveByChar.set(cid, did);
        }
      }
    }
  }

  for (const evt of bufferedEvents) {
    const inner =
      evt.payload && typeof evt.payload === 'object' && !Array.isArray(evt.payload)
        ? (evt.payload as Record<string, unknown>)
        : evt;
    const evtType = typeof evt.type === 'string' ? evt.type : '';
    const did = normalizeDraftId(evt.draft_id ?? inner.draft_id);
    const replacedDid = normalizeDraftId(evt.replaced_draft_id ?? inner.replaced_draft_id);
    const cid = readTrimmedField(evt.character_id ?? inner.character_id);
    const evtRunId = readTrimmedField(evt.run_id ?? inner.run_id);

    if (replacedDid && !activeDraftIds.has(replacedDid)) {
      registry.markClosed(replacedDid);
    }

    const rawNestedMsg = evt.message ?? inner.message;
    const msgObj =
      rawNestedMsg && typeof rawNestedMsg === 'object' && !Array.isArray(rawNestedMsg)
        ? (rawNestedMsg as Record<string, unknown>)
        : null;
    const msgId = parsePositiveMsgId(
      msgObj?.id ?? evt.message_id ?? inner.message_id ?? evt.id ?? inner.id,
    );

    if (
      (evtType === 'chat.character_done' || evtType === 'message.new') &&
      did &&
      msgId > 0 &&
      persistedIds.has(msgId) &&
      !activeDraftIds.has(did)
    ) {
      registry.markClosed(did);
    }

    if (!activeRunId || !evtRunId || evtRunId === activeRunId) {
      if (evtType === 'chat.character_done' || evtType === 'chat.error') {
        if (cid && did && liveActiveByChar.get(cid) === did) {
          liveActiveByChar.delete(cid);
        } else if (cid && did && liveActiveByChar.has(cid) && liveActiveByChar.get(cid) !== did) {
          registry.markClosed(did);
        }
      } else if (evtType === 'chat.done') {
        liveActiveByChar.clear();
      }
    }
  }
}

export function applyActiveSnapshotToTimeline(
  prev: TimelineMessage[],
  reconciled: ActiveSnapshotReconcileResult,
  makeDraftMessage: (draft: ActiveChatDraft, record: StreamDraftRecord) => TimelineMessage,
): TimelineMessage[] {
  const filtered: TimelineMessage[] = [];
  const existingIds = new Set<number>();

  for (const m of prev) {
    if (
      m.id < 0 &&
      (reconciled.removedTempIds.has(m.id) ||
        (reconciled.pruneOrphanStreaming && m._streaming && !reconciled.survivingTempIds.has(m.id)))
    ) {
      continue;
    }
    const patch = reconciled.updatedByTempId.get(m.id);
    const nextMsg = patch
      ? {
          ...m,
          content: patch.content,
          thought_content: patch.thought_content,
          _streaming: true,
        }
      : m;
    filtered.push(nextMsg);
    existingIds.add(nextMsg.id);
  }

  for (const item of reconciled.addedDrafts) {
    if (!existingIds.has(item.record.tempId)) {
      filtered.push(makeDraftMessage(item.draft, item.record));
      existingIds.add(item.record.tempId);
    }
  }

  return filtered;
}

export interface ParsedPersistedMessage {
  message: TimelineMessage;
  hasExplicitContent: boolean;
  hasExplicitThought: boolean;
}

export function mergePersistedFields(
  base: TimelineMessage,
  parsed: ParsedPersistedMessage,
): TimelineMessage {
  const inc = parsed.message;
  const resolvedAudioAssetId = inc.audio_asset_id ?? base.audio_asset_id ?? null;
  const hasExistingAudioError = Boolean(!resolvedAudioAssetId && base.audio_error && !inc.audio_error);
  return {
    ...base,
    ...inc,
    id: inc.id > 0 ? inc.id : base.id,
    seq: inc.seq || base.seq,
    content: parsed.hasExplicitContent ? inc.content : base.content,
    thought_content: parsed.hasExplicitThought
      ? inc.thought_content
      : (base.thought_content ?? null),
    attachments: inc.attachments.length > 0 ? inc.attachments : base.attachments,
    audio_asset_id: resolvedAudioAssetId,
    audio_duration_ms: inc.audio_duration_ms ?? base.audio_duration_ms ?? null,
    audio_used_default_voice:
      inc.audio_used_default_voice ?? base.audio_used_default_voice,
    audio_generating:
      resolvedAudioAssetId || hasExistingAudioError
        ? false
        : (inc.audio_generating ?? base.audio_generating),
    audio_target_sec: inc.audio_target_sec ?? base.audio_target_sec ?? null,
    audio_error: resolvedAudioAssetId ? null : (inc.audio_error ?? base.audio_error ?? null),
    metadata: inc.metadata ?? base.metadata ?? null,
    trace_id: inc.trace_id ?? base.trace_id ?? null,
    reply_to_message_id: inc.reply_to_message_id ?? base.reply_to_message_id ?? null,
    reply_to: inc.reply_to ?? base.reply_to ?? null,
    is_proactive: inc.is_proactive || base.is_proactive,
    created_at: inc.created_at || base.created_at,
    _streaming: false,
    _pending: false,
    _draft_id: undefined,
  };
}

/**
 * Promote a streaming/pending placeholder or update an existing persisted message by real ID.
 *
 * Same-character multi-bubble safety (`A -> B -> A` in one turn):
 * - When `inc.id` is already persisted (`existingRealIdx >= 0`), NEVER heuristically claim or remove
 *   another in-flight `_streaming` bubble for the same `sender_id` unless `replaceTempId` was
 *   explicitly provided — otherwise a delayed duplicate event for bubble A#1 would delete bubble A#2!
 * - Passing `replaceTempId = null` explicitly skips heuristic temp-bubble lookup (used for
 *   out-of-run, mismatched `draft_id`, or duplicate persisted events).
 */
export function upsertPersistedMessage(
  prev: TimelineMessage[],
  parsed: ParsedPersistedMessage,
  replaceTempId?: number | null,
): TimelineMessage[] {
  const inc = parsed.message;
  if (inc.recalled_at) return prev;

  const existingRealIdx = inc.id > 0 ? prev.findIndex((m) => m.id === inc.id) : -1;

  let tempIdx =
    replaceTempId !== undefined && replaceTempId !== null && replaceTempId < 0
      ? prev.findIndex((m) => m.id === replaceTempId)
      : -1;

  const allowHeuristicTempMatch = existingRealIdx < 0 && replaceTempId === undefined;
  if (tempIdx < 0 && allowHeuristicTempMatch) {
    if (inc.sender_type === 'character' && inc.sender_id) {
      tempIdx = prev.findIndex(
        (m) =>
          m.id < 0 &&
          m._streaming &&
          m.sender_type === 'character' &&
          m.sender_id === inc.sender_id,
      );
    } else if (inc.sender_type === 'user') {
      tempIdx = prev.findIndex(
        (m) =>
          m.id < 0 &&
          m._pending &&
          m.sender_type === 'user' &&
          m.content === inc.content,
      );
    }
  }

  if (existingRealIdx >= 0 && tempIdx >= 0 && tempIdx !== existingRealIdx) {
    const merged = mergePersistedFields(prev[existingRealIdx], parsed);
    return prev
      .map((m, idx) => (idx === existingRealIdx ? merged : m))
      .filter((_, idx) => idx !== tempIdx);
  }

  if (existingRealIdx >= 0) {
    const merged = mergePersistedFields(prev[existingRealIdx], parsed);
    const next = prev.slice();
    next[existingRealIdx] = merged;
    return next;
  }

  if (tempIdx >= 0) {
    const merged = mergePersistedFields(prev[tempIdx], parsed);
    const next = prev.slice();
    next[tempIdx] = merged;
    return next;
  }

  if (inc.id <= 0 && !inc.content && !inc.thought_content) {
    return prev;
  }

  const inserted: TimelineMessage = {
    ...inc,
    _streaming: false,
    _pending: false,
    _draft_id: undefined,
  };

  // Place newly inserted persisted messages ahead of trailing unpersisted streaming placeholders
  if (inc.id > 0) {
    let insertAt = prev.length;
    while (insertAt > 0 && prev[insertAt - 1].id < 0 && prev[insertAt - 1]._streaming) {
      insertAt -= 1;
    }
    if (insertAt < prev.length) {
      return [...prev.slice(0, insertAt), inserted, ...prev.slice(insertAt)];
    }
  }

  return [...prev, inserted];
}

/**
 * Atomically strip unpersisted streaming placeholders from an interrupted turn
 * while preserving every already-persisted bubble, then append the user's new optimistic message.
 */
export function prepareTimelineForInterruptSend(
  prev: TimelineMessage[],
  optimisticUserMsg: TimelineMessage,
): TimelineMessage[] {
  const kept = prev.filter((m) => !(m.id < 0 && m._streaming));
  return [...kept, optimisticUserMsg];
}
