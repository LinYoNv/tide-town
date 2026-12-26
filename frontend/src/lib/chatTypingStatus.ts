export type AirTypingKind = 'typing' | 'waking';
export type AirTypingMode = 'in_person' | 'phone';
export type ActiveGenerationStage =
  | 'selecting'
  | 'streaming'
  | 'relay_deciding'
  | 'finishing';

export interface AirTypingState {
  charIds: string[];
  label: string;
  kind: AirTypingKind;
}

export interface TypingCharacterLookup {
  name?: string | null;
}

export interface StreamingMessageLike {
  _streaming?: boolean;
  sender_type?: string | null;
  sender_id?: string | null;
}

export interface ActiveGenerationSnapshotLike {
  active?: boolean;
  stage?: ActiveGenerationStage | string | null;
  pending_target_ids?: ReadonlyArray<string> | null;
  drafts?: ReadonlyArray<{ character_id?: string | null }> | null;
}

export interface ResolveSnapshotAirStatusParams {
  snapshot: ActiveGenerationSnapshotLike | null | undefined;
  shouldKeepSending: boolean;
  activeStreamingCharIds: Iterable<string>;
  prevAirStatus: AirTypingState | null;
  charMap: ReadonlyMap<string, TypingCharacterLookup>;
  mode: AirTypingMode;
  isHydration?: boolean;
}

export interface SseSessionEndSyncParams {
  detached: boolean;
  isSameRoom: boolean;
  userSaved: boolean;
  userStopped: boolean;
  streamEndedNormally: boolean;
  hadDiscardedStreamingDraft?: boolean;
  needsDirectedSceneSync?: boolean;
}

export type AirTypingSseEvent =
  | { type: 'send_start'; hasAwakeTarget: boolean }
  | { type: 'air_decision'; targets: ReadonlyArray<string> }
  | { type: 'character_start'; characterId: string }
  | {
      type: 'character_done';
      characterId?: string | null;
      expectingFollowup?: boolean;
      hasActiveDrafts?: boolean;
    }
  | { type: 'relay_deciding'; hasActiveDrafts?: boolean }
  | { type: 'defer_asleep'; characterId?: string | null }
  | { type: 'error'; characterId?: string | null }
  | { type: 'done' | 'stopped' | 'superseded' };

export function getSituationalTypingPhrase(
  mode: AirTypingMode,
  kind: AirTypingKind = 'typing',
): string {
  if (kind === 'waking') return '揉揉眼睛醒来中…';
  return mode === 'phone' ? '正在低头打字…' : '正组织语言…';
}

export function formatTypingStatus(
  charIds: Iterable<string>,
  charMap: ReadonlyMap<string, TypingCharacterLookup>,
  mode: AirTypingMode,
  kind: AirTypingKind = 'typing',
): AirTypingState | null {
  const uniqueIds: string[] = [];
  const names: string[] = [];
  const seen = new Set<string>();
  for (const rawId of charIds) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (!cid || seen.has(cid)) continue;
    seen.add(cid);
    uniqueIds.push(cid);
    const displayName = charMap.get(cid)?.name?.trim();
    names.push(displayName || cid);
  }
  if (uniqueIds.length === 0) return null;
  const phrase = getSituationalTypingPhrase(mode, kind);
  return {
    charIds: uniqueIds,
    label: `${names.join('、')} ${phrase}`,
    kind,
  };
}

export function extractStreamingSenderIds(
  messages: ReadonlyArray<StreamingMessageLike>,
): Set<string> {
  const streamingSenderIds = new Set<string>();
  for (const msg of messages) {
    if (!msg._streaming || msg.sender_type === 'user') continue;
    const senderId = typeof msg.sender_id === 'string' ? msg.sender_id.trim() : '';
    if (senderId) {
      streamingSenderIds.add(senderId);
    }
  }
  return streamingSenderIds;
}

/**
 * Pure view-model resolver for the bottom `chat-air-typing-status` capsule.
 * Ensures no character who already has an active `_streaming` bubble in `messages`
 * (and no generic empty-`charIds` placeholder once any character bubble is streaming)
 * ever produces a duplicate typing indicator below the timeline.
 */
export function resolveVisibleAirTypingStatus(
  airStatus: AirTypingState | null,
  messages: ReadonlyArray<StreamingMessageLike>,
  charMap: ReadonlyMap<string, TypingCharacterLookup>,
  mode: AirTypingMode,
): AirTypingState | null {
  if (!airStatus) return null;
  const streamingSenderIds = extractStreamingSenderIds(messages);

  if (airStatus.charIds.length === 0) {
    return streamingSenderIds.size > 0 ? null : airStatus;
  }

  const remainingIds: string[] = [];
  for (const rawId of airStatus.charIds) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (!cid || streamingSenderIds.has(cid)) continue;
    remainingIds.push(cid);
  }

  if (remainingIds.length === 0) {
    return null;
  }

  return formatTypingStatus(remainingIds, charMap, mode, airStatus.kind);
}

/**
 * Prunes specific character IDs (and optionally generic empty-`charIds` placeholders)
 * from pending `airStatus` as characters start streaming, complete, defer, or fail.
 */
export function pruneAirTypingStatus(
  airStatus: AirTypingState | null,
  excludeCharIds: Iterable<string>,
  charMap: ReadonlyMap<string, TypingCharacterLookup>,
  mode: AirTypingMode,
  opts?: { clearGeneric?: boolean },
): AirTypingState | null {
  if (!airStatus) return null;

  if (airStatus.charIds.length === 0) {
    return opts?.clearGeneric ? null : airStatus;
  }

  const excluded = new Set<string>();
  for (const rawId of excludeCharIds) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (cid) excluded.add(cid);
  }
  if (excluded.size === 0) return airStatus;

  const remainingIds: string[] = [];
  for (const rawId of airStatus.charIds) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (!cid || excluded.has(cid)) continue;
    remainingIds.push(cid);
  }

  if (remainingIds.length === 0) {
    return null;
  }

  return formatTypingStatus(remainingIds, charMap, mode, airStatus.kind);
}

/**
 * Lightweight generic waiting capsule shown during speaker selection (`selecting`)
 * or multi-hop relay decision (`relay_deciding`) when no streaming bubble is visible yet.
 */
export function createSelectingAirTypingStatus(mode: AirTypingMode): AirTypingState {
  return {
    charIds: [],
    label: getSituationalTypingPhrase(mode, 'typing'),
    kind: 'typing',
  };
}

/**
 * Extracts queued `pending_target_ids` from an active generation snapshot,
 * excluding any characters that already have active streaming bubbles.
 */
export function extractSnapshotPendingTargetIds(
  snapshot: ActiveGenerationSnapshotLike | null | undefined,
  activeStreamingCharIds: Iterable<string> = [],
): string[] {
  if (!snapshot || !Array.isArray(snapshot.pending_target_ids)) return [];
  const activeSet = new Set<string>();
  for (const rawId of activeStreamingCharIds) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (cid) activeSet.add(cid);
  }
  const pending: string[] = [];
  const seen = new Set<string>();
  for (const rawId of snapshot.pending_target_ids) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (!cid || activeSet.has(cid) || seen.has(cid)) continue;
    seen.add(cid);
    pending.push(cid);
  }
  return pending;
}

/**
 * Returns `true` when an active generation snapshot indicates pending work
 * (queued unstarted targets, `selecting`, or `relay_deciding`) even if no
 * streaming draft bubble currently survives in the local timeline.
 */
export function hasActiveSnapshotPendingWork(
  snapshot: ActiveGenerationSnapshotLike | null | undefined,
  activeStreamingCharIds: Iterable<string> = [],
): boolean {
  if (!snapshot?.active) return false;
  if (extractSnapshotPendingTargetIds(snapshot, activeStreamingCharIds).length > 0) {
    return true;
  }
  const stage = typeof snapshot.stage === 'string' ? snapshot.stage.trim().toLowerCase() : '';
  return stage === 'selecting' || stage === 'relay_deciding';
}

/**
 * Resolves the restored bottom waiting capsule (`airStatus`) from an active generation
 * snapshot on room hydration or silent reconnect sync:
 * - Restores unstarted `pending_target_ids` while excluding already-streaming characters;
 * - Keeps generic waiting capsule during `selecting` / `relay_deciding` when no bubble streams;
 * - Never duplicates characters that already have streaming bubbles;
 * - Fully backward-compatible with legacy snapshots lacking `stage` / `pending_target_ids`.
 */
export function resolveAirTypingStatusFromSnapshot(
  params: ResolveSnapshotAirStatusParams,
): AirTypingState | null {
  const {
    snapshot,
    shouldKeepSending,
    activeStreamingCharIds,
    prevAirStatus,
    charMap,
    mode,
    isHydration = false,
  } = params;

  if (!shouldKeepSending) {
    return null;
  }

  const activeSet = new Set<string>();
  for (const rawId of activeStreamingCharIds) {
    const cid = typeof rawId === 'string' ? rawId.trim() : '';
    if (cid) activeSet.add(cid);
  }

  const stage = typeof snapshot?.stage === 'string' ? snapshot.stage.trim().toLowerCase() : '';
  const hasExplicitPendingList = Array.isArray(snapshot?.pending_target_ids);
  const pendingIds = hasExplicitPendingList
    ? extractSnapshotPendingTargetIds(snapshot, activeSet)
    : [];

  if (pendingIds.length > 0) {
    const preserveWaking =
      !isHydration &&
      prevAirStatus?.kind === 'waking' &&
      (prevAirStatus.charIds.length === 0 ||
        pendingIds.every((id) => prevAirStatus.charIds.includes(id)));
    return formatTypingStatus(
      pendingIds,
      charMap,
      mode,
      preserveWaking ? 'waking' : 'typing',
    );
  }

  if (stage === 'selecting' || stage === 'relay_deciding') {
    if (activeSet.size > 0) return null;
    if (!isHydration && prevAirStatus?.kind === 'waking' && prevAirStatus.charIds.length === 0) {
      return prevAirStatus;
    }
    return createSelectingAirTypingStatus(mode);
  }

  if (hasExplicitPendingList) {
    if (activeSet.size > 0 || stage === 'streaming' || stage === 'finishing') {
      return null;
    }
    if (!isHydration && prevAirStatus) {
      return prevAirStatus;
    }
    return createSelectingAirTypingStatus(mode);
  }

  if (activeSet.size > 0) {
    if (isHydration) return null;
    return pruneAirTypingStatus(prevAirStatus, activeSet, charMap, mode, {
      clearGeneric: true,
    });
  }

  if (!isHydration && prevAirStatus) {
    return prevAirStatus;
  }
  return createSelectingAirTypingStatus(mode);
}

/**
 * Determines whether an SSE turn teardown must trigger a silent room state sync.
 * Any stream that already persisted the user message (`userSaved`) and terminated
 * abnormally (`!userStopped && !streamEndedNormally`) unconditionally reconciles
 * with the backend (bypassing throttle).
 */
export function shouldSyncRoomAfterSseEnd(
  params: SseSessionEndSyncParams,
): { shouldSync: boolean; bypassThrottle: boolean } {
  if (params.detached || !params.isSameRoom) {
    return { shouldSync: false, bypassThrottle: false };
  }
  const endedAbnormallyAfterSave =
    params.userSaved && !params.userStopped && !params.streamEndedNormally;
  const shouldSync = Boolean(
    endedAbnormallyAfterSave ||
      params.hadDiscardedStreamingDraft ||
      params.needsDirectedSceneSync,
  );
  const bypassThrottle = Boolean(
    endedAbnormallyAfterSave || params.needsDirectedSceneSync,
  );
  return { shouldSync, bypassThrottle };
}

/**
 * Pure state transition helper for `airStatus` across SSE / WS chat lifecycle events,
 * including multi-hop `A -> B -> C` relay gaps (`relay_deciding`).
 */
export function applyAirTypingSseStep(
  prevAirStatus: AirTypingState | null,
  event: AirTypingSseEvent,
  charMap: ReadonlyMap<string, TypingCharacterLookup>,
  mode: AirTypingMode,
): AirTypingState | null {
  switch (event.type) {
    case 'send_start':
      return event.hasAwakeTarget ? createSelectingAirTypingStatus(mode) : null;
    case 'air_decision': {
      const targets = Array.isArray(event.targets) ? event.targets : [];
      return targets.length > 0 ? formatTypingStatus(targets, charMap, mode) : null;
    }
    case 'character_start':
      return pruneAirTypingStatus(prevAirStatus, [event.characterId], charMap, mode, {
        clearGeneric: true,
      });
    case 'character_done': {
      const pruned = event.characterId
        ? pruneAirTypingStatus(prevAirStatus, [event.characterId], charMap, mode)
        : prevAirStatus;
      if (!pruned && event.expectingFollowup && !event.hasActiveDrafts) {
        return createSelectingAirTypingStatus(mode);
      }
      return pruned;
    }
    case 'relay_deciding': {
      if (event.hasActiveDrafts) {
        return prevAirStatus;
      }
      if (prevAirStatus && prevAirStatus.charIds.length > 0) {
        return prevAirStatus;
      }
      return prevAirStatus ?? createSelectingAirTypingStatus(mode);
    }
    case 'defer_asleep':
      return event.characterId
        ? pruneAirTypingStatus(prevAirStatus, [event.characterId], charMap, mode)
        : prevAirStatus;
    case 'error':
      return event.characterId
        ? pruneAirTypingStatus(prevAirStatus, [event.characterId], charMap, mode)
        : null;
    case 'done':
    case 'stopped':
    case 'superseded':
      return null;
  }
}
