import type { OutfitLog } from './types';

// Mirror backend/app/world/wardrobe_state.py for legacy snapshots without a state enum.
const removed = /^(?:目前|当前|现在|正在|已经|已)*(?:裸睡(?:中)?|全裸|未着衣物?|没(?:有)?穿衣服|一丝不挂|不着寸缕|脱光(?:了)?(?:衣服|衣物)?|脱下(?:了)?(?:所有|全部|全身)衣[服物]|(?:所有|全部|全身)?衣[服物](?:已经|已|都|全部|均)*脱(?:下|掉|光)(?:了)?)$/;
const dressed = /^(?:(?:目前|当前|现在|已经|已|又|重新)*(?:穿上|穿好|换上|穿回|穿着).+|已穿好|穿戴整齐|已重新穿好)$/;

export function wearState(snapshot?: { state_note?: string | null } | null) {
  if (!snapshot) return 'unknown';
  const note = snapshot.state_note?.trim() || '';
  if (/^(?:已|已经)?脱下$/.test(note)) return 'empty';
  for (const part of note.split(/[，。；,;\n]/).reverse()) {
    if (dressed.test(part.trim())) return 'worn';
    if (removed.test(part.trim())) return 'empty';
  }
  return 'worn';
}

// History is newest first. Don't infer an action from an isolated snapshot.
export function changeLabel(row: OutfitLog, older?: OutfitLog) {
  if (wearState(row) === 'empty') return '已卸下';
  if (!older || older.character_id !== row.character_id) return '穿搭记录';
  if (wearState(older) === 'empty') return '穿上';
  const same = row.wardrobe_item_id && older.wardrobe_item_id
    ? row.wardrobe_item_id === older.wardrobe_item_id
    : row.outfit_name === older.outfit_name && row.outfit_description === older.outfit_description;
  if (!same) return '换装';
  return row.state_note !== older.state_note || row.visual_tags !== older.visual_tags || row.accessories_text !== older.accessories_text
    ? '状态调整' : '同款记录';
}
