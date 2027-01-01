// Specific garment phrases must precede broad matches such as 裤 and dress.
const rules = [
  ['outerwear', /卫衣外套|外套|风衣|大衣|羽绒服|夹克|开衫|雨衣|冲锋衣|西装上衣|棉服|披肩|\b(?:raincoat|windbreaker|trench(?: coat)?|puffer|overcoat|coat|jacket|cardigan|blazer|parka)\b/i],
  ['socks', /连裤袜|裤袜|丝袜|打底袜|\b(?:pantyhose|tights)\b/i],
  ['top', /[tＴ]恤|\b(?:t-shirt|tee)\b/i],
  ['top', /(?:正装|礼服)?衬[衣衫]|\b(?:dress\s+)?shirt\b|\bblouse\b/i],
  ['bottom', /半身.{0,4}裙|裤裙/i],
  ['bottom', /短裤|长裤|牛仔裤|西裤|运动裤|阔腿裤|裤子|\b(?:trousers|shorts|jeans)\b/i],
  ['one_piece', /连衣裙|连体[衣裤装]|旗袍|礼服|睡裙|\b(?:dress|jumpsuit)\b/i],
  ['bottom', /裙|\bskirt\b/i],
  ['bottom', /裤|\bpants\b/i],
  ['top', /上衣|毛衣|背心|吊带衫|卫衣|针织衫|短袖|长袖衫|\b(?:sweater|hoodie|top)\b/i],
  ['footwear', /运动鞋|鞋|靴|\b(?:shoes|boots|sneakers|slippers)\b/i],
  ['socks', /袜|\b(?:socks|stockings)\b/i],
  ['eyewear', /眼镜|墨镜|\bglasses\b/i],
  ['headwear', /发夹|帽|发带|\bhat\b/i],
  ['accessory', /围巾|项链|手链|腰带|耳环|\bscarf\b/i],
] as const;

type Slot = typeof rules[number][0];
type Piece = { slot: Slot; name: string; description: string; visual_tags: string };
const separators = /[，,、。；;+/\n]|搭配|配上|外搭|内搭|脚踩|穿着|穿上|下身|上身|配以|以及|(?<!柔|温|饱)和(?!服)|与|配(?!饰|色|件)|\b(?:and|with)\b/i;
const negated = /不穿|没穿|脱下|没有|未穿|不戴|^无(?!袖|领|肩带|缝)|\b(?:no|without)\b/i;

const genericNames: Record<string, string> = { 裙: '裙子', 裤: '裤子', 鞋: '鞋子', 靴: '靴子', 袜: '袜子', 帽: '帽子' };

function shortName(item: string, match: RegExpExecArray) {
  const core = match[0].replace(/\s+/g, ' ');
  const prefix = Array.from(item.slice(0, match.index + match[0].length));
  if (prefix.length >= 2 && prefix.length <= 16) return prefix.join('');
  return genericNames[core] ?? core;
}

// Reserve two characters per separator. Short fragments keep their full text;
// only longer ones share the remaining space. Count Unicode code points like Python.
function fitFields(pieces: Piece[], field: 'description' | 'visual_tags') {
  const entries = pieces.map(piece => ({ piece, chars: Array.from(piece[field]) }));
  let budget = 300 - 2 * Math.max(0, pieces.length - 1);
  if (field === 'description') {
    for (const piece of pieces) budget -= Array.from(piece.name).length + 1; // name：description
  }
  entries.sort((a, b) => a.chars.length - b.chars.length);
  entries.forEach(({ piece, chars }, index) => {
    const limit = Math.floor(budget / (entries.length - index));
    if (chars.length > limit) piece[field] = chars.slice(0, limit).join('').trimEnd();
    budget -= Math.min(limit, chars.length);
  });
}

function identify(item: string) {
  for (const [slot, pattern] of rules) {
    const match = pattern.exec(item);
    if (match) return { slot, pattern, match };
  }
}

export function splitLegacyOutfit(description: string, tags: string) {
  const parts = new Map<Slot, Piece>();
  for (const [text, isTag] of [[description, false], [tags, true]] as const) {
    for (const raw of text.split(separators)) {
      const item = raw.trim().replace(/^(?:一件|一条|一双|身穿|脚穿|一顶)/, '').trim();
      if (!item || negated.test(item)) continue;
      const rule = identify(item);
      if (!rule) continue;
      const { slot, pattern, match } = rule;
      if (slot === 'one_piece' && (parts.has('top') || parts.has('bottom'))) continue;
      if ((slot === 'top' || slot === 'bottom') && parts.has('one_piece')) continue;
      const prior = parts.get(slot);
      if (prior) {
        if (isTag && !prior.visual_tags && pattern.test(prior.name)) prior.visual_tags = item;
        continue;
      }
      parts.set(slot, { slot, name: shortName(item, match), description: item, visual_tags: isTag ? item : '' });
    }
  }
  const pieces = [...parts.values()];
  fitFields(pieces, 'description');
  fitFields(pieces, 'visual_tags');
  return pieces;
}
