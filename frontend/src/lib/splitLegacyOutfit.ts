// Match only explicit garments. Keep ambiguous text visible for manual correction.
const rules = [
  ['outerwear', /外套|风衣|大衣|羽绒服|夹克|开衫|雨衣|冲锋衣|西装上衣|棉服|披肩|\b(?:coat|jacket|cardigan|blazer|parka)\b/i],
  ['bottom', /半身.{0,4}裙|短裤|长裤|牛仔裤|西裤|运动裤|阔腿裤|裤子|裤裙|\b(?:pants|trousers|shorts|jeans|skirt)\b/i],
  ['one_piece', /连衣裙|连体[衣裤装]|旗袍|礼服|睡裙|\b(?:dress|jumpsuit)\b/i],
  ['bottom', /裙|裤/],
  ['top', /上衣|衬[衣衫]|毛衣|背心|吊带衫|卫衣|针织衫|短袖|长袖衫|[tＴ]恤|\b(?:shirt|tee|blouse|sweater|hoodie|top)\b/i],
  ['footwear', /鞋|靴|\b(?:shoes|boots|sneakers|slippers)\b/i],
  ['socks', /袜|\b(?:socks|stockings)\b/i],
  ['eyewear', /眼镜|墨镜|\bglasses\b/i],
  ['headwear', /发夹|帽|发带|\bhat\b/i],
  ['accessory', /围巾|项链|手链|腰带|耳环|\bscarf\b/i],
] as const;

type Slot = typeof rules[number][0];
export function splitLegacyOutfit(description: string, tags: string) {
  const parts = new Map<Slot, {slot: Slot; name: string; description: string; visual_tags: string}>();
  for (const [text, isTag] of [[description, false], [tags, true]] as const) {
    for (const raw of text.split(/[，,、。；;。+\n]|搭配|配上|外搭|内搭|脚踩|穿着|穿上|下身|上身|配以/)) {
      const item = raw.trim().replace(/^(?:一件|一条|一双|身穿|脚穿|一顶)/, '');
      if (!item || item.length > 100 || /不穿|没穿|脱下|没有|未穿|不戴|无外套|\b(?:no|without)\b/i.test(item)) continue;
      const slot = rules.find(([, re]) => re.test(item))?.[0];
      if (!slot) continue;
      if (slot === 'one_piece' && (parts.has('top') || parts.has('bottom'))) continue;
      if ((slot === 'top' || slot === 'bottom') && parts.has('one_piece')) continue;
      const prior = parts.get(slot);
      if (prior) {
        if (isTag && !prior.visual_tags) prior.visual_tags = item;
        continue;
      }
      parts.set(slot, { slot, name: item, description: item, visual_tags: isTag ? item : '' });
    }
  }
  return [...parts.values()];
}
