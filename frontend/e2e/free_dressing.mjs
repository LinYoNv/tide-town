// From frontend: node e2e/free_dressing.mjs (Edge, or PLAYWRIGHT_EXECUTABLE_PATH).
// Render the actual panel against a local in-memory API, not a live town.
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import react from '@vitejs/plugin-react';
import tailwind from '@tailwindcss/vite';

const vite = await createServer({
  configFile: false, plugins: [react(), tailwind()], logLevel: 'error',
  server: { host: '127.0.0.1', port: 0, hmr: false },
});
let browser;
try {
  await vite.listen();
  const root = vite.resolvedUrls.local[0];
  const html = await vite.transformIndexHtml('/', `<!doctype html>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <div id="root"></div><script type="module">
    import React from 'react';
    import {createRoot} from 'react-dom/client';
    import {FreeDressingPanel} from '/src/pages/FreeDressingPanel.tsx';
    import '/src/index.css';
    function Test() {
      const [outfit, refresh] = React.useState(null);
      window.notifyOutfit = () => refresh({});
      return React.createElement(FreeDressingPanel, {characterId:'demo', outfit, onSaved:window.notifyOutfit});
    }
    createRoot(document.querySelector('#root')).render(React.createElement(Test));
  </script>`);
  const executablePath = process.env.PLAYWRIGHT_EXECUTABLE_PATH;
  browser = await chromium.launch(executablePath ? { executablePath } : { channel: 'msedge' });
  const page = await browser.newPage({ viewport: {width: 360, height: 800} });
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', err => { errors.push(err.message); console.error(err.message); });
  const shirt = {slot:'top', name:'衬衫', description:'白色', visual_tags:'white shirt'};
  let ai = false, enabled = false, locked = false, version = 1, writes = 0;
  let pieces = [], removed = [], collection = [{...shirt, id:'s'}];
  const draft = pieces => ({pieces, set_fields: pieces.length ? {
    description:pieces.map(p=>`${p.name}：${p.description}`).join('；'),
    visual_tags:pieces.map(p=>p.visual_tags).join(', '),
  } : null});
  const current = () => ({...draft(pieces), category:'outdoor', removed, version:String(version), locked});
  await page.route('**/*', async route => {
    const req = route.request(), url = req.url();
    if (url === root) return route.fulfill({contentType:'text/html', body:html});
    if (!url.startsWith(root)) return route.abort();
    if (!url.startsWith(root+'api/')) return route.continue();
    const body = req.postDataJSON();
    const reply = json => route.fulfill({json});
    switch (new URL(url).pathname.replace('/api/wardrobe/free/demo','')) {
      case '':
        if (req.method() === 'PUT') enabled = body.free_dressing;
        if (!enabled) ai = false;
        return reply({free_dressing:enabled, ai_dressing:ai, pieces:collection});
      case '/ai':
        assert.equal(enabled, true);
        assert.equal(req.method(), 'PUT');
        ai = body.ai_dressing;
        return reply({ai_dressing:ai});
      case '/preview':
        return reply(draft([...body.base.filter(p=>!body.remove.includes(p.slot) && !body.equip.some(i=>i.slot===p.slot)), ...body.equip]));
      case '/current': return reply(current());
      case '/wear': {
        writes++;
        if (body.version !== String(version) || locked) return route.fulfill({status:409, json:{message:'穿搭已变化'}});
        if (body.pieces) { pieces = body.pieces; removed = []; }
        else {
          const [from,to] = body.worn ? [removed,pieces] : [pieces,removed];
          const i = from.findIndex(p=>p.slot===body.slot);
          assert.notEqual(i,-1);
          to.push(...from.splice(i,1));
        }
        version++;
        return reply(current());
      }
      case '/pieces': {
        const item = {...body, id:'c'};
        collection = [...collection, item];
        return reply(item);
      }
      default: errors.push(url); return route.abort();
    }
  });
  const button = name => page.getByRole('button',{name,exact:true});
  const click = name => button(name).click();
  await page.goto(root);
  await page.locator('summary').click();
  const master = page.getByRole('switch', {name:'自由穿搭', exact:true});
  const auto = page.getByRole('switch', {name:'AI 自主穿搭', exact:true});
  await master.click();
  assert.equal(await auto.getAttribute('aria-checked'), 'false');
  await auto.click();
  await page.locator('[aria-label="AI 自主穿搭"][aria-checked="true"]').waitFor();
  await page.reload();
  await page.locator('summary').click();
  assert.equal(await auto.getAttribute('aria-checked'), 'true');
  await master.click();
  await auto.waitFor({state:'hidden'});
  await master.click();
  assert.equal(await auto.getAttribute('aria-checked'), 'false');
  await click('上衣 · 衬衫');
  await page.getByLabel('部位',{exact:true}).selectOption('outerwear');
  await page.getByLabel('单品名称').fill('风衣');
  await page.getByLabel('单品描述').fill('蓝色');
  await page.getByLabel('视觉标签').fill('blue coat');
  await click('加入预览');
  assert.equal(writes,0);
  await click('穿上这套搭配');
  await click('脱下风衣');
  await button('穿回风衣').waitFor();
  assert.deepEqual(pieces,[shirt]);
  assert.equal(removed[0].visual_tags,'blue coat');
  await page.reload();
  await page.locator('summary').click();
  await click('穿回风衣');
  await button('脱下风衣').waitFor();
  assert.equal(pieces[1].visual_tags,'blue coat');
  await click('收藏风衣');
  await button('外套 · 风衣').waitFor();
  await click('复制正在穿的单品到草稿');
  await page.getByRole('button',{name:'移除'}).last().click();
  await page.getByText('视觉标签：white shirt',{exact:true}).waitFor();
  assert.equal(writes,3);
  assert.equal(pieces.length,2);
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth),true);
  // Simulate another client changing the outfit. A rejected write must refresh, not retry.
  pieces = [shirt]; version++;
  await click('脱下风衣');
  await button('脱下风衣').waitFor({state:'detached'});
  await button('脱下衬衫').waitFor();
  locked = true;
  await page.evaluate(()=>window.notifyOutfit());
  await page.getByText(/穿搭已锁定/).waitFor();
  assert.equal(await button('脱下衬衫').isDisabled(),true);
  assert.equal(await button('穿上这套搭配').isDisabled(),true);
  assert.equal(writes,4);
  assert.deepEqual(errors,[]);
  console.log('PASS: 360px panel, wear, remove, reload, restore, collect, draft isolation, conflict and live lock');
} finally {
  await browser?.close();
  await vite.close();
}
