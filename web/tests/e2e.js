// End-to-end check of the browser planner, served by tools/web_planner.py.
//   node web/tests/e2e.js URL VERIFY.json CBCT.nii.gz   (ARCH_FROM / CANAL_FROM: tap positions, see make_taps.py)
// 1 sample case: clearances equal the planner's engine on 80 poses; an adjustment survives a reload; every export works
// 2 a raw CBCT planned by hand: jaw, arch, full detail, implant, canal tracing, persistence
const {chromium} = require('playwright');
const fs = require('fs');
const [URL, VERIFY, CBCT] = process.argv.slice(2);
const OUT = process.env.OUT || '/tmp/e2e'; fs.mkdirSync(OUT, {recursive: true});
let fails = 0; const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
(async () => {
  const b = await chromium.launch({args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const ctx = await b.newContext({viewport: {width: 1400, height: 900}, acceptDownloads: true});
  const p = await ctx.newPage();
  p.on('pageerror', e => { console.log('pageerror:', e.message); fails++; });
  const ready = () => p.waitForFunction(() => window.__full === true, null, {timeout: 240000});
  // ---------- 1. sample case
  await p.goto(URL); await p.waitForSelector('#sampleB:not([hidden])'); await p.click('#sampleB'); await ready();
  const V = JSON.parse(fs.readFileSync(VERIFY, 'utf8'));
  const r = await p.evaluate(V => { const T = window.__T, L = T.LIB(); let worstShip = 0, worstEng = -1e9, n = 0;
    for (const [site, poses] of Object.entries(V.poses)) for (const q of poses) { const s = L.find(x => x.ref === q.ref && x.d === q.d && x.L === q.L), c = T.clearances(site, q.platform, q.axis, s);
      for (const k of Object.keys(q.engine)) { if (c[k] == null) continue; worstShip = Math.max(worstShip, Math.abs(c[k] - q.engine_on_shipped_maps[k])); worstEng = Math.max(worstEng, c[k] - q.engine[k]); n++; } }
    return {worstShip, worstEng, n}; }, V);
  ok(r.n >= 300 && r.worstShip < 1e-6, `clearances equal the planner's engine on the shipped maps (${r.n} values, worst ${r.worstShip.toExponential(1)} mm)`);
  ok(r.worstEng <= 1e-9, `never larger than the planner's full-precision value (worst ${r.worstEng.toFixed(4)} mm)`);
  const id = await p.evaluate(() => decodeURIComponent(location.hash.slice(1)));
  // adjust: move 46 by 1 mm with the keyboard, change size, then reload
  await p.evaluate(() => window.__T.pick('46'));
  await p.click('#v-xs', {position: {x: 30, y: 30}}).catch(() => {});
  for (let i = 0; i < 4; i++) await p.keyboard.press('ArrowRight');
  await p.selectOption('#size', {index: 0});
  await p.waitForTimeout(1200);
  const before = await p.evaluate(() => { const q = window.__S().pose('46'); return {p: q.p, ref: q.s.ref, dev: document.querySelector('#dev').textContent}; });
  await p.reload(); await ready(); await p.waitForTimeout(500);
  const after = await p.evaluate(() => { const q = window.__S().pose('46'); return {p: q.p, ref: q.s.ref, dev: document.querySelector('#dev').textContent}; });
  ok(JSON.stringify(before.p.map(x => x.toFixed(6))) === JSON.stringify(after.p.map(x => x.toFixed(6))) && before.ref === after.ref && /Moved/.test(after.dev), `adjustment kept after reload (${after.dev}, ref ${after.ref})`);
  await p.screenshot({path: OUT + '/1-sample-adjusted.png'});
  // exports
  await p.click('#exportB');
  for (const [x, re] of [['plan', /plan_lower\.json$/], ['stl', /implants\.stl$/], ['report', /report\.html$/], ['backup', /\.ipcase$/]]) {
    const [d] = await Promise.all([p.waitForEvent('download', {timeout: 120000}), p.click(`#exList [data-x=${x}]`)]);
    const path = OUT + '/' + d.suggestedFilename(); await d.saveAs(path); ok(re.test(path) && fs.statSync(path).size > 500, `export ${x}: ${d.suggestedFilename()} (${fs.statSync(path).size} bytes)`);
  }
  await p.click('#closeX');
  // back to the library: the case is listed
  await p.click('#backB'); await p.waitForSelector('#caseList .case');
  const rows = await p.$$eval('#caseList .case .meta', e => e.map(x => x.textContent.replace(/\s+/g, ' ').trim()));
  ok(rows.length === 1 && /2 implants/.test(rows[0]), 'library lists the case: ' + rows[0]);
  await p.screenshot({path: OUT + '/0-library.png'});
  // ---------- 2. raw CBCT by hand
  const [fc] = await Promise.all([p.waitForEvent('filechooser'), p.click('#pickFiles')]);
  await fc.setFiles([CBCT]);
  await p.waitForTimeout(500); if (await p.$('#importS.on')) await p.click('#impHand');
  await p.waitForFunction(() => window.__ready === true && document.querySelector('#setup') && !document.querySelector('#setup').hidden, null, {timeout: 240000});
  await p.click('#setup [data-j=lower]');
  await p.screenshot({path: OUT + '/2-setup.png'});
  // the arch points: along the sample's planner arch (as a dentist would tap it), at its own level
  const D = JSON.parse(fs.readFileSync(process.env.ARCH_FROM || VERIFY.replace(/verify\.json$/, 'arch.json'), 'utf8'));
  await p.evaluate(pts => { const T = window.__T; const z = pts[Math.floor(pts.length / 2)][2]; T.st.C = [0, 0, z]; T.redraw(false); }, D);
  await p.waitForTimeout(300);
  const box = await p.$eval('#v-ax', e => { const r = e.getBoundingClientRect(); return {x: r.left, y: r.top}; });
  for (const q of D) { const s = await p.evaluate(q => { const T = window.__T, v = T.V.ax, f = T.frameOf(v), s = T.toScreen(v, f, q); return s; }, q); await p.mouse.click(box.x + s[0], box.y + s[1]); }
  await p.screenshot({path: OUT + '/3-arch.png'});
  await p.click('#suDone');
  await p.waitForFunction(() => document.querySelector('#sharp').hidden, null, {timeout: 240000});
  await p.waitForTimeout(800);
  // move to 46 area and add an implant there
  const crest = JSON.parse(fs.readFileSync(VERIFY, 'utf8')).poses['46'][0].platform;
  await p.evaluate(c => { const T = window.__T; T.st.C = c; T.st.follow = false; T.redraw(false); }, crest);
  await p.click('#addImp'); await p.waitForSelector('#addS.on');
  const sug = await p.$eval('#addTeeth .chip.on', e => e.textContent);
  ok(['45', '46', '47'].includes(sug), 'tooth number suggested from the arch position: ' + sug + ' (true site 46)');
  await p.click('#addTeeth [data-t="46"]'); await p.click('#addGo'); await p.waitForTimeout(500);
  let res = await p.evaluate(() => Object.keys(window.__S().res['46']).filter(k => !k.startsWith('_')));
  ok(res.length === 0, 'no canal value before tracing: ' + JSON.stringify(res));
  // trace the right canal in the panoramic from the planner's canal (sample points from the SDF-free reference list)
  const canal = JSON.parse(fs.readFileSync(process.env.CANAL_FROM || VERIFY.replace(/verify\.json$/, 'canal.json'), 'utf8'));
  await p.evaluate(() => window.__T.setFocus('pano')); await p.click('#tCanal'); await p.waitForTimeout(300);
  const pb = await p.$eval('#v-pano', e => { const r = e.getBoundingClientRect(); return {x: r.left, y: r.top}; });
  for (const q of canal.right) { const s = await p.evaluate(q => { const T = window.__T, v = T.V.pano, f = T.frameOf(v); return T.toScreen(v, f, q); }, q); await p.mouse.click(pb.x + s[0], pb.y + s[1]); }
  await p.click('#canalDone'); await p.waitForTimeout(400);
  const c46 = await p.evaluate(() => window.__S().res['46']['mandibular canal']);
  ok(c46 != null && c46 > 0 && c46 < 12, `canal distance measured to the traced canal: ${c46 && c46.toFixed(2)} mm`);
  await p.screenshot({path: OUT + '/4-hand-pano.png'});
  await p.evaluate(() => { window.__T.setFocus('xs'); window.__T.pick('46'); }); await p.waitForTimeout(500);
  await p.screenshot({path: OUT + '/5-hand-xs.png'});
  const hid = await p.evaluate(() => decodeURIComponent(location.hash.slice(1)));
  await p.waitForTimeout(800); await p.reload(); await p.waitForFunction(() => window.__ready === true, null, {timeout: 120000}); await p.waitForTimeout(3000);
  const kept = await p.evaluate(() => ({keys: window.__S().keys, canal: window.__S().res['46'] && window.__S().res['46']['mandibular canal'], jaw: window.__S().jaw, hi: window.__T.GLS.level}));
  ok(kept.keys.join() === '46' && Math.abs(kept.canal - c46) < 1e-9 && kept.jaw === 'lower' && kept.hi === 'hi', `hand case kept after reload (implant, canal ${kept.canal && kept.canal.toFixed(2)} mm, full detail ${kept.hi})`);
  // ---------- 3. automatic planning by the planner on this computer (AUTO_FILES: scan + label map + STL, server started with IMPLANT_PLANNER_WEB_ASSUME_AI=1)
  if (process.env.AUTO_FILES) {
    await p.goto(URL); await p.waitForSelector('#caseList .case');
    const [fc3] = await Promise.all([p.waitForEvent('filechooser'), p.click('#pickFiles')]);
    await fc3.setFiles(process.env.AUTO_FILES.split(','));
    await p.waitForSelector('#importS.on'); await p.screenshot({path: OUT + '/6-choose.png'}); await p.click('#impAuto');
    await ready(); await p.waitForTimeout(1500);
    const a = await p.evaluate(() => ({keys: window.__S().keys, exact: Object.values(window.__S().res).every(r => r._exact), scans: window.__S().scans.length}));
    ok(a.keys.slice().sort().join() === '36,46' && a.exact && a.scans === 1, `planned automatically on this computer and opened: implants ${a.keys}, planner's maps ${a.exact}, aligned scan ${a.scans}`);
    await p.screenshot({path: OUT + '/7-auto.png'});
  }
  await b.close();
  console.log(fails ? `${fails} FAILED` : 'ALL PASSED'); process.exit(fails ? 1 : 0);
})();
