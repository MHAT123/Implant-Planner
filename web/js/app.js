// Start page: the case library, opening scans and case files, and (when the local planner serves this page)
// automatic planning on this computer.
import * as IO from './caseio.js';
import {readVolumeFiles, parseStl} from './importers.js';
import {createScanCase} from './scancase.js';
import {openCase, addScanFiles, toast} from './viewer.js';

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let DEF = null, SERVER = null;

function busy(title, text, frac){ const b = $('#busy'); b.hidden = false; $('#busyT').textContent = title; $('#busyS').textContent = text || ''; $('#busyS').classList.remove('err'); $('#busyX').hidden = true; $('#busyBar').style.width = frac == null ? '0' : Math.round(frac * 100) + '%'; }
function busyFail(title, e){ busy(title, ''); const s = $('#busyS'); s.textContent = e && e.message ? e.message : String(e); s.classList.add('err'); $('#busyX').hidden = false; $('#busyX').onclick = () => { $('#busy').hidden = true; }; }
const done = () => { $('#busy').hidden = true; };
const mb = n => n > 1e9 ? (n / 1e9).toFixed(1) + ' GB' : (n / 1e6).toFixed(n > 1e8 ? 0 : 1) + ' MB';
function ago(t){ if (!t) return ''; const s = (Date.now() - t) / 1000; if (s < 90) return 'just now'; if (s < 3600) return Math.round(s / 60) + ' min ago'; if (s < 86400) return Math.round(s / 3600) + ' h ago';
  const d = new Date(t); return d.toLocaleDateString(undefined, {day: 'numeric', month: 'short', year: d.getFullYear() === new Date().getFullYear() ? undefined : 'numeric'}); }

// ---------------- boot
(async () => {
  try { DEF = await (await fetch('data/defaults.json')).json(); } catch (e) { document.body.innerHTML = '<p style="padding:20px;color:#F2575C">Could not load the planner\'s settings (data/defaults.json).</p>'; return; }
  try { const r = await fetch('api/info', {cache: 'no-store'}); if (r.ok) { const j = await r.json(); if (j && j.planner) SERVER = j; } } catch (e) {}
  const id = decodeURIComponent(location.hash.slice(1));
  window.addEventListener('hashchange', () => location.reload());
  if (id) { const rec = await IO.getCase(id).catch(() => null); if (rec) return openPlanning(rec); }
  library();
})();

async function openPlanning(rec){
  $('#lib').hidden = true; $('#app').hidden = false;
  $('#backB').onclick = () => { location.hash = ''; };
  try { await openCase(rec, DEF, (t, f) => { const b = $('#boot'); if (b) b.textContent = t; }); const b = $('#boot'); if (b) b.remove(); }
  catch (e) { console.error(e); const b = $('#boot'); if (b) { b.innerHTML = `<div style="max-width:460px;text-align:center;color:#F2575C">Could not open this case: ${esc(e.message || e)}</div>`; } }
  bindDrop(document.body, async files => { const stls = files.filter(f => /\.stl$/i.test(f.name)); if (stls.length) { try { await addScanFiles(stls); } catch (e) { toast('Could not read the STL: ' + (e.message || e), 4000); } } else toast('Drop STL scans here, or go back to the case list to open another scan.', 3500); });
}

// ---------------- library
async function library(){
  $('#app').hidden = true; $('#lib').hidden = false;
  const ok = await IO.storageOK();
  if (!ok) $('#privacy').textContent = 'This browser does not allow this page to store cases (private window, or storage turned off). You can still open scans and case files and export your work, but nothing is kept after you close the page.';
  if (SERVER) { $('#serverBox').hidden = false; $('#serverText').textContent = SERVER.ai ? 'This page is served by the planner on this computer, so a scan you drop can be planned automatically here: segmentation, implant sites, implant sizes and the surgical guide. Nothing leaves the computer.'
    : 'This page is served by the planner on this computer. Automatic planning needs the AI model, which is not installed yet: run python install.py once. You can still open scans and plan by hand.'; }
  $('#sampleB').hidden = !(await sampleUrl());
  $('#sampleB').onclick = sample;
  $('#pickDir').onclick = () => $('#dirIn').click(); $('#pickFiles').onclick = () => $('#fileIn').click();
  $('#dirIn').onchange = e => { const f = [...e.target.files]; e.target.value = ''; if (f.length) handleFiles(f); };
  $('#fileIn').onchange = e => { const f = [...e.target.files]; e.target.value = ''; if (f.length) handleFiles(f); };
  bindDrop($('#lib'), handleFiles, $('#drop'));
  await renderList();
}
async function renderList(){
  const el = $('#caseList'); let list = [];
  try { list = await IO.listCases(); } catch (e) { el.innerHTML = `<div class="blank">Stored cases are not available in this browser.</div>`; return; }
  const info = await IO.storageInfo();
  $('#store').textContent = info.usage ? `${mb(info.usage)} used${info.persisted ? ' · protected from clean-up' : ''}` : '';
  $('#countL').textContent = list.length ? `${list.length}` : '';
  if (!list.length) { el.innerHTML = `<div class="blank">No cases yet. Drop a scan above${$('#sampleB').hidden ? '' : ', or open the sample case'}.</div>`; return; }
  el.innerHTML = list.map(r => { const s = r.summary || {};
    return `<div class="case" data-id="${esc(r.id)}"><button class="nm" data-op="open">${esc(r.name)}</button>
      <div class="ops"><button class="txt" data-op="open">Open</button><button class="txt" data-op="backup">Back up</button><button class="txt" data-op="del">Delete</button></div>
      <div class="meta"><span>${r.kind === 'scan' ? 'Planned by hand' : 'Automatic plan'}</span>${r.jaw ? `<span>${esc(r.jaw)} jaw</span>` : '<span>arch not drawn yet</span>'}
      ${s.implants != null ? `<span class="${s.worst === 'bad' ? 'warn' : ''}">${s.implants} implant${s.implants === 1 ? '' : 's'}${s.worst === 'bad' ? ' · margin below minimum' : ''}</span>` : ''}<span>changed ${ago(r.updated)}</span>${r.bytes ? `<span>${mb(r.bytes)}</span>` : ''}</div></div>`; }).join('');
  for (const b of $$('#caseList [data-op]')) b.onclick = async () => { const row = b.closest('.case'), id = row.dataset.id, op = b.dataset.op;
    if (op === 'open') location.hash = id;
    if (op === 'backup') { busy('Packing the case', 'Scan and every adjustment in one file'); try { const rec = await IO.getCase(id); await IO.saveFile(`${rec.name.replace(/[^A-Za-z0-9._ -]+/g, '_')}.ipcase`, await IO.exportBackup(rec)); done(); } catch (e) { busyFail('Could not back up', e); } }
    if (op === 'del') { if (b.dataset.sure) { await IO.deleteCase(id); renderList(); } else { b.dataset.sure = '1'; b.textContent = 'Delete for good?'; b.classList.add('bad'); setTimeout(() => { if (b.isConnected) { delete b.dataset.sure; b.textContent = 'Delete'; b.classList.remove('bad'); } }, 4000); } } };
}
// The sample ships as sample.ipcase from the local server, or packed into an RGB PNG
// (4-byte length, then the bytes) where only image types can be served.
async function sampleUrl(){
  for (const u of ['sample/sample.ipcase', 'sample/sample.png']) { try { const r = await fetch(u, {method: 'HEAD'}); if (r.ok) return u; } catch (e) {} }
  return null;
}
async function fetchBytes(u){
  const r = await fetch(u); if (!r.ok) throw new Error('sample not found');
  const total = +r.headers.get('content-length') || 0, rd = r.body.getReader(), parts = []; let got = 0;
  for (;;) { const {done: d, value} = await rd.read(); if (d) break; parts.push(value); got += value.length; if (total) $('#busyBar').style.width = Math.round(got / total * 100) + '%'; }
  return new Blob(parts);
}
async function unpackPng(blob){
  const bm = await createImageBitmap(blob, {colorSpaceConversion: 'none', premultiplyAlpha: 'none'});
  const c = new OffscreenCanvas(bm.width, bm.height), g = c.getContext('2d', {willReadFrequently: true}); g.drawImage(bm, 0, 0);
  const px = g.getImageData(0, 0, bm.width, bm.height).data, n = bm.width * bm.height, rgb = new Uint8Array(n * 3);
  for (let i = 0, j = 0; i < n; i++, j += 3) { rgb[j] = px[i * 4]; rgb[j + 1] = px[i * 4 + 1]; rgb[j + 2] = px[i * 4 + 2]; }
  const len = new DataView(rgb.buffer).getUint32(0, true);
  if (len > rgb.length - 4) throw new Error('sample image is damaged');
  return new Blob([rgb.subarray(4, 4 + len)]);
}
async function sample(){
  busy('Getting the sample case', 'A public scan with an automatic plan', 0);
  try { const u = await sampleUrl(); if (!u) throw new Error('sample not found');
    let b = await fetchBytes(u); if (u.endsWith('.png')) b = await unpackPng(b);
    const rec = await IO.importPackage(new File([b], 'sample.ipcase')); rec.name = 'Sample case (public scan)'; await IO.putCase(rec); IO.askPersist(); location.hash = rec.id;
  } catch (e) { busyFail('Could not get the sample', e); }
}

// ---------------- files in
function bindDrop(el, onFiles, zone){
  const z = zone || el; let n = 0;
  el.addEventListener('dragenter', e => { e.preventDefault(); n++; z.classList.add('over'); });
  el.addEventListener('dragleave', () => { if (--n <= 0) { n = 0; z.classList.remove('over'); } });
  el.addEventListener('dragover', e => e.preventDefault());
  el.addEventListener('drop', async e => { e.preventDefault(); n = 0; z.classList.remove('over'); const files = await droppedFiles(e.dataTransfer); if (files.length) onFiles(files); });
}
async function droppedFiles(dt){
  const items = [...(dt.items || [])].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (!items.length) return [...dt.files];
  const out = [];
  async function walk(en, path){
    if (en.isFile) { const f = await new Promise((res, rej) => en.file(res, rej)); try { Object.defineProperty(f, 'relPath', {value: path + f.name}); } catch (e) {} out.push(f); }
    else if (en.isDirectory) { const rd = en.createReader(); for (;;) { const batch = await new Promise((res, rej) => rd.readEntries(res, rej)); if (!batch.length) break; for (const c of batch) await walk(c, path + en.name + '/'); } }
  }
  for (const en of items) await walk(en, '');
  return out;
}
const rel = f => f.relPath || f.webkitRelativePath || f.name;

async function handleFiles(files){
  const cases = files.filter(f => /\.ipcase$/i.test(f.name)), stls = files.filter(f => /\.stl$/i.test(f.name)), rest = files.filter(f => !/\.(ipcase|stl)$/i.test(f.name));
  if (cases.length) {
    busy('Opening the case file', cases[0].name);
    try { let last; for (const f of cases) last = await IO.importPackage(f); IO.askPersist(); location.hash = last.id; } catch (e) { busyFail('Could not open the case file', e); }
    return;
  }
  if (!rest.length) { if (stls.length) toast('Open a CBCT first: drop the STL together with the scan, or onto an open case.', 4000); return; }
  if (SERVER && SERVER.ai) { chooseRoute(rest, stls); return; }
  openByHand(rest, stls);
}
function chooseRoute(scan, stls){
  const s = $('#importS'); s.classList.add('on');
  $('#importWhat').textContent = `${scan.length} scan file${scan.length === 1 ? '' : 's'}${stls.length ? ` and ${stls.length} intraoral scan${stls.length === 1 ? '' : 's'}` : ''}.`;
  $('#closeI').onclick = () => s.classList.remove('on');
  $('#impHand').onclick = () => { s.classList.remove('on'); openByHand(scan, stls); };
  $('#impAuto').onclick = () => { s.classList.remove('on'); planOnServer(scan, stls); };
}
async function openByHand(scan, stls){
  busy('Reading the scan', 'In this browser; nothing is uploaded', 0);
  try {
    const src = await readVolumeFiles(scan, (t, f) => busy('Reading the scan', t, f));
    const [nx, ny, nz] = src.dims;
    for (const s of stls) { try { parseStl(await s.arrayBuffer()); } catch (e) { throw new Error(`${s.name}: ${e.message}`); } }
    const rec = await createScanCase(src, stls.map(file => ({file})), DEF, (t, f) => busy(`Reading the scan (${nx} × ${ny} × ${nz} voxels)`, t, f));
    if (src.notes && src.notes.length) toast(src.notes.join(' '), 5000);
    IO.askPersist(); location.hash = rec.id;
  } catch (e) { console.error(e); busyFail('Could not open the scan', e); }
}

// ---------------- automatic planning by the planner on this computer (tools/web_planner.py)
async function planOnServer(scan, stls){
  busy('Sending the scan to the planner on this computer', '', 0);
  try {
    const run = await (await fetch('api/runs', {method: 'POST'})).json(), all = scan.concat(stls);
    let i = 0; for (const f of all) { i++; if (i % 10 === 0 || i === all.length) busy('Handing the files to the planner on this computer', `${i} of ${all.length}`, i / all.length * .1);
      const r = await fetch(`api/runs/${run.id}/files/${encodeURIComponent(rel(f))}`, {method: 'PUT', body: f}); if (!r.ok) throw new Error(await r.text()); }
    const st = await fetch(`api/runs/${run.id}/start`, {method: 'POST'}); if (!st.ok) throw new Error(await st.text());
    for (;;) { await new Promise(r => setTimeout(r, 1500)); const s = await (await fetch(`api/runs/${run.id}`, {cache: 'no-store'})).json();
      busy('Planning automatically on this computer', s.step || '', .1 + .85 * (s.fraction || 0));
      if (s.state === 'failed') throw new Error(s.message || 'The planner stopped.');
      if (s.state === 'done') { if (!s.cases || !s.cases.length) throw new Error(s.message || 'The planner found no implant sites in this scan. Open it by hand to place implants yourself.');
        let last; for (const c of s.cases) { const b = await (await fetch(`api/runs/${run.id}/${encodeURIComponent(c)}`)).blob(); last = await IO.importPackage(new File([b], c)); }
        IO.askPersist(); location.hash = last.id; return; } }
  } catch (e) { busyFail('Automatic planning did not finish', e); }
}
