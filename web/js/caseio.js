// Case files and the case library. Everything stays in this browser: nothing is uploaded.
//
// A case is one record in IndexedDB ("cases") plus its data in "blobs":
//   record = {id, name, kind: 'planner' | 'scan', jaw, created, updated, header, state, bytes}
//   header = the planner's case description (see ImplantPlannerLib/webcase.py), blob table included
//   state  = everything the dentist changed: implant positions and sizes, added or removed implants,
//            arch line and canal tracing (scan cases), notes, contrast
// Blobs are stored as Blob objects (on disk, not in memory). A planner case file is stored whole and
// read in slices, so opening a 30 MB case costs 30 MB of disk once.

export const MAGIC = 'IPCASE01';
const DB_NAME = 'implant-planner', DB_VER = 1;
let dbp = null;

function db(){
  if (dbp) return dbp;
  dbp = new Promise((res, rej) => {
    let r; try { r = indexedDB.open(DB_NAME, DB_VER); } catch (e) { rej(e); return; }
    r.onupgradeneeded = () => { const d = r.result; if (!d.objectStoreNames.contains('cases')) d.createObjectStore('cases', {keyPath: 'id'}); if (!d.objectStoreNames.contains('blobs')) d.createObjectStore('blobs'); };
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error || new Error('storage refused'));
    r.onblocked = () => rej(new Error('storage is busy in another tab'));
  });
  dbp.catch(() => { dbp = null; });
  return dbp;
}
function tx(stores, mode, fn){
  return db().then(d => new Promise((res, rej) => { const t = d.transaction(stores, mode); let out; Promise.resolve(fn(t)).then(v => { out = v; }); t.oncomplete = () => res(out); t.onerror = () => rej(t.error); t.onabort = () => rej(t.error || new Error('storage write aborted (disk full?)')); }));
}
const req = r => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

export async function storageOK(){ try { await db(); return true; } catch (e) { return false; } }
export async function storageInfo(){
  const out = {persisted: false, usage: 0, quota: 0};
  try { if (navigator.storage && navigator.storage.persisted) out.persisted = await navigator.storage.persisted(); } catch (e) {}
  try { if (navigator.storage && navigator.storage.estimate) Object.assign(out, await navigator.storage.estimate()); } catch (e) {}
  return out;
}
// Ask the browser not to clear these cases when the disk fills up.
export async function askPersist(){ try { if (navigator.storage && navigator.storage.persist) return await navigator.storage.persist(); } catch (e) {} return false; }

export const listCases = () => tx(['cases'], 'readonly', t => req(t.objectStore('cases').getAll())).then(a => a.map(({header, ...r}) => r).sort((a, b) => (b.updated || 0) - (a.updated || 0)));
export const getCase = id => tx(['cases'], 'readonly', t => req(t.objectStore('cases').get(id)));
export function putCase(rec){ rec.updated = Date.now(); return tx(['cases'], 'readwrite', t => { t.objectStore('cases').put(rec); }); }
export function saveState(id, state, summary){
  return tx(['cases'], 'readwrite', async t => { const s = t.objectStore('cases'), r = await req(s.get(id)); if (!r) return; r.state = state; if (summary) r.summary = summary; r.updated = Date.now(); s.put(r); });
}
export function putBlobs(id, map){ return tx(['blobs'], 'readwrite', t => { const s = t.objectStore('blobs'); for (const [k, b] of Object.entries(map)) s.put(b, id + '/' + k); }); }
export const getBlob = (id, k) => tx(['blobs'], 'readonly', t => req(t.objectStore('blobs').get(id + '/' + k)));
export function deleteCase(id){
  return tx(['cases', 'blobs'], 'readwrite', t => { t.objectStore('cases').delete(id); t.objectStore('blobs').delete(IDBKeyRange.bound(id + '/', id + '/￿')); });
}
export const newId = () => 'c' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

// ---------------- the .ipcase container (written by ImplantPlannerLib/webcase.py and by exportBackup below)
export async function readHeader(file){
  const head = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  if (String.fromCharCode(...head.subarray(0, 8)) !== MAGIC) throw new Error('This is not an implant planner case file (.ipcase).');
  const n = new DataView(head.buffer).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(await file.slice(12, 12 + n).arrayBuffer()));
  if (header.format !== 'implant-planner/web-case') throw new Error('Unknown case format: ' + header.format);
  if (header.version > 1) throw new Error('This case file is from a newer planner. Update the browser planner.');
  header._base = 12 + n;
  return header;
}
export async function inflate(blob, encoding, onp){
  if (encoding !== 'zlib') return new Uint8Array(await blob.arrayBuffer());
  if (typeof DecompressionStream === 'undefined') throw new Error('this browser is too old to read the scan (it needs Safari 16.4, Chrome 80, Firefox 113 or newer)');
  const rd = blob.stream().pipeThrough(new DecompressionStream('deflate')).getReader(), parts = []; let got = 0;
  for (;;) { const {done, value} = await rd.read(); if (done) break; parts.push(value); got += value.length; if (onp) onp(got); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out;
}
export async function deflate(u8){
  const s = new Blob([u8]).stream().pipeThrough(new CompressionStream('deflate'));
  return new Blob([await new Response(s).arrayBuffer()]);
}
// Undo webcase.code16: x-differences, low-byte plane then high-byte plane.
export function decode16(b, o, nx, n){ const out = new Int16Array(n); for (let i = 0; i < n; i += nx) { let acc = 0; for (let x = 0; x < nx; x++) { acc = (acc + (b[o + i + x] | (b[o + n + i + x] << 8))) & 0xFFFF; out[i + x] = acc; } } return out; }
export function encode16(v, nx){ const n = v.length, out = new Uint8Array(2 * n); for (let i = 0; i < n; i += nx) { let prev = 0; for (let x = 0; x < nx; x++) { const d = (v[i + x] - prev) & 0xFFFF; prev = v[i + x]; out[i + x] = d & 255; out[n + i + x] = d >> 8; } } return out; }

// Store a case file in the library. Returns the new record.
export async function importPackage(file){
  const header = await readHeader(file), id = newId();
  const st = header.state || null; delete header.state;
  const rec = {id, name: header.name || file.name.replace(/\.ipcase$/i, ''), kind: header.kind || 'planner', jaw: header.jaw, created: Date.now(),
    header, state: st, bytes: file.size, source: file.name};
  await putBlobs(id, {pkg: file instanceof Blob ? file : new Blob([file])});
  await putCase(rec);
  return rec;
}

// A reader for one case's blobs, whichever way they are stored.
export function blobReader(rec){
  const H = rec.header; let pkg = null;
  return async (name, onp) => {
    const b = H.blobs && H.blobs[name]; if (!b) return null;
    if (b.store) { const blob = await getBlob(rec.id, b.store); if (!blob) throw new Error('missing data: ' + name); return inflate(blob, b.encoding, onp); }
    pkg = pkg || await getBlob(rec.id, 'pkg'); if (!pkg) throw new Error('missing case file data');
    return inflate(pkg.slice(H._base + b.offset, H._base + b.offset + b.length), b.encoding, onp);
  };
}

// The whole case as one .ipcase file (scan data + every adjustment), to keep or move to another computer.
export async function exportBackup(rec){
  const H = JSON.parse(JSON.stringify(rec.header)); delete H._base;
  const rd = blobReader(rec), names = Object.keys(H.blobs || {}).sort(), parts = []; let off = 0; const table = {};
  for (const n of names) { const raw = await rd(n), z = await deflate(raw); table[n] = {offset: off, length: z.size, raw_length: raw.length, encoding: 'zlib'}; parts.push(z); off += z.size; }
  H.blobs = table; H.state = rec.state || null; H.name = rec.name;
  const hb = new TextEncoder().encode(JSON.stringify(H)), pre = new Uint8Array(12);
  pre.set([...MAGIC].map(c => c.charCodeAt(0))); new DataView(pre.buffer).setUint32(8, hb.length, true);
  return new Blob([pre, hb, ...parts], {type: 'application/octet-stream'});
}

// ---------------- saving a file to the computer
let dl = null;
export async function saveFile(name, blob){
  // Inside claude.ai the page cannot start a download itself; the host's downloads capability can.
  if (window.claude && window.claude.use) { try { dl = dl || await window.claude.use('downloads'); } catch (e) { dl = null; }
    if (dl) { await dl.save({filename: name, data: blob}); return; } }
  const a = document.createElement('a'), u = URL.createObjectURL(blob); a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 60000);
}
