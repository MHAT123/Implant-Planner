// A case made in the browser straight from a CBCT, with no segmentation.
//
// What is stored (all in this browser's IndexedDB):
//   vol_lo        the whole scan at 1/f resolution (f = 2..4, the smallest that fits the graphics card)
//   chunk/NNNN    the scanner's own voxels, 8 slices per chunk (lossless), so the full-detail region can be cut again
//   vol_hi        the full-detail region: the whole scan when it is small, otherwise blocks that follow the arch
//   stl/N         intraoral scans as dropped
import {putBlobs, putCase, newId, encode16, decode16, deflate, inflate, getBlob} from './caseio.js';

export const CHUNK = 8;
const LO_BUDGET = 40e6, HI_BUDGET = 48e6, MAX_TEX = 2048;

function pct(hist, lo, total, q){ let acc = 0; const want = total * q / 100; for (let i = 0; i < hist.length; i++) { acc += hist[i]; if (acc >= want) return i + lo; } return hist.length - 1 + lo; }
// Contrast landmarks from the grey-value histogram (scanner units; tuned on two public dental CBCTs)
export function greyFromHist(hist, lo, total){
  let above = 0; const p40 = pct(hist, lo, total, 40); for (let i = p40 - lo + 1; i < hist.length; i++) above += hist[i];
  let acc = 0, soft = p40; for (let i = p40 - lo + 1; i < hist.length; i++) { acc += hist[i]; if (acc >= above / 2) { soft = i + lo; break; } }
  const g = {air: pct(hist, lo, total, 2), soft, bone: pct(hist, lo, total, 97.5), cortex: pct(hist, lo, total, 99.5), teeth: pct(hist, lo, total, 99.2), enamel: pct(hist, lo, total, 99.97)};
  if (g.bone <= g.soft) g.bone = g.soft + 400; if (g.cortex <= g.bone) g.cortex = g.bone + 300; if (g.enamel <= g.cortex) g.enamel = g.cortex + 800;
  return g;
}

export async function createScanCase(src, stls, defaults, onp){
  const id = newId(), [nx, ny, nz] = src.dims, n = nx * ny;
  let f = 2; while (Math.ceil(nx / f) * Math.ceil(ny / f) * Math.ceil(nz / f) > LO_BUDGET || Math.max(nx, ny, nz) / f > MAX_TEX) f++;
  const bx = Math.floor(nx / f) * f, by = Math.floor(ny / f) * f, bz = Math.floor(nz / f) * f, lx = bx / f, ly = by / f, lz = bz / f;
  const whole = bx * by * bz <= HI_BUDGET && Math.max(bx, by, bz) <= MAX_TEX;
  const lo = new Int16Array(lx * ly * lz), acc = new Float64Array(lx * ly), hi = whole ? new Int16Array(bx * by * bz) : null;
  const HLO = -4096, hist = new Float64Array(65536); let chunkBuf = new Int16Array(CHUNK * n), inChunk = 0, nChunks = 0, clipped = 0, total = 0;
  const flush = async () => { if (!inChunk) return; const v = chunkBuf.subarray(0, inChunk * n); await putBlobs(id, {['chunk/' + String(nChunks).padStart(4, '0')]: await deflate(encode16(v, nx))}); nChunks++; inChunk = 0; };
  for await (const {k, data} of src.slices()) {
    if (onp && k % 4 === 0) onp(`Reading slice ${k + 1} of ${nz}`, .3 + .6 * k / nz);
    const s16 = chunkBuf.subarray(inChunk * n, (inChunk + 1) * n);
    for (let i = 0; i < n; i++) { let v = data[i]; if (v < -32768) { v = -32768; clipped++; } else if (v > 32767) { v = 32767; clipped++; } s16[i] = v; }
    inChunk++; if (inChunk === CHUNK) await flush();
    if (k >= bz) continue;
    if (hi) hi.set(bx === nx && by === ny ? s16 : rowsOf(s16, nx, bx, by), k * bx * by);
    for (let y = 0; y < by; y++) { const ly0 = (y / f | 0) * lx; for (let x = 0; x < bx; x++) acc[ly0 + (x / f | 0)] += s16[y * nx + x]; }
    for (let y = 0; y < by; y += 3) for (let x = 0; x < bx; x += 3) { const v = s16[y * nx + x]; hist[Math.max(0, Math.min(65535, v - HLO))]++; total++; }
    if ((k + 1) % f === 0) { const z = (k + 1) / f - 1, d = f * f * f; for (let i = 0; i < acc.length; i++) { lo[z * lx * ly + i] = Math.round(acc[i] / d); acc[i] = 0; } }
  }
  await flush();
  if (onp) onp('Saving', .92);
  const grey = greyFromHist(hist, HLO, total);
  const blobs = {vol_lo: {store: 'vol_lo', encoding: 'zlib'}}, store = {vol_lo: await deflate(encode16(lo, lx))};
  const vol = {dims: [bx, by, bz], origin: src.origin, matrix: src.matrix, crop_ijk: [0, 0, 0], bricks: [], atlas: [1, 1, 1], hi_voxels: 0, lo_factor: f};
  if (hi) { vol.bricks = [{offset: [0, 0, 0], dims: [bx, by, bz], at: [0, 0, 0], byte: 0}]; vol.atlas = [bx, by, bz]; vol.hi_layout = 'atlas'; vol.hi_voxels = bx * by * bz; blobs.vol_hi = {store: 'vol_hi', encoding: 'zlib'}; store.vol_hi = await deflate(encode16(hi, bx)); }
  const scans = [];
  for (const [i, s] of (stls || []).entries()) { store['stl/' + i] = s.file; blobs['stl' + i] = {store: 'stl/' + i, encoding: 'raw'}; scans.push({stl: 'stl' + i, name: s.file.name.replace(/\.stl$/i, ''), aligned: false}); }
  await putBlobs(id, store);
  const header = {format: 'implant-planner/web-case', version: 1, kind: 'scan', jaw: null, name: src.name || 'CBCT', source: (src.notes || []).join(' '),
    spacing: src.spacing, scan_dims: src.dims, vol, full: {origin: src.origin, matrix: src.matrix}, canal: null, grey, arch: null,
    fields: {q: 1000, bias: .5, sites: {}, cyl_fraction: defaults.cyl_fraction, sample_step: defaults.sample_step, crest_skip: defaults.crest_skip},
    library: defaults.library, limits: defaults.limits, margins: defaults.margins, meshes: {scale: 20, items: {}}, scans,
    plan: {format: 'implant-planner/guide-plan', version: 1, frame: 'LPS', units: 'mm', implants: []}, report: '', guide_report: '', sites_report: '',
    chunks: {n: nChunks, depth: CHUNK, nx, ny, nz}, clipped, blobs};
  const rec = {id, name: header.name, kind: 'scan', jaw: null, created: Date.now(), header, state: null, bytes: 0};
  await putCase(rec);
  return rec;
}
function rowsOf(s16, nx, bx, by){ const out = new Int16Array(bx * by); for (let y = 0; y < by; y++) out.set(s16.subarray(y * nx, y * nx + bx), y * bx); return out; }

// Full-detail blocks along the arch: the arch split into 4 runs, each run's box widened by `side` mm
// in the plane and `below`/`above` mm along the up direction (from the arch line).
export function archBricks(H, P, up, jaw){
  const V = H.vol, M = V.matrix, A = inv3(M), t = mv(A, V.origin).map(x => -x), d = V.dims, toI = p => add(mv(A, p), t);
  const below = jaw === 'upper' ? 12 : 34, above = jaw === 'upper' ? 34 : 12, side = 9, runs = 4, n = P.length;
  const boxes = [];
  for (let r = 0; r < runs; r++) {
    const a = Math.floor(r * (n - 1) / runs), b = Math.ceil((r + 1) * (n - 1) / runs); let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = a; i <= b; i++) for (const dz of [-below, above]) for (const dx of [-side, side]) for (const dy of [-side, side]) {
      const q = toI(add(add(P[i], mul(up, dz)), [dx, dy, 0])); lo = lo.map((v, c) => Math.min(v, q[c])); hi = hi.map((v, c) => Math.max(v, q[c])); }
    const o = lo.map((v, c) => Math.max(0, Math.floor(v))), e = hi.map((v, c) => Math.min(d[c], Math.ceil(v) + 1));
    if (e.every((v, c) => v - o[c] > 4)) boxes.push({offset: o, dims: e.map((v, c) => v - o[c])});
  }
  // merge into one box when that costs little more, and shrink evenly when over budget
  const vox = bs => bs.reduce((s, b) => s + b.dims[0] * b.dims[1] * b.dims[2], 0);
  let out = boxes;
  const u = {offset: [0, 1, 2].map(c => Math.min(...boxes.map(b => b.offset[c])))}; u.dims = [0, 1, 2].map(c => Math.max(...boxes.map(b => b.offset[c] + b.dims[c])) - u.offset[c]);
  if (vox([u]) < vox(boxes) * 1.25) out = [u];
  return {bricks: out, voxels: vox(out), budget: HI_BUDGET};
}
const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], mul = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const mv = (m, v) => [m[0][0]*v[0]+m[0][1]*v[1]+m[0][2]*v[2], m[1][0]*v[0]+m[1][1]*v[1]+m[1][2]*v[2], m[2][0]*v[0]+m[2][1]*v[1]+m[2][2]*v[2]];
export function inv3(m){ const [a,b,c] = m[0], [d,e,f] = m[1], [g,h,i] = m[2], A = e*i-f*h, B = -(d*i-f*g), C = d*h-e*g, det = a*A + b*B + c*C;
  return [[A/det, (c*h-b*i)/det, (b*f-c*e)/det], [B/det, (a*i-c*g)/det, (c*d-a*f)/det], [C/det, (b*g-a*h)/det, (a*e-b*d)/det]]; }

// Cut the full-detail blocks out of the stored chunks; returns {atlas, bricks, data: Int16Array}
export async function cutBricks(rec, bricks, onp){
  const H = rec.header, C = H.chunks, nx = C.nx, ny = C.ny, n = nx * ny;
  // shelf-pack the blocks side by side in x
  let x = 0; const atlas = [0, 0, 0];
  for (const b of bricks) { b.at = [x, 0, 0]; x += b.dims[0]; atlas[1] = Math.max(atlas[1], b.dims[1]); atlas[2] = Math.max(atlas[2], b.dims[2]); }
  atlas[0] = x; if (Math.max(...atlas) > MAX_TEX) { // stack instead
    let y = 0; atlas[0] = 0; for (const b of bricks) { b.at = [0, y, 0]; y += b.dims[1]; atlas[0] = Math.max(atlas[0], b.dims[0]); } atlas[1] = y; }
  const data = new Int16Array(atlas[0] * atlas[1] * atlas[2]);
  const k0 = Math.min(...bricks.map(b => b.offset[2])), k1 = Math.max(...bricks.map(b => b.offset[2] + b.dims[2]));
  for (let c = Math.floor(k0 / C.depth); c * C.depth < k1; c++) {
    if (onp) onp(`Loading full detail ${Math.round((c * C.depth - k0) / (k1 - k0) * 100)}%`, (c * C.depth - k0) / (k1 - k0));
    const blob = await getBlob(rec.id, 'chunk/' + String(c).padStart(4, '0')), raw = await inflate(blob, 'zlib'), m = raw.length / 2 / n, v = decode16(raw, 0, nx, m * n);
    for (let s = 0; s < m; s++) { const k = c * C.depth + s;
      for (const b of bricks) { const z = k - b.offset[2]; if (z < 0 || z >= b.dims[2]) continue;
        for (let y = 0; y < b.dims[1]; y++) { const src = s * n + (y + b.offset[1]) * nx + b.offset[0]; data.set(v.subarray(src, src + b.dims[0]), ((z + b.at[2]) * atlas[1] + y + b.at[1]) * atlas[0] + b.at[0]); } } }
  }
  return {atlas, bricks, data};
}

// Store new full-detail blocks for a scan case (after the arch is drawn)
export async function saveBricks(rec, cut){
  const V = rec.header.vol; V.bricks = cut.bricks.map(b => ({offset: b.offset, dims: b.dims, at: b.at, byte: 0})); V.atlas = cut.atlas; V.hi_layout = 'atlas'; V.hi_voxels = cut.bricks.reduce((s, b) => s + b.dims[0] * b.dims[1] * b.dims[2], 0);
  await putBlobs(rec.id, {vol_hi: await deflate(encode16(cut.data, cut.atlas[0]))});
  rec.header.blobs.vol_hi = {store: 'vol_hi', encoding: 'zlib'};
  await putCase(rec);
}
