// Read a CBCT (DICOM files, NIfTI, NRRD) and intraoral scans (STL) in the browser. Nothing leaves the computer.
//
// Every reader gives a "volume source":
//   {dims: [nx, ny, nz], origin: LPS mm of voxel (0,0,0), matrix: 3x3 rows (lps = origin + M ijk),
//    spacing: [sx, sy, sz], name, notes: [], slices(): async iterator of {k, data: Int16Array(nx*ny)}}
// Voxel values are the scanner's own (after DICOM rescale), stored as 16-bit integers.

const td = new TextDecoder('latin1');
const enc = t => new TextEncoder().encode(t);

// ---------------------------------------------------------------- DICOM
const TS = {
  '1.2.840.10008.1.2': {little: true, explicit: false},
  '1.2.840.10008.1.2.1': {little: true, explicit: true},
  '1.2.840.10008.1.2.1.99': {little: true, explicit: true, deflated: true},
  '1.2.840.10008.1.2.2': {little: false, explicit: true},
};
const COMPRESSED = {'1.2.840.10008.1.2.4.50': 'JPEG baseline', '1.2.840.10008.1.2.4.51': 'JPEG extended', '1.2.840.10008.1.2.4.57': 'JPEG lossless',
  '1.2.840.10008.1.2.4.70': 'JPEG lossless', '1.2.840.10008.1.2.4.80': 'JPEG-LS', '1.2.840.10008.1.2.4.81': 'JPEG-LS', '1.2.840.10008.1.2.4.90': 'JPEG 2000',
  '1.2.840.10008.1.2.4.91': 'JPEG 2000', '1.2.840.10008.1.2.5': 'RLE'};
const LONG_VR = new Set(['OB', 'OD', 'OF', 'OL', 'OV', 'OW', 'SQ', 'SV', 'UC', 'UN', 'UR', 'UT', 'UV']);
const tagKey = (g, e) => ((g << 16) | e) >>> 0;
const T = {
  modality: tagKey(0x0008, 0x0060), sopClass: tagKey(0x0008, 0x0016), series: tagKey(0x0020, 0x000E), seriesDesc: tagKey(0x0008, 0x103E), study: tagKey(0x0020, 0x000D),
  ipp: tagKey(0x0020, 0x0032), iop: tagKey(0x0020, 0x0037), inst: tagKey(0x0020, 0x0013), rows: tagKey(0x0028, 0x0010), cols: tagKey(0x0028, 0x0011),
  ps: tagKey(0x0028, 0x0030), ba: tagKey(0x0028, 0x0100), bs: tagKey(0x0028, 0x0101), pr: tagKey(0x0028, 0x0103), spp: tagKey(0x0028, 0x0002),
  slope: tagKey(0x0028, 0x1053), inter: tagKey(0x0028, 0x1052), frames: tagKey(0x0028, 0x0008), thick: tagKey(0x0018, 0x0050), sbs: tagKey(0x0018, 0x0088),
  pixel: tagKey(0x7FE0, 0x0010), ts: tagKey(0x0002, 0x0010), patient: tagKey(0x0010, 0x0010), date: tagKey(0x0008, 0x0020),
  perFrame: tagKey(0x5200, 0x9230), item: tagKey(0xFFFE, 0xE000), itemEnd: tagKey(0xFFFE, 0xE00D), seqEnd: tagKey(0xFFFE, 0xE0DD),
};
const STR_TAGS = new Set([T.modality, T.sopClass, T.series, T.seriesDesc, T.study, T.ipp, T.iop, T.inst, T.ps, T.slope, T.inter, T.frames, T.thick, T.sbs, T.ts, T.patient, T.date]);
const US_TAGS = new Set([T.rows, T.cols, T.ba, T.bs, T.pr, T.spp]);

async function inflateRaw(u8){ return new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer()); }

// Parse one DICOM file into the few facts we need. Returns null for files that are not DICOM.
export async function parseDicom(buf, name){
  let u = new Uint8Array(buf), p = 0;
  const hasPreamble = u.length > 132 && td.decode(u.subarray(128, 132)) === 'DICM';
  if (hasPreamble) p = 132;
  else if (!(u[0] === 8 && u[1] === 0) && !(u[0] === 2 && u[1] === 0)) return null;
  const out = {name, framePos: []};
  let dv = new DataView(u.buffer, u.byteOffset, u.byteLength), little = true, explicit = true;
  const str = (o, n) => td.decode(u.subarray(o, Math.min(o + n, u.length))).replace(/[\0 ]+$/, '').trim();
  function head(){
    if (p + 8 > u.length) return null;
    const g = dv.getUint16(p, little), e = dv.getUint16(p + 2, little), key = tagKey(g, e);
    if (g === 0xFFFE) { const len = dv.getUint32(p + 4, little); p += 8; return {key, vr: '', len}; }
    const ex = g === 2 ? true : explicit, lt = g === 2 ? true : little;
    if (ex) { const vr = String.fromCharCode(u[p + 4], u[p + 5]);
      if (LONG_VR.has(vr)) { const len = dv.getUint32(p + 8, lt); p += 12; return {key, vr, len}; }
      if (/^[A-Z]{2}$/.test(vr)) { const len = dv.getUint16(p + 6, lt); p += 8; return {key, vr, len}; } }
    const len = dv.getUint32(p + 4, lt); p += 8; return {key, vr: '', len};
  }
  const UNDEF = 0xFFFFFFFF;
  // returns 'pixel' when the top-level pixel data is reached
  function dataset(end, depth, perFrame){
    while (p < end) {
      const h = head(); if (!h) return;
      if (h.key === T.itemEnd) return;
      if (h.key === T.pixel && depth === 0) { out.pixelOffset = p; out.pixelLength = h.len; out.encapsulated = h.len === UNDEF; return 'pixel'; }
      if (h.vr === 'SQ' || (h.len === UNDEF && h.key !== T.pixel)) { sequence(h.len, depth, perFrame || h.key === T.perFrame); continue; }
      if (h.len === UNDEF) return; // encapsulated pixel data inside a sequence: give up on the rest
      if (STR_TAGS.has(h.key)) { const v = str(p, h.len); if (h.key === T.ipp && perFrame) out.framePos.push(v); else if (!(h.key in out)) out[h.key] = v; }
      else if (US_TAGS.has(h.key) && h.len >= 2 && !(h.key in out)) out[h.key] = dv.getUint16(p, little);
      p += h.len;
    }
  }
  function sequence(len, depth, perFrame){
    const end = len === UNDEF ? u.length : p + len;
    while (p < end) {
      const h = head(); if (!h || h.key === T.seqEnd) break;
      if (h.key !== T.item) { p = end; break; }
      if (h.len === UNDEF) dataset(u.length, depth + 1, perFrame);
      else { const ie = p + h.len; dataset(ie, depth + 1, perFrame); p = ie; }
    }
    if (len !== UNDEF) p = end;
  }
  // file meta (group 0002, explicit little endian), then the data set in its own transfer syntax
  while (p + 8 <= u.length && dv.getUint16(p, true) === 2) { const h = head(); if (STR_TAGS.has(h.key)) out[h.key] = str(p, h.len); p += h.len; }
  const ts = out[T.ts] || '1.2.840.10008.1.2';
  if (COMPRESSED[ts]) out.compressed = COMPRESSED[ts];
  const t = TS[ts] || (COMPRESSED[ts] ? {little: true, explicit: true} : null);
  if (!t) throw new Error(`${name}: DICOM transfer syntax ${ts} is not supported`);
  little = t.little; explicit = t.explicit;
  if (t.deflated) { const rest = await inflateRaw(u.subarray(p)); const nu = new Uint8Array(p + rest.length); nu.set(u.subarray(0, p)); nu.set(rest, p); u = nu; dv = new DataView(u.buffer); }
  dataset(u.length, 0, false);
  out.little = little; out.u = u;
  return out;
}

function nums(s){ return String(s || '').split('\\').map(Number).filter(x => isFinite(x)); }
const vsub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]], vdot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const vcross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]], vnorm = a => Math.hypot(a[0], a[1], a[2]);

function pixels(d, frame, n){
  // -> Float64-free int conversion to Int16 with rescale; returns Int32Array of rescaled values
  const ba = d[T.ba] || 16, pr = d[T.pr] || 0, slope = d[T.slope] !== undefined ? +d[T.slope] || 1 : 1, inter = d[T.inter] !== undefined ? +d[T.inter] || 0 : 0;
  const bytes = ba / 8, o = d.pixelOffset + frame * n * bytes, dv = new DataView(d.u.buffer, d.u.byteOffset), out = new Int32Array(n);
  if (o + n * bytes > d.u.byteLength) throw new Error(`${d.name}: pixel data is shorter than the image size`);
  if (ba === 16) { for (let i = 0; i < n; i++) out[i] = Math.round((pr ? dv.getInt16(o + 2*i, d.little) : dv.getUint16(o + 2*i, d.little)) * slope + inter); }
  else if (ba === 8) { for (let i = 0; i < n; i++) out[i] = Math.round((pr ? dv.getInt8(o + i) : dv.getUint8(o + i)) * slope + inter); }
  else if (ba === 32) { for (let i = 0; i < n; i++) out[i] = Math.round((pr ? dv.getInt32(o + 4*i, d.little) : dv.getUint32(o + 4*i, d.little)) * slope + inter); }
  else throw new Error(`${d.name}: ${ba}-bit pixels are not supported`);
  return out;
}

// files: File[] (any mix; non-DICOM files are skipped). Picks the largest CT-like series.
export async function readDicom(files, onp){
  const series = new Map(), notes = []; let seen = 0, skipped = 0;
  for (const f of files) {
    seen++; if (onp && seen % 20 === 0) onp(`Reading DICOM headers ${seen} of ${files.length}`, seen / files.length * .3);
    if (f.size < 256) { skipped++; continue; }
    let d; try { d = await parseDicom(await f.slice(0, Math.min(f.size, 64 * 1024)).arrayBuffer(), f.name); } catch (e) { skipped++; continue; }
    if (!d || !d[T.rows] || !d[T.cols]) { skipped++; continue; }
    if (d.pixelOffset === undefined && f.size > 64 * 1024) { try { d = await parseDicom(await f.arrayBuffer(), f.name); } catch (e) { skipped++; continue; } }
    const uid = d[T.series] || 'series', s = series.get(uid) || {uid, files: [], desc: d[T.seriesDesc] || '', modality: d[T.modality] || ''};
    s.files.push({f, d: Object.fromEntries(Object.entries(d).filter(([k]) => k !== 'u'))}); series.set(uid, s);
  }
  if (!series.size) throw new Error('No DICOM images found. Pick the folder with the CBCT export (the files may have no extension).');
  const nvox = s => s.files.reduce((a, x) => a + (+x.d[T.frames] || 1), 0) * s.files[0].d[T.rows] * s.files[0].d[T.cols];
  const all = [...series.values()].sort((a, b) => nvox(b) - nvox(a));
  const S = all[0];
  if (all.length > 1) notes.push(`${all.length} image series found; using the largest (${S.desc || S.modality || S.uid}, ${S.files.length} files).`);
  const d0 = S.files[0].d;
  if (d0.compressed) throw new Error(`This DICOM export is compressed (${d0.compressed}). The browser reads uncompressed DICOM only: export again without compression, or use the desktop planner, which reads every DICOM type.`);
  if ((d0[T.spp] || 1) !== 1) throw new Error('Colour DICOM images are not a CBCT.');
  const rows = d0[T.rows], cols = d0[T.cols], iop = nums(d0[T.iop]), ps = nums(d0[T.ps]);
  if (iop.length !== 6) throw new Error('The DICOM files have no image orientation (not a 3D scan).');
  if (ps.length !== 2) throw new Error('The DICOM files have no pixel spacing.');
  const rdir = iop.slice(0, 3), cdir = iop.slice(3, 6), nrm = vcross(rdir, cdir);
  // slices: one per file, or several frames in one file (enhanced multi-frame)
  const sl = [];
  for (const x of S.files) {
    const nf = +x.d[T.frames] || 1;
    if (nf > 1) { const fp = x.d.framePos.map(nums); if (fp.length !== nf) throw new Error('A multi-frame DICOM file without a position for every frame is not supported. Use the desktop planner.');
      fp.forEach((pos, i) => sl.push({x, frame: i, pos, z: vdot(pos, nrm)})); }
    else { const pos = nums(x.d[T.ipp]); if (pos.length !== 3) throw new Error(`${x.f.name}: no image position.`); sl.push({x, frame: 0, pos, z: vdot(pos, nrm)}); }
  }
  sl.sort((a, b) => a.z - b.z || (+a.x.d[T.inst] || 0) - (+b.x.d[T.inst] || 0));
  for (let i = 1; i < sl.length; i++) if (Math.abs(sl[i].z - sl[i-1].z) < 1e-4) throw new Error('Two DICOM images have the same position: the folder holds the same scan twice. Pick one export.');
  if (sl.length < 10) throw new Error(`Only ${sl.length} slices: this is not a CBCT volume.`);
  const gaps = sl.slice(1).map((s, i) => s.z - sl[i].z), dz = (sl[sl.length-1].z - sl[0].z) / (sl.length - 1);
  const worst = Math.max(...gaps.map(g => Math.abs(g - dz)));
  if (worst > Math.max(0.01, dz * 0.02)) throw new Error(`The slices are not evenly spaced (gaps from ${Math.min(...gaps).toFixed(3)} to ${Math.max(...gaps).toFixed(3)} mm). A slice may be missing. Use the desktop planner, which checks this in detail.`);
  const sx = ps[1], sy = ps[0], M = [0, 1, 2].map(r => [rdir[r] * sx, cdir[r] * sy, nrm[r] * dz]);
  const d0n = sl[0].x.d;
  if (d0n[T.patient]) notes.push('Patient: ' + d0n[T.patient].replace(/\^/g, ' ').trim());
  const n = rows * cols;
  return {dims: [cols, rows, sl.length], origin: sl[0].pos, matrix: M, spacing: [sx, sy, dz], notes,
    name: (d0n[T.patient] ? d0n[T.patient].replace(/\^+/g, ' ').trim() : 'CBCT') + (d0n[T.date] ? ' ' + d0n[T.date].replace(/(\d{4})(\d\d)(\d\d)/, '$1-$2-$3') : ''),
    async *slices(){
      let cache = null;
      for (let k = 0; k < sl.length; k++) {
        const s = sl[k];
        if (!cache || cache.f !== s.x.f) { const buf = await s.x.f.arrayBuffer(); cache = {f: s.x.f, d: await parseDicom(buf, s.x.f.name)}; }
        if (cache.d.encapsulated) throw new Error('Compressed DICOM pixel data is not supported in the browser.');
        yield {k, data: pixels(cache.d, s.frame, n)};
      }
    }};
}

// ---------------------------------------------------------------- NIfTI (.nii, .nii.gz) — RAS on disk, LPS here
async function streamOf(file){
  const gz = /\.gz$/i.test(file.name) || await file.slice(0, 2).arrayBuffer().then(b => { const u = new Uint8Array(b); return u[0] === 0x1f && u[1] === 0x8b; });
  return gz ? file.stream().pipeThrough(new DecompressionStream('gzip')) : file.stream();
}
// reads exact byte counts from a stream
function byteReader(stream){
  const rd = stream.getReader(); let buf = new Uint8Array(0), off = 0;
  return async function read(n){
    while (buf.length - off < n) { const {done, value} = await rd.read(); if (done) { if (buf.length - off < n) throw new Error('The file ended early: it is damaged or incomplete.'); break; }
      const nb = new Uint8Array(buf.length - off + value.length); nb.set(buf.subarray(off)); nb.set(value, buf.length - off); buf = nb; off = 0; }
    const out = buf.slice(off, off + n); off += n; return out;
  };
}
const DT = {2: ['u8', 1], 4: ['i16', 2], 8: ['i32', 4], 16: ['f32', 4], 64: ['f64', 8], 256: ['i8', 1], 512: ['u16', 2], 768: ['u32', 4]};
function conv(u8, type, little, n, slope, inter){
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength), out = new Int32Array(n);
  const g = {u8: i => dv.getUint8(i), i8: i => dv.getInt8(i), i16: i => dv.getInt16(2*i, little), u16: i => dv.getUint16(2*i, little), i32: i => dv.getInt32(4*i, little),
    u32: i => dv.getUint32(4*i, little), f32: i => dv.getFloat32(4*i, little), f64: i => dv.getFloat64(8*i, little)}[type];
  for (let i = 0; i < n; i++) out[i] = Math.round(g(i) * slope + inter);
  return out;
}
export async function readNifti(file){
  const read = byteReader(await streamOf(file)), h = await read(348);
  let dv = new DataView(h.buffer), little = true;
  if (dv.getInt32(0, true) !== 348) { if (dv.getInt32(0, false) === 348) little = false; else throw new Error('Not a NIfTI-1 file.'); }
  const dim = [0, 1, 2, 3, 4].map(i => dv.getInt16(40 + 2*i, little)), dt = dv.getInt16(70, little), pix = [0, 1, 2, 3].map(i => dv.getFloat32(76 + 4*i, little));
  const voxOff = Math.max(352, Math.round(dv.getFloat32(108, little))), slope0 = dv.getFloat32(112, little), inter0 = dv.getFloat32(116, little);
  const qcode = dv.getInt16(252, little), scode = dv.getInt16(254, little);
  if (dim[0] < 3 || (dim[0] > 3 && dv.getInt16(48, little) > 1)) throw new Error('This NIfTI file is not a single 3D volume.');
  if (!DT[dt]) throw new Error('NIfTI data type ' + dt + ' is not supported.');
  const [nx, ny, nz] = [dim[1], dim[2], dim[3]];
  let R; // RAS matrix rows, ijk -> mm
  let org;
  if (scode > 0) { R = [0, 1, 2].map(r => [0, 1, 2].map(c => dv.getFloat32(280 + 16*r + 4*c, little))); org = [0, 1, 2].map(r => dv.getFloat32(280 + 16*r + 12, little)); }
  else { const b = dv.getFloat32(256, little), c = dv.getFloat32(260, little), d = dv.getFloat32(264, little), a = Math.sqrt(Math.max(0, 1 - b*b - c*c - d*d)), qfac = pix[0] < 0 ? -1 : 1;
    const Q = [[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a+c*c-b*b-d*d, 2*(c*d-a*b)], [2*(b*d-a*c), 2*(c*d+a*b), a*a+d*d-c*c-b*b]];
    const s = [pix[1], pix[2], pix[3] * qfac]; R = Q.map(row => row.map((v, i) => v * s[i])); org = [dv.getFloat32(268, little), dv.getFloat32(272, little), dv.getFloat32(276, little)];
    if (qcode <= 0) { R = [[pix[1], 0, 0], [0, pix[2], 0], [0, 0, pix[3]]]; org = [0, 0, 0]; } }
  const M = [R[0].map(v => -v), R[1].map(v => -v), R[2].slice()], origin = [-org[0], -org[1], org[2]];
  const spacing = [0, 1, 2].map(c => Math.hypot(M[0][c], M[1][c], M[2][c]));
  const slope = slope0 && isFinite(slope0) ? slope0 : 1, inter = slope0 && isFinite(inter0) ? inter0 : 0;
  await read(voxOff - 348);
  const [type, bpv] = DT[dt], n = nx * ny;
  return {dims: [nx, ny, nz], origin, matrix: M, spacing, notes: [], name: file.name.replace(/\.nii(\.gz)?$/i, ''),
    async *slices(){ for (let k = 0; k < nz; k++) yield {k, data: conv(await read(n * bpv), type, little, n, slope, inter)}; }};
}

// ---------------------------------------------------------------- NRRD (attached data, raw or gzip)
export async function readNrrd(file){
  const head = new Uint8Array(await file.slice(0, Math.min(file.size, 65536)).arrayBuffer());
  let end = -1; for (let i = 0; i < head.length - 1; i++) { if (head[i] === 10 && head[i+1] === 10) { end = i + 2; break; } if (head[i] === 10 && head[i+1] === 13 && head[i+2] === 10) { end = i + 3; break; } }
  if (end < 0 || td.decode(head.subarray(0, 4)) !== 'NRRD') throw new Error('Not a NRRD file.');
  const F = {}; for (const line of td.decode(head.subarray(0, end)).split(/\r?\n/).slice(1)) { const m = line.match(/^([^:#]+):=?\s*(.*)$/); if (m) F[m[1].trim().toLowerCase()] = m[2].trim(); }
  if (F['data file'] || F.datafile) throw new Error('This NRRD keeps its data in a separate file (.nhdr). Save it as a single .nrrd file.');
  const sizes = F.sizes.split(/\s+/).map(Number); if (sizes.length !== 3) throw new Error('This NRRD file is not a single 3D volume.');
  const tmap = {'short': 'i16', 'int16': 'i16', 'signed short': 'i16', 'ushort': 'u16', 'unsigned short': 'u16', 'uint16': 'u16', 'uchar': 'u8', 'unsigned char': 'u8', 'uint8': 'u8',
    'char': 'i8', 'signed char': 'i8', 'int8': 'i8', 'int': 'i32', 'int32': 'i32', 'uint': 'u32', 'uint32': 'u32', 'float': 'f32', 'double': 'f64'};
  const type = tmap[(F.type || '').toLowerCase()]; if (!type) throw new Error('NRRD type ' + F.type + ' is not supported.');
  const bpv = {u8: 1, i8: 1, i16: 2, u16: 2, i32: 4, u32: 4, f32: 4, f64: 8}[type], little = (F.endian || 'little') === 'little';
  const space = (F.space || 'left-posterior-superior').toLowerCase(), flip = /right-anterior|^ras/.test(space) ? [-1, -1, 1] : [1, 1, 1];
  let dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  if (F['space directions']) dirs = (F['space directions'].match(/\(([^)]*)\)/g) || []).map(s => s.slice(1, -1).split(',').map(Number));
  else if (F.spacings) { const s = F.spacings.split(/\s+/).map(Number); dirs = [[s[0], 0, 0], [0, s[1], 0], [0, 0, s[2]]]; }
  const M = [0, 1, 2].map(r => [0, 1, 2].map(c => dirs[c][r] * flip[r]));
  const o = F['space origin'] ? F['space origin'].replace(/[()]/g, '').split(',').map(Number) : [0, 0, 0], origin = o.map((v, i) => v * flip[i]);
  const encd = (F.encoding || 'raw').toLowerCase(); if (!['raw', 'gzip', 'gz'].includes(encd)) throw new Error('NRRD encoding ' + encd + ' is not supported.');
  const body = file.slice(end), stream = encd === 'raw' ? body.stream() : body.stream().pipeThrough(new DecompressionStream('gzip'));
  const read = byteReader(stream), [nx, ny, nz] = sizes, n = nx * ny;
  return {dims: sizes, origin, matrix: M, spacing: [0, 1, 2].map(c => Math.hypot(M[0][c], M[1][c], M[2][c])), notes: [], name: file.name.replace(/\.nrrd$/i, ''),
    async *slices(){ for (let k = 0; k < nz; k++) yield {k, data: conv(await read(n * bpv), type, little, n, 1, 0)}; }};
}

export async function readVolumeFiles(files, onp){
  const vol = files.find(f => /\.(nii|nii\.gz|nrrd)$/i.test(f.name));
  if (vol) return /\.nrrd$/i.test(vol.name) ? readNrrd(vol) : readNifti(vol);
  return readDicom(files.filter(f => !/\.(stl|png|jpe?g|txt|xml|html?|pdf|json|ipcase|exe|dll|ini|inf|zip)$/i.test(f.name) && !/^\./.test(f.name)), onp);
}

// ---------------------------------------------------------------- STL -> Float32Array of triangle corners (LPS mm as written)
export function parseStl(buf){
  const u = new Uint8Array(buf), dv = new DataView(buf);
  if (u.length >= 84) { const n = dv.getUint32(80, true); if (84 + 50 * n === u.length) { const out = new Float32Array(n * 9); for (let i = 0; i < n; i++) for (let j = 0; j < 9; j++) out[i*9 + j] = dv.getFloat32(84 + 50*i + 12 + 4*j, true); return out; } }
  const txt = td.decode(u); if (!/^\s*solid/.test(txt)) throw new Error('Not an STL file.');
  const v = []; const re = /vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)/g; let m; while ((m = re.exec(txt))) v.push(+m[1], +m[2], +m[3]);
  if (!v.length || v.length % 9) throw new Error('This STL file has no complete triangles.'); return new Float32Array(v);
}
export { enc };
