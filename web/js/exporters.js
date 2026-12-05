// Files the browser planner writes: the adjusted plan (the desktop planner's guide-plan format, so
// `python tools/make_guide.py SCAN.stl plan.json OUT` builds a guide from it), implant STLs, the report.

// Port of implant_library.safety_envelope_radius / implant_mesh / place_mesh (same numbers, float64).
export function envelope(s, z, cylFraction){
  const L = s.L, rt = s.d / 2, ra = Math.min(s.ad / 2, rt), hd = Math.min(ra, .25 * L), zd = L - hd; let zc = cylFraction * L; if (zc > zd) zc = zd;
  if (z < 0 || z > L) return 0; if (z <= zc) return rt; if (z <= zd) return zd > zc ? rt + (ra - rt) * (z - zc) / (zd - zc) : rt;
  if (hd <= 0) return 0; const u = (z - zd) / hd; return ra * Math.sqrt(Math.min(1, Math.max(0, 1 - u * u)));
}
export function implantMesh(s, D, segments = 48){
  const L = s.L, rt = s.d / 2, ra = Math.min(s.ad / 2, rt), hd = Math.min(ra, .25 * L), zd = L - hd, rings = Math.max(16, Math.ceil(L / .25)), nd = Math.max(4, segments >> 3);
  const z = []; for (let i = 0; i <= rings; i++) z.push(zd * i / rings);
  for (let i = 1; i < nd; i++) z.push(zd + hd * Math.sin(.5 * Math.PI * i / nd));
  const ns = z.length, V = new Float64Array((ns * segments + 2) * 3), F = [];
  for (let i = 0; i < ns; i++) { const r0 = envelope(s, z[i], D.cyl_fraction), depth = Math.min(D.thread_depth, .25 * r0), fade = Math.min(1, Math.max(0, Math.min(z[i] / 1, (zd - z[i]) / .5)));
    for (let j = 0; j < segments; j++) { const th = 2 * Math.PI * j / segments, ph = 2 * Math.PI * (z[i] / D.thread_pitch) - 2 * th, r = r0 - depth * fade * .5 * (1 - Math.cos(ph)), o = (i * segments + j) * 3;
      V[o] = r * Math.cos(th); V[o + 1] = r * Math.sin(th); V[o + 2] = z[i]; } }
  const top = ns * segments, apex = top + 1; V[apex * 3 + 2] = L;
  for (let j = 0; j < segments; j++) F.push(top, (j + 1) % segments, j);
  for (let i = 0; i < ns - 1; i++) for (let j = 0; j < segments; j++) { const jn = (j + 1) % segments, a = i * segments + j, b = i * segments + jn, c = (i + 1) * segments + jn, d = (i + 1) * segments + j; F.push(a, b, c, a, c, d); }
  const last = (ns - 1) * segments; for (let j = 0; j < segments; j++) F.push(last + j, last + (j + 1) % segments, apex);
  return {V, F: Uint32Array.from(F)};
}
export function placeMesh(V, p, a){
  const w0 = [a[0] - p[0], a[1] - p[1], a[2] - p[2]], wl = Math.hypot(...w0), w = w0.map(x => x / wl), ref = Math.abs(w[0]) < .9 ? [1, 0, 0] : [0, 1, 0];
  const dw = ref[0] * w[0] + ref[1] * w[1] + ref[2] * w[2]; let u = ref.map((x, i) => x - dw * w[i]); const ul = Math.hypot(...u); u = u.map(x => x / ul);
  const v = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]], out = new Float64Array(V.length);
  for (let i = 0; i < V.length; i += 3) for (let r = 0; r < 3; r++) out[i + r] = u[r] * V[i] + v[r] * V[i + 1] + w[r] * V[i + 2] + p[r];
  return out;
}
export function stl(parts, name){
  const n = parts.reduce((s, x) => s + x.F.length / 3, 0), buf = new ArrayBuffer(84 + 50 * n), dv = new DataView(buf), h = new TextEncoder().encode(('binary ' + name).slice(0, 80));
  new Uint8Array(buf).set(h); dv.setUint32(80, n, true); let o = 84;
  for (const {V, F} of parts) for (let t = 0; t < F.length; t += 3) {
    const a = F[t] * 3, b = F[t + 1] * 3, c = F[t + 2] * 3, e1 = [V[b] - V[a], V[b + 1] - V[a + 1], V[b + 2] - V[a + 2]], e2 = [V[c] - V[a], V[c + 1] - V[a + 1], V[c + 2] - V[a + 2]];
    let nn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]; const l = Math.hypot(...nn); nn = l > 0 ? nn.map(x => x / l) : [0, 0, 0];
    for (const x of nn) { dv.setFloat32(o, x, true); o += 4; }
    for (const i of [a, b, c]) for (let r = 0; r < 3; r++) { dv.setFloat32(o, V[i + r], true); o += 4; }
    o += 2;
  }
  return new Blob([buf], {type: 'model/stl'});
}

export const fileSafe = s => String(s || 'case').replace(/[^A-Za-z0-9._ -]+/g, '_').replace(/\s+/g, ' ').trim().slice(0, 60) || 'case';
export const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };
