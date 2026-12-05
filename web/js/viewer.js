// The planning views: cross-section, panoramic, axial (cut live on the GPU from the scanner's own voxels) and 3D.
// Works for planner cases (segmentation + the planner's distance maps) and for scans opened straight in the browser.
import {saveState, blobReader, decode16, saveFile, exportBackup, putCase} from './caseio.js';
import {envelope, implantMesh, placeMesh, stl, fileSafe, today} from './exporters.js';
import {archBricks, cutBricks, saveBricks} from './scancase.js';
import {parseStl} from './importers.js';

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]], mul = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2], cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const norm = a => Math.hypot(a[0], a[1], a[2]), unit = a => mul(a, 1 / norm(a));
const mv = (m, v) => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
function inv3(m){ const [a,b,c] = m[0], [d,e,f] = m[1], [g,h,i] = m[2], A = e*i-f*h, B = -(d*i-f*g), C = d*h-e*g, det = a*A + b*B + c*C;
  return [[A/det, (c*h-b*i)/det, (b*f-c*e)/det], [B/det, (a*i-c*g)/det, (c*d-a*f)/det], [C/det, (b*g-a*h)/det, (a*e-b*d)/det]]; }
const r1 = v => (Math.round(v * 10) / 10).toFixed(1), clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const KEYS = ['mandibular canal', 'adjacent roots', 'bone wall', 'bone below apex', 'nearest implant'];
const SHORT = {'mandibular canal': 'Canal', 'adjacent roots': 'Root', 'bone wall': 'Bone wall', 'bone below apex': 'Below apex', 'nearest implant': 'Implant'};
let LIMITS = {};
const cls = (v, min) => { const r = Math.round(v * 10) / 10; return r < min ? 'bad' : r < min + .5 ? 'warn' : 'ok'; };
const RANK = {ok: 0, warn: 1, bad: 2};
const mark = (v, min) => { const c = cls(v, min); return c === 'ok' ? r1(v) : `<span class="${c}">${c === 'bad' ? '■' : '▲'} ${r1(v)}</span>`; };
function worst(res){ let w = 'ok'; for (const k of KEYS) if (res && res[k] != null) { const c = cls(res[k], LIMITS[k]); if (RANK[c] > RANK[w]) w = c; } return w; }
const SCOL = {ok: '#E6EAEE', warn: '#F2A93B', bad: '#F2575C'};
export function toast(t, ms){ const e = $('#toast'); e.textContent = t; e.classList.add('on'); clearTimeout(toast.h); toast.h = setTimeout(() => e.classList.remove('on'), ms || 1900); }
const FDI_LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38], FDI_UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28];
// average mesiodistal crown widths (mm), central incisor to third molar
const WIDTH = {lower: [5.4, 5.9, 6.9, 7.0, 7.1, 11.2, 10.5, 10.0], upper: [8.6, 6.6, 7.6, 7.0, 6.7, 10.4, 9.8, 9.0]};

let REC, H, F, LIB, VM, DEF, READ, S = {}, AUTO = {}, FR = {}, undo = [], P = null;
const st = {xi: null, site: '', C: [0, 0, 0], follow: true, res: {}, wl: 0, focus: 'xs', tool: 'move', thick: 0, setup: null};
let WL = [], UP = [0, 0, 1], JAW = 'lower', CANAL_R = 1.25;
const ZERO = {md: 0, bl: 0, dp: 0, tmd: 0, tbl: 0};
const hasArch = () => !!ARC.N;

// ---------------- clearances (mirrors placement.py)
const env = (s, z) => envelope(s, z, F.cyl_fraction);
let OUT = false, FULL = null; const FM = {}; // the planner's distance maps per site (kept out of the stored header)
function sampler(site){
  const f = F.sites[site], [nx, ny, nz] = f.dims, o = f.origin_ijk, nxy = nx * ny, q = 1 / F.q, bias = F.bias, A = FULL.A, t = FULL.t;
  return (name, p) => {
    const m = FM[site][name], x = A[0][0]*p[0] + A[0][1]*p[1] + A[0][2]*p[2] + t[0] - o[0], y = A[1][0]*p[0] + A[1][1]*p[1] + A[1][2]*p[2] + t[1] - o[1], z = A[2][0]*p[0] + A[2][1]*p[1] + A[2][2]*p[2] + t[2] - o[2];
    if (x < 0 || y < 0 || z < 0 || x > nx - 1 || y > ny - 1 || z > nz - 1) { OUT = true; return 0; }
    const x0 = Math.min(Math.floor(x), nx - 2), y0 = Math.min(Math.floor(y), ny - 2), z0 = Math.min(Math.floor(z), nz - 2), fx = x - x0, fy = y - y0, fz = z - z0, i = z0 * nxy + y0 * nx + x0;
    const c00 = m[i] * (1-fx) + m[i+1] * fx, c10 = m[i+nx] * (1-fx) + m[i+nx+1] * fx, c01 = m[i+nxy] * (1-fx) + m[i+nxy+1] * fx, c11 = m[i+nxy+nx] * (1-fx) + m[i+nxy+nx+1] * fx;
    return ((c00 * (1-fy) + c10 * fy) * (1-fz) + (c01 * (1-fy) + c11 * fy) * fz) * q - bias;
  };
}
function segDist(p1, q1, p2, q2){
  const d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2), a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2), den = a * e - b * b;
  let s = den > 1e-12 ? clamp((b * f - c * e) / den, 0, 1) : 0, t = (b * s + f) / e;
  if (t < 0) { t = 0; s = clamp(-c / a, 0, 1); } else if (t > 1) { t = 1; s = clamp((b - c) / a, 0, 1); }
  return norm(sub(add(p1, mul(d1, s)), add(p2, mul(d2, t))));
}
function ptSeg(p, a, b){ const ab = sub(b, a), t = clamp(dot(sub(p, a), ab) / (dot(ab, ab) || 1), 0, 1); return norm(sub(p, add(a, mul(ab, t)))); }
// distance from p to the traced canal's centre line (mm), and the nearest point on it
function canalDist(p){ let best = 1e9, q = null;
  for (const side of ['right', 'left']) { const L = P.canal[side]; for (let i = 0; i + 1 < L.length; i++) { const ab = sub(L[i+1], L[i]), t = clamp(dot(sub(p, L[i]), ab) / (dot(ab, ab) || 1), 0, 1), c = add(L[i], mul(ab, t)), d = norm(sub(p, c)); if (d < best) { best = d; q = c; } }
    if (L.length === 1) { const d = norm(sub(p, L[0])); if (d < best) { best = d; q = L[0]; } } }
  return {d: best, q}; }
const traced = () => P.canal.right.length > 1 || P.canal.left.length > 1;
// the planner's own maps only for the implant the planner placed at that site
const exact = k => !!(F.sites[k] && FM[k] && AUTO[k] && !AUTO[k].added);
function pose(k){
  const o = S[k], a = AUTO[k], f = FR[k], rad = Math.PI / 180;
  return {p: add(add(add(a.p, mul(f.m, o.md)), mul(f.b, o.bl)), mul(a.ax, o.dp)), ax: unit(add(add(a.ax, mul(f.m, Math.tan(o.tmd * rad))), mul(f.b, Math.tan(o.tbl * rad)))), s: LIB[o.lib]};
}
function setPose(k, p, ax){
  const a = AUTO[k], f = FR[k], d = sub(p, a.p), o = S[k], deg = 180 / Math.PI, c = dot(ax, a.ax);
  o.md = dot(d, f.m); o.bl = dot(d, f.b); o.dp = dot(d, a.ax);
  o.tmd = clamp(Math.atan(dot(ax, f.m) / c) * deg, -35, 35); o.tbl = clamp(Math.atan(dot(ax, f.b) / c) * deg, -35, 35);
}
const apexOf = q => add(q.p, mul(q.ax, q.s.L));
function clearances(site, p, ax, s){
  const n = Math.floor((s.L + 1e-9) / F.sample_step), r = z => Math.max(env(s, z), s.ad / 2 * .5);
  if (exact(site)) {
    const smp = sampler(site); OUT = false; let canal = 1e9, roots = 1e9, wall = 1e9, zc = 0;
    for (let i = 0; i <= n; i++) { const z = i * F.sample_step, pt = add(p, mul(ax, z)), c = smp('canal', pt) - r(z);
      if (c < canal) { canal = c; zc = z; } roots = Math.min(roots, smp('teeth', pt) - r(z));
      if (z >= F.crest_skip) wall = Math.min(wall, smp('wall', pt) - r(z)); }
    const res = {'adjacent roots': roots, 'bone wall': wall, 'bone below apex': smp('bone_depth', add(p, mul(ax, n * F.sample_step))), _zc: zc, _out: OUT, _smp: smp, _exact: true};
    if (JAW === 'lower') res['mandibular canal'] = canal;
    return res;
  }
  const res = {_zc: 0, _out: false, _exact: false};
  if (JAW === 'lower' && traced()) { let canal = 1e9, zc = 0, q = null;
    for (let i = 0; i <= n; i++) { const z = i * F.sample_step, pt = add(p, mul(ax, z)), c = canalDist(pt), v = c.d - CANAL_R - r(z); if (v < canal) { canal = v; zc = z; q = c.q; } }
    res['mandibular canal'] = canal; res._zc = zc; res._cq = q; res._traced = true; }
  return res;
}
function evaluate(k){
  const q = pose(k), s = q.s, res = clearances(k, q.p, q.ax, s);
  let near = 1e9; for (const x of Object.keys(S)) if (x !== k) { const o = pose(x); near = Math.min(near, segDist(q.p, apexOf(q), o.p, apexOf(o)) - s.d / 2 - o.s.d / 2); }
  if (near < 1e8) res['nearest implant'] = near;
  if (res['mandibular canal'] != null) { const q0 = add(q.p, mul(q.ax, res._zc));
    let dir = null;
    if (res._exact) { const smp = res._smp, h = .5, g = [0, 1, 2].map(i => { const e = [0, 0, 0]; e[i] = h; return (smp('canal', add(q0, e)) - smp('canal', sub(q0, e))) / (2 * h); }), gn = norm(g); if (gn > 1e-6) dir = mul(g, -1 / gn); }
    else if (res._cq) { const d = sub(res._cq, q0), dn = norm(d); if (dn > 1e-6) dir = mul(d, 1 / dn); }
    res._callout = dir ? {q: q0, dir, r: Math.max(env(s, res._zc), s.ad / 4), d: res['mandibular canal']} : null; }
  return res;
}
function maxDiameter(fdi){ const t = fdi % 10; if ((fdi / 10 | 0) >= 3 && t <= 2) return DEF.lower_incisor_max_diameter; return DEF.max_diameter_by_tooth[t] || 4.3; }

// ---------------- arch (0.1 mm)
const ARC = {};
function catmull(pts, step){ // centripetal Catmull-Rom through the control points, sampled every `step` mm
  if (pts.length < 2) return pts.slice(); const P = [sub(mul(pts[0], 2), pts[1]), ...pts, sub(mul(pts[pts.length-1], 2), pts[pts.length-2])], out = [];
  for (let i = 1; i < P.length - 2; i++) { const p0 = P[i-1], p1 = P[i], p2 = P[i+1], p3 = P[i+2], t01 = Math.sqrt(norm(sub(p1, p0))) || 1e-3, t12 = Math.sqrt(norm(sub(p2, p1))) || 1e-3, t23 = Math.sqrt(norm(sub(p3, p2))) || 1e-3;
    const m1 = mul(add(sub(p2, p1), mul(sub(mul(sub(p1, p0), 1 / t01), mul(sub(p2, p0), 1 / (t01 + t12))), t12)), 1), m2 = mul(add(sub(p2, p1), mul(sub(mul(sub(p3, p2), 1 / t23), mul(sub(p3, p1), 1 / (t12 + t23))), t12)), 1);
    const seg = Math.max(2, Math.ceil(norm(sub(p2, p1)) / (step / 4)));
    for (let j = 0; j < seg; j++) { const t = j / seg, t2 = t * t, t3 = t2 * t; out.push(add(add(add(mul(p1, 2*t3 - 3*t2 + 1), mul(m1, t3 - 2*t2 + t)), mul(p2, -2*t3 + 3*t2)), mul(m2, t3 - t2))); } }
  out.push(pts[pts.length - 1]); return out; }
function resample(pts, step){ const out = [pts[0]]; let carry = 0;
  for (let i = 1; i < pts.length; i++) { const a = pts[i-1], b = pts[i], l = norm(sub(b, a)); let s = step - carry; while (s <= l) { out.push(add(a, mul(sub(b, a), s / l))); s += step; } carry = l - (s - step); }
  return out; }
// arch line from the dentist's points (right to left), on a plane at right angles to UP
function archFromPoints(ctrl){
  let c = ctrl.slice(); if (c.length >= 2 && c[0][0] > c[c.length - 1][0]) c.reverse(); // LPS x points to the patient's left
  const pts = resample(catmull(c, .25), .25), cen = mul(pts.reduce((s, p) => add(s, p), [0, 0, 0]), 1 / pts.length), b = [];
  for (let i = 0; i < pts.length; i++) { const t = unit(sub(pts[Math.min(i + 1, pts.length - 1)], pts[Math.max(i - 1, 0)])), n = unit(cross(t, UP)); b.push(n); }
  const mid = pts[pts.length >> 1]; if (dot(b[pts.length >> 1], sub(mid, cen)) < 0) for (let i = 0; i < b.length; i++) b[i] = mul(b[i], -1);
  return {pts, b, up: UP, px: .25};
}
function buildArch(pf){
  const n = pf.pts.length, step = .1, N = Math.floor((n - 1) * pf.px / step) + 1, Pp = new Float64Array(N * 3), B = new Float64Array(N * 3), Tt = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) { const s = i * step / pf.px, i0 = Math.min(Math.floor(s), n - 2), w = s - i0;
    for (let c = 0; c < 3; c++) { Pp[i*3+c] = pf.pts[i0][c] * (1 - w) + pf.pts[i0 + 1][c] * w; B[i*3+c] = pf.b[i0][c] * (1 - w) + pf.b[i0 + 1][c] * w; Tt[i*3+c] = pf.pts[i0 + 1][c] - pf.pts[i0][c]; } }
  for (let i = 0; i < N; i++) { B.set(unit([B[i*3], B[i*3+1], B[i*3+2]]), i*3); Tt.set(unit([Tt[i*3], Tt[i*3+1], Tt[i*3+2]]), i*3); }
  const up = unit(pf.up), c0 = [Pp[0], Pp[1], Pp[2]]; let hi = -1e9, lo = 1e9;
  for (let c = 0; c < 8; c++) { const w = add(VM.origin, mv(VM.matrix, [c & 1 ? VM.dims[0] - 1 : 0, c & 2 ? VM.dims[1] - 1 : 0, c & 4 ? VM.dims[2] - 1 : 0])), h = dot(sub(w, c0), up); hi = Math.max(hi, h); lo = Math.min(lo, h); }
  const [ca, cb] = JAW === 'upper' ? [40, 16] : [16, 40];
  Object.assign(ARC, {N, step, P: Pp, B, T: Tt, up, L: (N - 1) * step, above: Math.min(hi, ca), below: Math.min(-lo, cb)});
}
const AP = i => [ARC.P[i*3], ARC.P[i*3+1], ARC.P[i*3+2]], AB = i => [ARC.B[i*3], ARC.B[i*3+1], ARC.B[i*3+2]], AT = i => [ARC.T[i*3], ARC.T[i*3+1], ARC.T[i*3+2]];
function arcIndex(q){ let bi = 0, bd = 1e18; const d2 = i => { const dx = ARC.P[i*3]-q[0], dy = ARC.P[i*3+1]-q[1], dz = ARC.P[i*3+2]-q[2]; return dx*dx+dy*dy+dz*dz; };
  for (let i = 0; i < ARC.N; i += 5) { const d = d2(i); if (d < bd) { bd = d; bi = i; } }
  const c = bi; for (let i = Math.max(0, c - 5); i <= Math.min(ARC.N - 1, c + 5); i++) { const d = d2(i); if (d < bd) { bd = d; bi = i; } } return bi; }
// FDI number for an arch position (from the midline, average crown widths)
function toothAt(i){ const mid = ARC.L / 2, d = Math.abs(i * ARC.step - mid), W = WIDTH[JAW]; let acc = 0, t = 0; for (; t < 7; t++) { if (d < acc + W[t]) break; acc += W[t]; }
  const right = i * ARC.step < mid, q = JAW === 'lower' ? (right ? 4 : 3) : (right ? 1 : 2); return q * 10 + t + 1; }

// ---------------- GPU reslicer: one WebGL2 context, the scan as a 16-bit 3D texture
const GLS = {level: null, vol: {}, gen: 0, cap: 3};
const VS = `#version 300 es
void main(){ vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;
const FS = `#version 300 es
precision highp float; precision highp int; precision highp isampler3D; precision highp sampler3D; precision highp sampler2D;
uniform isampler3D uLo; uniform isampler3D uHi; uniform sampler3D uCanal; uniform sampler2D uArch;
uniform vec3 uDims, uLoDims, uBDims[8], uBOff[8], uBAt[8]; uniform int uNB; uniform float uThick, uLoF;
uniform mat3 uA; uniform vec3 uT; uniform mat3 uAc; uniform vec3 uTc;
uniform vec3 uO, uU, uV, uUp; uniform vec4 uPano; uniform vec2 uWin; uniform vec2 uCan; uniform float uH, uPx, uLine, uArchN, uArchStep; uniform int uMode;
out vec4 o;
bool inside(vec3 c){ return all(greaterThanEqual(c, vec3(-0.5))) && all(lessThanEqual(c, uDims - 0.5)); }
int brick(vec3 c){ for (int b = 0; b < 8; b++) { if (b >= uNB) break; vec3 h = c - uBOff[b]; if (all(greaterThanEqual(h, vec3(1.0))) && all(lessThanEqual(h, uBDims[b] - 2.0))) return b; } return -1; }
float tx(bool hi, ivec3 p, ivec3 d, ivec3 at){ p = clamp(p, ivec3(0), d - 1) + at; return float(hi ? texelFetch(uHi, p, 0).r : texelFetch(uLo, p, 0).r); }
float lin1(bool hi, vec3 c, ivec3 d, ivec3 at){ vec3 b = floor(c), f = c - b; ivec3 i = ivec3(b);
  return mix(mix(mix(tx(hi, i, d, at), tx(hi, i + ivec3(1,0,0), d, at), f.x), mix(tx(hi, i + ivec3(0,1,0), d, at), tx(hi, i + ivec3(1,1,0), d, at), f.x), f.y),
             mix(mix(tx(hi, i + ivec3(0,0,1), d, at), tx(hi, i + ivec3(1,0,1), d, at), f.x), mix(tx(hi, i + ivec3(0,1,1), d, at), tx(hi, i + ivec3(1,1,1), d, at), f.x), f.y), f.z); }
vec4 cr(float t){ float t2 = t * t, t3 = t2 * t; return vec4(-0.5*t3 + t2 - 0.5*t, 1.5*t3 - 2.5*t2 + 1.0, -1.5*t3 + 2.0*t2 + 0.5*t, 0.5*t3 - 0.5*t2); }
float cub1(bool hi, vec3 c, ivec3 d, ivec3 at){ vec3 b = floor(c), f = c - b; ivec3 i = ivec3(b) - 1; vec4 wx = cr(f.x), wy = cr(f.y), wz = cr(f.z); float s = 0.0;
  for (int z = 0; z < 4; z++) { float sz = 0.0; for (int y = 0; y < 4; y++) { sz += wy[y] * (wx[0]*tx(hi, i + ivec3(0,y,z), d, at) + wx[1]*tx(hi, i + ivec3(1,y,z), d, at) + wx[2]*tx(hi, i + ivec3(2,y,z), d, at) + wx[3]*tx(hi, i + ivec3(3,y,z), d, at)); } s += wz[z] * sz; }
  return s; }
vec3 loc(vec3 c){ return (c + 0.5) / uLoF - 0.5; }
float lin(vec3 c){ int b = brick(c); return b >= 0 ? lin1(true, c - uBOff[b], ivec3(uBDims[b]), ivec3(uBAt[b])) : lin1(false, loc(c), ivec3(uLoDims), ivec3(0)); }
float cub(vec3 c){ int b = brick(c); return b >= 0 ? cub1(true, c - uBOff[b], ivec3(uBDims[b]), ivec3(uBAt[b])) : cub1(false, loc(c), ivec3(uLoDims), ivec3(0)); }
float sdf(vec3 w){ vec3 c = uAc * w + uTc; if (any(lessThan(c, vec3(0.0))) || any(greaterThan(c, vec3(1.0)))) return 9.0; return texture(uCanal, c).r * 255.0 * uCan.y + uCan.x; }
void main(){
  float fx = gl_FragCoord.x, fy = uH - gl_FragCoord.y, val = 0.0, sd = 9.0; bool ok = false;
  if (uMode < 2) { vec3 w = uO + fx * uU + fy * uV, c = uA * w + uT; ok = inside(c); if (ok) { if (uMode == 1) val = lin(c); else if (uThick <= 0.0) val = cub(c); else { vec3 n = uA * (normalize(cross(uU, uV)) * uThick); val = 0.5 * cub(c) + 0.25 * (cub(c + n) + cub(c - n)); } sd = sdf(w); } }
  else { float s = (uPano.x + fx * uPano.y) / uArchStep, h = uPano.z - fy * uPano.y;
    if (s >= 0.0 && s <= uArchN - 1.0) { float i0 = min(floor(s), uArchN - 2.0), f = s - i0;
      vec3 P = mix(texelFetch(uArch, ivec2(int(i0), 0), 0).xyz, texelFetch(uArch, ivec2(int(i0) + 1, 0), 0).xyz, f) + h * uUp;
      vec3 B = normalize(mix(texelFetch(uArch, ivec2(int(i0), 1), 0).xyz, texelFetch(uArch, ivec2(int(i0) + 1, 1), 0).xyz, f));
      float acc = 0.0, ws = 0.0;
      for (int k = -10; k <= 10; k++) { float d = float(k) * 0.5; vec3 w = P + d * B, c = uA * w + uT; float g = exp(-d * d / 9.68);
        if (inside(c)) { acc += g * lin(c); ws += g; if (abs(d) <= 4.0) sd = min(sd, sdf(w)); } }
      if (ws > 0.3) { val = acc / ws; ok = true; } } }
  float g = ok ? clamp((val - uWin.x) * uWin.y, 0.0, 1.0) : 0.0; vec3 col = vec3(g);
  if (ok && sd < 8.0) { vec3 cc = vec3(1.0, 0.698, 0.243); float fill = (1.0 - smoothstep(-uPx * 0.5, uPx * 0.5, sd)) * 0.22, line = 1.0 - smoothstep(uLine - uPx * 0.5, uLine + uPx * 0.5, abs(sd));
    col = mix(col, cc, fill); col = mix(col, cc, line * 0.95); }
  o = vec4(col, 1.0);
}`;
function glInit(){
  const c = GLS.cv || (GLS.cv = document.createElement('canvas')), gl = c.getContext('webgl2', {antialias: false, alpha: false, depth: false, stencil: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
  if (!gl) throw new Error('this browser has no WebGL 2, which the viewer needs');
  const sh = (t, src) => { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(s)); return s; };
  const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error('shader link: ' + gl.getProgramInfoLog(pr));
  gl.useProgram(pr); GLS.gl = gl; GLS.u = {}; for (const n of ['uLo','uHi','uLoDims','uBDims','uBOff','uBAt','uNB','uThick','uLoF','uCanal','uArch','uDims','uA','uT','uAc','uTc','uO','uU','uV','uUp','uPano','uWin','uCan','uH','uPx','uLine','uArchN','uArchStep','uMode']) GLS.u[n] = gl.getUniformLocation(pr, n);
  gl.bindVertexArray(gl.createVertexArray()); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.uniform1i(GLS.u.uLo, 0); gl.uniform1i(GLS.u.uCanal, 1); gl.uniform1i(GLS.u.uArch, 2); gl.uniform1i(GLS.u.uHi, 3); gl.uniform1i(GLS.u.uNB, 0);
  GLS.tLo = gl.createTexture(); GLS.tHi = gl.createTexture(); glTex3(3, GLS.tHi, [1, 1, 1], new Int16Array(1)); GLS.tCanal = gl.createTexture(); GLS.tArch = gl.createTexture(); GLS.maxTex = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
  glTexArch1();
  if (!GLS.bound) { GLS.bound = true;
    c.addEventListener('webglcontextlost', e => { e.preventDefault(); GLS.lost = true; });
    c.addEventListener('webglcontextrestored', () => { GLS.lost = false; glInit(); if (hasArch()) glArch(); glCanal(); glVolume('lo'); if (GLS.vol.hi) glVolume('hi'); redraw(false); }); }
}
function glTexArch1(){ const gl = GLS.gl; gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, GLS.tArch); for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 2, 0, gl.RGBA, gl.FLOAT, new Float32Array(8)); }
const colMajor = m => [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]];
function glTex3(unit, tex, dims, data){
  const gl = GLS.gl; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, tex);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R16I, dims[0], dims[1], dims[2], 0, gl.RED_INTEGER, gl.SHORT, data);
  if (gl.getError() !== gl.NO_ERROR) throw new Error('the graphics card refused the scan texture');
}
const loDims = () => VM.dims.map(x => Math.floor(x / (VM.lo_factor || 2)));
function glVolume(level){
  const gl = GLS.gl, A = inv3(VM.matrix), t = mul(mv(A, VM.origin), -1);
  gl.uniformMatrix3fv(GLS.u.uA, false, colMajor(A)); gl.uniform3fv(GLS.u.uT, t); gl.uniform3fv(GLS.u.uDims, VM.dims); gl.uniform1f(GLS.u.uLoF, VM.lo_factor || 2);
  const Ac = A.map((r, i) => mul(r, 1 / VM.dims[i])), tc = t.map((x, i) => (x + .5) / VM.dims[i]);
  gl.uniformMatrix3fv(GLS.u.uAc, false, colMajor(Ac)); gl.uniform3fv(GLS.u.uTc, tc);
  if (level === 'lo') { glTex3(0, GLS.tLo, GLS.vol.lo.dims, GLS.vol.lo.data); gl.uniform3fv(GLS.u.uLoDims, GLS.vol.lo.dims); }
  else { const B = VM.bricks, dims = [], offs = [], ats = []; glTex3(3, GLS.tHi, VM.atlas, GLS.vol.hi); B.forEach(b => { dims.push(...b.dims); offs.push(...b.offset); ats.push(...b.at); });
    while (dims.length < 24) { dims.push(0); offs.push(0); ats.push(0); } gl.uniform3fv(GLS.u.uBDims, dims); gl.uniform3fv(GLS.u.uBOff, offs); gl.uniform3fv(GLS.u.uBAt, ats); gl.uniform1i(GLS.u.uNB, B.length); }
  GLS.level = level; GLS.gen++;
}
function glCanal(){
  const gl = GLS.gl, d = GLS.canal ? loDims() : [1, 1, 1], data = GLS.canal || new Uint8Array([255]);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, GLS.tCanal);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, d[0], d[1], d[2], 0, gl.RED, gl.UNSIGNED_BYTE, data);
  const c = H.canal || {min: -3, step: .025}; gl.uniform2f(GLS.u.uCan, c.min, c.step); GLS.gen++;
}
// canal outline for a traced canal: signed distance to the centre-line tube on the preview grid
function traceSdf(){
  if (!traced()) { GLS.canal = null; return; }
  const d = loDims(), f = VM.lo_factor || 2, A = inv3(VM.matrix), t = mul(mv(A, VM.origin), -1), out = GLS.canal && GLS.canal.length === d[0] * d[1] * d[2] ? GLS.canal : new Uint8Array(d[0] * d[1] * d[2]);
  out.fill(255); const reach = CANAL_R + 3.2, min = -3, step = .025;
  const lpsOfLo = (x, y, z) => add(VM.origin, mv(VM.matrix, [(x + .5) * f - .5, (y + .5) * f - .5, (z + .5) * f - .5]));
  for (const side of ['right', 'left']) { const L = P.canal[side];
    for (let s = 0; s + 1 < L.length; s++) { const a = L[s], b = L[s + 1], lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      for (const q of [a, b]) for (const dx of [-reach, reach]) for (const dy of [-reach, reach]) for (const dz of [-reach, reach]) { const c = add(mv(A, add(q, [dx, dy, dz])), t).map(v => (v + .5) / f - .5); for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], c[i]); hi[i] = Math.max(hi[i], c[i]); } }
      const x0 = Math.max(0, Math.floor(lo[0])), x1 = Math.min(d[0] - 1, Math.ceil(hi[0])), y0 = Math.max(0, Math.floor(lo[1])), y1 = Math.min(d[1] - 1, Math.ceil(hi[1])), z0 = Math.max(0, Math.floor(lo[2])), z1 = Math.min(d[2] - 1, Math.ceil(hi[2]));
      for (let z = z0; z <= z1; z++) for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const w = lpsOfLo(x, y, z), v = ptSeg(w, a, b) - CANAL_R; if (v > reach) continue;
        const q = clamp(Math.round((v - min) / step), 0, 255), i = (z * d[1] + y) * d[0] + x; if (q < out[i]) out[i] = q; } } }
  GLS.canal = out;
}
function glArch(){
  const gl = GLS.gl, N = ARC.N, a = new Float32Array(N * 2 * 4);
  for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) { a[i*4+c] = ARC.P[i*3+c]; a[(N + i)*4+c] = ARC.B[i*3+c]; }
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, GLS.tArch);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, N, 2, 0, gl.RGBA, gl.FLOAT, a);
  gl.uniform1f(GLS.u.uArchN, N); gl.uniform1f(GLS.u.uArchStep, ARC.step); gl.uniform3fv(GLS.u.uUp, ARC.up); GLS.gen++;
}
function glDraw(v, f, k, cubic){
  const gl = GLS.gl, W = Math.max(1, Math.round(f.W * k)), Hh = Math.max(1, Math.round(f.H * k)), u = GLS.u, wl = WL[st.wl], mm = 1 / (f.s * k);
  const key = [GLS.gen, v.id, W, Hh, cubic, st.thick, f.s, f.cx, f.cy, wl[1], wl[2], v.id === 'pano' ? '' : f.P.O.concat(f.P.U, f.P.Vd).map(x => x.toFixed(4)).join()].join('|');
  if (v.key === key || GLS.lost) return; v.key = key;
  if (GLS.cv.width < W || GLS.cv.height < Hh) { GLS.cv.width = Math.max(GLS.cv.width, W); GLS.cv.height = Math.max(GLS.cv.height, Hh); }
  gl.viewport(0, 0, W, Hh); gl.uniform1f(u.uH, Hh); gl.uniform1f(u.uPx, mm); gl.uniform1f(u.uLine, Math.max(.07, .8 / f.s)); gl.uniform2f(u.uWin, wl[1], 1 / (wl[2] - wl[1])); gl.uniform1f(u.uThick, st.thick / 2);
  if (v.id === 'pano') { gl.uniform1i(u.uMode, 2); gl.uniform4f(u.uPano, -f.cx / f.s + ARC.L / 2, mm, ARC.above - (-f.cy / f.s + (ARC.above + ARC.below) / 2), 0); }
  else { const Pl = f.P; gl.uniform1i(u.uMode, cubic ? 0 : 1); gl.uniform3fv(u.uO, add(add(Pl.O, mul(Pl.U, -f.cx / f.s)), mul(Pl.Vd, -f.cy / f.s))); gl.uniform3fv(u.uU, mul(Pl.U, mm)); gl.uniform3fv(u.uV, mul(Pl.Vd, mm)); }
  const t0 = performance.now(); gl.drawArrays(gl.TRIANGLES, 0, 3);
  if (v.cv.width !== W || v.cv.height !== Hh) { v.cv.width = W; v.cv.height = Hh; }
  v.g.drawImage(GLS.cv, 0, GLS.cv.height - Hh, W, Hh, 0, 0, W, Hh);
  if (cubic && W * Hh > 4e5 && !GLS.fixed) { gl.finish(); if (performance.now() - t0 > 450 && GLS.cap > 1.5) { GLS.cap -= .5; v.key = ''; } }
}

// ---------------- views
const V = {};
function makePlaneView(id){ const el = $('#v-' + id), cv = el.querySelector('canvas'); return V[id] = {id, el, cv, g: cv.getContext('2d'), svg: el.querySelector('svg'), info: el.querySelector('.lab i'), zoom: 1, pan: [0, 0], ruler: null}; }
const AX = {};
function buildAxial(){
  const up = UP, U = unit(sub([1, 0, 0], mul(up, up[0]))); let Vd = sub([0, 1, 0], mul(up, up[1])); Vd = unit(sub(Vd, mul(U, dot(Vd, U))));
  const d = VM.dims, ctr = add(VM.origin, mv(VM.matrix, [(d[0] - 1) / 2, (d[1] - 1) / 2, (d[2] - 1) / 2])); let w = 0, h = 0, lo = 1e9, hi = -1e9;
  for (let c = 0; c < 8; c++) { const q = sub(add(VM.origin, mv(VM.matrix, [c & 1 ? d[0] - 1 : 0, c & 2 ? d[1] - 1 : 0, c & 4 ? d[2] - 1 : 0])), ctr); w = Math.max(w, Math.abs(dot(q, U))); h = Math.max(h, Math.abs(dot(q, Vd))); lo = Math.min(lo, dot(q, up)); hi = Math.max(hi, dot(q, up)); }
  Object.assign(AX, {U, Vd, ctr, w: w * 2, h: h * 2, lo: lo + .3, hi: hi - .3});
}
const XS_W = 34, XS_H = 44, XS_DROP = 9;
const xsIndex = () => st.xi != null ? st.xi : arcIndex(st.C);
function plane(v){
  if (v.id === 'xs') { const i = xsIndex(), O = add(AP(i), mul(ARC.up, JAW === 'upper' ? XS_DROP : -XS_DROP)); return {O, U: AB(i), Vd: mul(ARC.up, -1), w: XS_W, h: XS_H, i}; }
  return {O: add(AX.ctr, mul(UP, clamp(dot(sub(st.C, AX.ctr), UP), AX.lo, AX.hi))), U: AX.U, Vd: AX.Vd, w: AX.w, h: AX.h};
}
function frameOf(v){
  const W = v.el.clientWidth, Hh = v.el.clientHeight, Pl = v.id === 'pano' ? {w: ARC.L, h: ARC.above + ARC.below} : plane(v), small = W < 300 && Hh < 300;
  const fitS = Math.max(.05, small ? Math.min(W / Pl.w, Hh / Pl.h) * (v.id === 'xs' ? 1.25 : 1.04) : Math.min(W / (Pl.w + 1), (Hh - 20) / (Pl.h + 1))), s = fitS * v.zoom;
  return {W, H: Hh, s, P: Pl, cx: W / 2 - v.pan[0] * s, cy: Hh / 2 - v.pan[1] * s};
}
function panoUV(q){ const i = arcIndex(q), d = sub(q, AP(i)); return [i * ARC.step + dot(d, AT(i)), ARC.above - dot(d, ARC.up), dot(d, AB(i))]; }
function toScreen(v, f, q){
  if (v.id === 'pano') { const pp = panoUV(q); return [f.cx + (pp[0] - ARC.L / 2) * f.s, f.cy + (pp[1] - (ARC.above + ARC.below) / 2) * f.s, pp[2]]; }
  const d = sub(q, f.P.O); return [f.cx + dot(d, f.P.U) * f.s, f.cy + dot(d, f.P.Vd) * f.s, dot(d, cross(f.P.U, f.P.Vd))];
}
function toWorld(v, f, x, y){
  const u = (x - f.cx) / f.s, w = (y - f.cy) / f.s;
  if (v.id === 'pano') { const a = clamp(u + ARC.L / 2, 0, ARC.L), i = Math.round(a / ARC.step), h = ARC.above - (w + (ARC.above + ARC.below) / 2); return add(AP(i), mul(ARC.up, h)); }
  return add(add(f.P.O, mul(f.P.U, u)), mul(f.P.Vd, w));
}
function implantShape(v, f, k){
  const q = pose(k), s = q.s;
  if (v.id === 'ax') {
    const N = cross(f.P.U, f.P.Vd), den = dot(q.ax, N); if (Math.abs(den) < 1e-3) return null; const t = dot(sub(f.P.O, q.p), N) / den; if (t < 0 || t > s.L) return null;
    const c = add(q.p, mul(q.ax, t)), r = env(s, t), sc = toScreen(v, f, c), ang = Math.atan2(dot(q.ax, f.P.Vd), dot(q.ax, f.P.U)) * 180 / Math.PI;
    return {svg: `<ellipse cx="${sc[0].toFixed(2)}" cy="${sc[1].toFixed(2)}" rx="${(r / Math.abs(den) * f.s).toFixed(2)}" ry="${(r * f.s).toFixed(2)}" transform="rotate(${ang.toFixed(2)} ${sc[0].toFixed(2)} ${sc[1].toFixed(2)})"`, near: true};
  }
  let proj = x => toScreen(v, f, x);
  if (v.id === 'pano') { const c0 = arcIndex(add(q.p, mul(q.ax, s.L / 2))), P0 = AP(c0), T0 = AT(c0); proj = x => { const d = sub(x, P0); return [f.cx + (c0 * ARC.step + dot(d, T0) - ARC.L / 2) * f.s, f.cy + (ARC.above - dot(d, ARC.up) - (ARC.above + ARC.below) / 2) * f.s, 0]; }; }
  const sp = proj(q.p), sa = proj(apexOf(q)), a2 = [sa[0] - sp[0], sa[1] - sp[1]], an = Math.hypot(a2[0], a2[1]) || 1, n2 = [-a2[1] / an, a2[0] / an], L = [], R = [];
  const dPlane = v.id === 'pano' ? 0 : Math.abs(toScreen(v, f, add(q.p, mul(q.ax, s.L / 2)))[2]); if (dPlane > 8) return null;
  for (let z = 0; z <= s.L + 1e-9; z += .125) { const c = proj(add(q.p, mul(q.ax, z))), r = env(s, z) * f.s; L.push([c[0] + n2[0] * r, c[1] + n2[1] * r]); R.push([c[0] - n2[0] * r, c[1] - n2[1] * r]); }
  const near = dPlane < s.d / 2 + .5;
  return {svg: `<polygon points="${L.concat(R.reverse()).map(p => p[0].toFixed(2) + ',' + p[1].toFixed(2)).join(' ')}"`, plat: sp, apex: sa, near, n2, half: s.d / 2 * f.s};
}
// intraoral scan outline where the plane cuts it
let SCANS = [];
function scanOutline(v, f){
  if (v.id === 'pano' || !st.scanOn) return '';
  const N = unit(cross(f.P.U, f.P.Vd)), O = f.P.O, h = dot(O, N); let d = '';
  for (const sc of SCANS) { if (!sc.show) continue; const T = sc.tri;
    for (let t = 0; t < T.length; t += 9) {
      const a = T[t]*N[0] + T[t+1]*N[1] + T[t+2]*N[2] - h, b = T[t+3]*N[0] + T[t+4]*N[1] + T[t+5]*N[2] - h, c = T[t+6]*N[0] + T[t+7]*N[1] + T[t+8]*N[2] - h;
      if ((a > 0 && b > 0 && c > 0) || (a < 0 && b < 0 && c < 0)) continue;
      const pts = []; const e = (i, j, da, db) => { if ((da > 0) !== (db > 0)) { const s = da / (da - db); pts.push([T[t+i*3] + (T[t+j*3] - T[t+i*3]) * s, T[t+i*3+1] + (T[t+j*3+1] - T[t+i*3+1]) * s, T[t+i*3+2] + (T[t+j*3+2] - T[t+i*3+2]) * s]); } };
      e(0, 1, a, b); e(1, 2, b, c); e(2, 0, c, a); if (pts.length < 2) continue;
      const p = toScreen(v, f, pts[0]), q = toScreen(v, f, pts[1]); d += `M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${q[1].toFixed(1)}`; } }
  return d ? `<path d="${d}" stroke="#C9A2FF" stroke-width="1.3" fill="none" stroke-linecap="round"/>` : '';
}
const TXT = 'font-family="IBM Plex Sans,sans-serif" font-weight="600" paint-order="stroke" stroke="#000" stroke-opacity=".85" stroke-width="3" stroke-linejoin="round"';
function overlay(v, f){
  let s = ''; const cur = toScreen(v, f, st.C), col = '#56B6DC', small = !!v.el.closest('.side');
  if (!hasArch()) { s += archOverlay(v, f); }
  else {
    if (v.id === 'pano') s += `<line x1="${cur[0]}" x2="${cur[0]}" y1="0" y2="${f.H}" stroke="${col}" stroke-opacity=".8"/><line x1="0" x2="${f.W}" y1="${cur[1]}" y2="${cur[1]}" stroke="${col}" stroke-opacity=".4" stroke-dasharray="3 4"/>`;
    if (v.id === 'xs') s += `<line x1="0" x2="${f.W}" y1="${cur[1]}" y2="${cur[1]}" stroke="${col}" stroke-opacity=".45" stroke-dasharray="3 4"/>`;
    if (v.id === 'ax') { const Pl = plane(V.xs), a = toScreen(v, f, add(Pl.O, mul(Pl.U, -XS_W / 2))), b = toScreen(v, f, add(Pl.O, mul(Pl.U, XS_W / 2))); s += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${col}" stroke-opacity=".85"/>`; }
  }
  if (!small) s += scanOutline(v, f);
  if (hasArch() && P.canal && !H.canal) s += canalMarks(v, f, small);
  for (const k of Object.keys(S)) {
    const sh = implantShape(v, f, k); if (!sh) continue; const w = worst(st.res[k]), sel = k === st.site;
    s += sh.near ? `${sh.svg} fill="rgba(226,232,238,${sel ? .34 : .24})" stroke="${SCOL[w]}" stroke-width="${sel ? 1.6 : 1.2}" stroke-linejoin="round"/>` : `${sh.svg} fill="none" stroke="${SCOL[w]}" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
    if (sel && sh.apex && !small) {
      const up = [sh.plat[0] - (sh.apex[0] - sh.plat[0]) * .9, sh.plat[1] - (sh.apex[1] - sh.plat[1]) * .9];
      s += `<line x1="${up[0]}" y1="${up[1]}" x2="${sh.apex[0]}" y2="${sh.apex[1]}" stroke="${col}" stroke-opacity=".8" stroke-dasharray="2 4"/><circle cx="${sh.apex[0]}" cy="${sh.apex[1]}" r="7" fill="rgba(7,9,11,.55)" stroke="${col}" stroke-width="2"/>`;
    }
    if (!small && v.id !== 'ax' && sh.plat && Object.keys(S).length > 1) s += `<text x="${(sh.plat[0] + 8).toFixed(1)}" y="${(sh.plat[1] - 6).toFixed(1)}" fill="${sel ? '#EEF0F2' : '#A9B1BA'}" font-size="11.5" ${TXT}>${esc(k)}</text>`;
  }
  const r = st.res[st.site];
  if (v.id === 'xs' && r && r._callout && !small) { const c = r._callout, a = toScreen(v, f, add(c.q, mul(c.dir, c.r))), b = toScreen(v, f, add(c.q, mul(c.dir, c.r + Math.max(0, c.d))));
    if (Math.abs(a[2]) < 4 && Math.abs(b[2]) < 4) { const cl = cls(c.d, LIMITS['mandibular canal']), colr = SCOL[cl], mx = Math.max(a[0], b[0]) + 9, my = (a[1] + b[1]) / 2;
      s += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#000" stroke-width="3.2" stroke-opacity=".6"/><line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${colr}" stroke-width="1.3"/><circle cx="${a[0]}" cy="${a[1]}" r="2.4" fill="${colr}"/><circle cx="${b[0]}" cy="${b[1]}" r="2.4" fill="${colr}"/>`;
      s += `<text x="${mx}" y="${my + 4}" fill="${colr}" font-size="12.5" ${TXT}>${cl === 'bad' ? '■ ' : cl === 'warn' ? '▲ ' : ''}${r1(c.d)} mm to canal</text>`; } }
  if (v.ruler && !small && v.id !== 'pano') { const a = toScreen(v, f, v.ruler.a), b = toScreen(v, f, v.ruler.b);
    if (Math.abs(a[2]) < .4 && Math.abs(b[2]) < .4) { const d = norm(sub(v.ruler.a, v.ruler.b)), right = a[0] > b[0] ? a : b;
      s += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#000" stroke-width="3.4" stroke-opacity=".6"/><line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#7CF2C4" stroke-width="1.4"/>`;
      for (const p of [a, b]) s += `<circle cx="${p[0]}" cy="${p[1]}" r="3.4" fill="#07090B" stroke="#7CF2C4" stroke-width="1.5"/>`;
      s += `<text x="${right[0] + 9}" y="${right[1] + 4}" fill="#7CF2C4" font-size="13" ${TXT}>${d.toFixed(1)} mm</text>`; } }
  if (!small) { const L = 10 * f.s, x0 = 14, y0 = f.H - 54; s += `<g stroke="#D5DAE0" stroke-width="1.2"><line x1="${x0}" x2="${x0 + L}" y1="${y0}" y2="${y0}"/><line x1="${x0}" x2="${x0}" y1="${y0 - 4}" y2="${y0 + 4}"/><line x1="${x0 + L / 2}" x2="${x0 + L / 2}" y1="${y0 - 2.5}" y2="${y0 + 2.5}"/><line x1="${x0 + L}" x2="${x0 + L}" y1="${y0 - 4}" y2="${y0 + 4}"/></g><text x="${x0}" y="${y0 - 8}" fill="#D5DAE0" font-size="11" ${TXT}>10 mm</text>`; }
  v.svg.setAttribute('viewBox', `0 0 ${f.W} ${f.H}`); v.svg.innerHTML = s;
}
// traced canal: line in the panoramic, points near the slice in the cross-section and axial views
function canalMarks(v, f, small){
  let s = ''; const C = '#FFB23E';
  for (const side of ['right', 'left']) { const L = P.canal[side]; if (!L.length) continue;
    if (v.id === 'pano') { const pts = L.map(q => toScreen(v, f, q)); if (pts.length > 1 && (st.tool === 'canal' || small)) s += `<polyline points="${pts.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ')}" fill="none" stroke="${C}" stroke-width="1.3" stroke-opacity=".9" stroke-dasharray="4 3" stroke-linejoin="round"/>`;
      if (st.tool === 'canal' && !small) for (const p of pts) s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.5" fill="#07090B" stroke="${C}" stroke-width="1.5"/>`; }
    else if (st.tool === 'canal' && !small) for (const q of L) { const p = toScreen(v, f, q); if (Math.abs(p[2]) < 1.5) s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4" fill="none" stroke="${C}" stroke-width="1.6"/>`; } }
  return s;
}
// while the arch is being drawn: its points and line on the axial view
function archOverlay(v, f){
  if (v.id !== 'ax' || !st.setup) return ''; const pts = st.setup.pts.map(q => toScreen(v, f, q)); let s = '';
  if (pts.length > 1) { const sm = catmull(st.setup.pts, .5).map(q => toScreen(v, f, q)); s += `<polyline points="${sm.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ')}" fill="none" stroke="#56B6DC" stroke-width="2" stroke-opacity=".85"/>`; }
  pts.forEach((p, i) => { s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="6" fill="#07090B" stroke="#56B6DC" stroke-width="2"/><text x="${(p[0] + 9).toFixed(1)}" y="${(p[1] - 8).toFixed(1)}" fill="#A9B1BA" font-size="11" ${TXT}>${i + 1}</text>`; });
  return s;
}
const DPR = () => Math.min(GLS.cap, window.devicePixelRatio || 1);
function drawView(v, quick){
  if (!v.el.isConnected || v.el.clientWidth < 30 || v.el.clientHeight < 30 || v.el.closest('#views')) return;
  if (v.id !== 'ax' && !hasArch()) return;
  const f = frameOf(v), dpr = DPR(), side = !!v.el.closest('.side');
  glDraw(v, f, quick && !side ? Math.max(1, dpr * .5) : dpr, !quick || side);
  overlay(v, f);
  const k0 = st.site && S[st.site] ? st.site : null;
  if (v.id === 'xs') { const i = xsIndex(), near = Object.keys(S).find(k => Math.abs(arcIndex(pose(k).p) - i) * ARC.step < 3); v.info.textContent = (near ? `Site ${near} · ` : `Tooth ${toothAt(i)} area · `) + `${(i * ARC.step).toFixed(1)} mm along the arch`; }
  if (v.id === 'ax') { if (k0) { const dz = dot(sub(pose(k0).p, st.C), UP), lab = JAW === 'upper' ? (dz > 0 ? 'above' : 'below') : (dz > 0 ? 'below' : 'above'); v.info.textContent = Math.abs(dz) < .13 ? `Platform level of ${k0}` : `${r1(Math.abs(dz))} mm ${JAW === 'upper' ? (dz < 0 ? 'above' : 'below') : (dz > 0 ? 'below' : 'above')} the platform of ${k0}`; }
    else v.info.textContent = `Level ${r1(dot(sub(st.C, AX.ctr), UP) - AX.lo)} mm`; }
  if (v.id === 'pano') v.info.textContent = '10 mm slab';
  if (v.id !== 'pano' && st.thick) v.info.textContent += ` · ${+st.thick.toFixed(2)} mm slice`;
}
let raf = 0, idle = 0;
function redraw(quick){ cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { for (const k of ['xs', 'ax', 'pano']) drawView(V[k], quick); syncScrub(); if (window.set3d) window.set3d(); }); clearTimeout(idle); if (quick) idle = setTimeout(() => redraw(false), 140); }
function syncScrub(){
  const k = st.focus, sc = $('#scrub'); sc.hidden = !(k === 'xs' || k === 'ax'); if (sc.hidden || syncScrub.busy) return;
  if (k === 'xs') { const a = xsIndex() * ARC.step; $('#scrubR').value = Math.round(a / ARC.L * 1000); $('#scrubT').textContent = a.toFixed(1) + ' mm'; }
  else { const h = clamp(dot(sub(st.C, AX.ctr), UP), AX.lo, AX.hi); $('#scrubR').value = Math.round((AX.hi - h) / (AX.hi - AX.lo) * 1000); $('#scrubT').textContent = (AX.hi - h).toFixed(1) + ' mm'; }
}

// ---------------- state, saved after every change
const changed = k => ['md', 'bl', 'dp', 'tmd', 'tbl'].some(x => Math.abs(S[k][x]) > 1e-6) || S[k].lib !== AUTO[k].lib;
const snapshot = () => JSON.stringify({S, A: Object.fromEntries(Object.entries(AUTO).filter(([, a]) => a.added)), removed: P.removed, canal: P.canal});
function push(){ undo.push(snapshot()); if (undo.length > 300) undo.shift(); }
function restore(js){ const o = JSON.parse(js); S = o.S; P.removed = o.removed; P.canal = o.canal;
  for (const k of Object.keys(AUTO)) if (AUTO[k].added && !o.A[k]) delete AUTO[k]; for (const [k, a] of Object.entries(o.A)) { AUTO[k] = a; FR[k] = frameFor(k, a); }
  if (!S[st.site]) st.site = Object.keys(S)[0] || ''; canalChanged(); }
let saveT = 0, saving = null;
function persist(){ clearTimeout(saveT); $('#saved').textContent = 'Saving…'; saveT = setTimeout(async () => {
  const state = {v: 1, imp: S, added: Object.fromEntries(Object.entries(AUTO).filter(([, a]) => a.added)), removed: P.removed, canal: P.canal, arch: P.arch, jaw: JAW, wl: st.wl, thick: st.thick, notes: P.notes || '', scanOn: st.scanOn, scans: P.scans};
  REC.state = state;
  const summary = {implants: Object.keys(S).length, worst: Object.keys(S).reduce((w, k) => RANK[worst(st.res[k])] > RANK[w] ? worst(st.res[k]) : w, 'ok')};
  try { saving = saveState(REC.id, state, summary); await saving; $('#saved').textContent = 'Saved on this computer'; $('#saved').classList.remove('bad'); }
  catch (e) { $('#saved').textContent = 'Not saved: ' + (e.message || e); $('#saved').classList.add('bad'); } }, 350); }
function follow(){ st.xi = null; if (!st.site || !S[st.site]) return; const q = pose(st.site); st.C = add(q.p, mul(q.ax, Math.min(4, q.s.L * .35))); }
function update(quick){ for (const k in S) st.res[k] = evaluate(k); if (st.follow) follow(); panel(); redraw(quick); if (!quick) persist(); }
function pick(k){ st.site = String(k); st.follow = true; for (const v of Object.values(V)) { v.zoom = 1; v.pan = [0, 0]; } update(false); }
const sizeName = s => `Ø${s.d.toFixed(s.d === 3.75 ? 2 : 1)} × ${s.L} mm`;
function frameFor(k, a){
  const i = arcIndex(a.p), mid = i * ARC.step > ARC.L / 2, mes = mul(AT(i), mid ? -1 : 1), b = unit(sub(AB(i), mul(a.ax, dot(AB(i), a.ax))));
  let m = unit(cross(a.ax, b)); if (dot(m, mes) < 0) m = mul(m, -1); return {b, m};
}
function panel(){
  const keys = Object.keys(S).sort((a, b) => FDI_ORDER(a) - FDI_ORDER(b)), k = st.site;
  $('#sites').innerHTML = keys.map(n => { const w = worst(st.res[n]); return `<button class="chip${n === k ? ' on' : ''}" data-s="${esc(n)}" aria-pressed="${n === k}" aria-label="Site ${esc(n)}">${esc(n)}${w !== 'ok' ? `<span class="mk ${w}">${w === 'bad' ? '■' : '▲'}</span>` : ''}</button>`; }).join('');
  for (const b of $$('#sites .chip')) b.onclick = () => pick(b.dataset.s);
  $('#addImp').hidden = !hasArch();
  const none = !k || !S[k];
  $('#dockImp').hidden = none; $('#dockEmpty').hidden = !none || !hasArch();
  if (none) { $('#cl').innerHTML = ''; $('#undo').disabled = !undo.length; $('#reset').disabled = true; $('#remove').disabled = true; $('#notes').innerHTML = '<li>No implants yet.</li>'; return; }
  const q = pose(k), r = st.res[k] || {};
  $('#sN').textContent = k;
  const cap = maxDiameter(+k);
  $('#size').innerHTML = LIB.map((s, i) => [s, i]).filter(([s, i]) => (s.L >= 8 && s.L <= 16) || i === S[k].lib).map(([s, i]) => `<option value="${i}"${i === S[k].lib ? ' selected' : ''}>GM Helix ${sizeName(s)}${s.d > cap ? ' (over cap)' : ''}</option>`).join('');
  const o = S[k], parts = [];
  if (Math.abs(o.md) >= .05) parts.push(`${r1(Math.abs(o.md))} mm ${o.md > 0 ? 'mesial' : 'distal'}`);
  if (Math.abs(o.bl) >= .05) parts.push(`${r1(Math.abs(o.bl))} mm ${o.bl > 0 ? 'buccal' : 'lingual'}`);
  if (Math.abs(o.dp) >= .05) parts.push(`${r1(Math.abs(o.dp))} mm ${o.dp > 0 ? 'deeper' : 'higher'}`);
  if (Math.abs(o.tmd) >= .05) parts.push(`tilt ${r1(Math.abs(o.tmd))}° ${o.tmd > 0 ? 'mesial' : 'distal'}`);
  if (Math.abs(o.tbl) >= .05) parts.push(`tilt ${r1(Math.abs(o.tbl))}° ${o.tbl > 0 ? 'buccal' : 'lingual'}`);
  const base = AUTO[k].added ? 'where you placed it' : 'the automatic plan';
  $('#dev').textContent = parts.length ? 'Moved ' + parts.join(' · ') : (AUTO[k].added ? 'Placed by you' : 'As planned automatically');
  const shown = KEYS.filter(n => r[n] != null);
  let cells = shown.map(n => `<div><span>${SHORT[n]}${n === 'mandibular canal' && r._traced ? ' (traced)' : ''}</span><b>${mark(r[n], LIMITS[n])}<small>mm</small></b><i>min ${LIMITS[n].toFixed(1)}</i></div>`);
  if (!r._exact) cells.push(`<div class="na"><span>Bone and roots</span><b>—</b><i>${H.kind === 'scan' ? 'not segmented' : 'outside the planner\'s maps'}</i></div>`);
  if (JAW === 'lower' && r['mandibular canal'] == null) cells.unshift(`<div class="na"><span>Canal</span><b>—</b><i>${H.kind === 'scan' ? 'trace it first' : 'not measured'}</i></div>`);
  $('#cl').innerHTML = cells.join('');
  $('#undo').disabled = !undo.length; $('#reset').disabled = !changed(k); $('#remove').disabled = false;
  const auto = (H.plan.implants || []).find(i => String(i.site_fdi) === k && !AUTO[k].added), notes = [];
  if (r._out) notes.push('Part of the implant is outside the 12 mm region checked around the site. Those points count as 0 mm.');
  if (q.s.d > cap) notes.push(`Ø${q.s.d} is wider than the planner allows for ${k} (${cap.toFixed(1)} mm).`);
  for (const n of KEYS) if (r[n] != null && r[n] - LIMITS[n] < .5) notes.push(`${SHORT[n]}: ${r[n].toFixed(2)} mm, ${r[n] < LIMITS[n] ? 'below' : 'within 0.5 mm of'} the ${LIMITS[n].toFixed(1)} mm minimum.`);
  if (!r._exact) notes.push(H.kind === 'scan' ? 'This scan has no segmentation, so bone wall, roots and bone below the apex are not measured. Check them on the cross-section and with the ruler, or run the automatic planner on this scan.' : 'This implant was added in the browser: the planner\'s distance maps cover only the sites it planned, so bone wall, roots and bone below the apex are not measured here. Check them on the cross-section.');
  if (r._traced) notes.push(`Canal distance is measured to your traced canal, taken as ${(CANAL_R * 2).toFixed(1)} mm wide. Its accuracy is your tracing's accuracy.`);
  if (JAW === 'lower' && !r._exact && !traced()) notes.push('Trace the mandibular canal (Canal tool in the panoramic view) to get a canal distance.');
  if (auto) for (const fd of auto.findings) if (fd.code !== 'TIGHT_MARGIN') notes.push(fd.message);
  if (!notes.length) notes.push('Every margin has at least 0.5 mm to spare.');
  $('#notes').innerHTML = notes.map(t => `<li>${esc(t)}</li>`).join('');
}
const FDI_ORDER = k => { const n = +k, q = n / 10 | 0, t = n % 10; return (q === 1 || q === 4) ? 100 + (9 - t) : 200 + t; };
function nudge(dir){
  const v = V[st.focus]; if (!v || !S[st.site]) return; const k = st.site, q = pose(k); push();
  let U, Vd; if (v.id === 'pano') { U = AT(arcIndex(q.p)); Vd = mul(ARC.up, -1); } else { const Pl = plane(v); U = Pl.U; Vd = Pl.Vd; }
  const m = .25, ang = 2.5 * Math.PI / 180; let p = q.p, ax = q.ax;
  if (dir === 'lf') p = add(p, mul(U, -m)); if (dir === 'rt') p = add(p, mul(U, m));
  if (dir === 'up') p = add(p, mul(Vd, -m)); if (dir === 'dn') p = add(p, mul(Vd, m));
  if (dir === 'rl' || dir === 'rr') { const n = unit(cross(U, Vd)), sg = dir === 'rr' ? 1 : -1, c = Math.cos(sg * ang), s = Math.sin(sg * ang); ax = unit(add(add(mul(ax, c), mul(cross(n, ax), s)), mul(n, dot(n, ax) * (1 - c)))); }
  setPose(k, p, ax); update(true);
}

// ---------------- adding and removing implants
function defaultSize(fdi){ const cap = maxDiameter(fdi); let best = -1, bd = -1;
  LIB.forEach((s, i) => { if (s.d > cap + 1e-9 || s.L !== 10) return; if (s.d > bd) { bd = s.d; best = i; } });
  return best >= 0 ? best : LIB.findIndex(s => s.L === 10); }
function addImplant(fdi, lib){
  const k = String(fdi); if (S[k]) { pick(k); return; }
  push(); const ax = JAW === 'upper' ? ARC.up.slice() : mul(ARC.up, -1);
  // platform: the crosshair, or the arch line if the crosshair is far from it
  let p = st.C.slice(); const i = arcIndex(p); if (norm(sub(p, AP(i))) > 15) p = AP(i);
  AUTO[k] = {p, ax, lib, added: true}; FR[k] = frameFor(k, AUTO[k]); S[k] = Object.assign({}, ZERO, {lib});
  P.removed = P.removed.filter(x => x !== k);
  st.tool = 'move'; setToolUI(); pick(k); toast(`Implant ${k} added. Drag it into place.`);
}
function removeImplant(k){ if (!S[k]) return; push(); delete S[k]; delete st.res[k]; if (AUTO[k] && AUTO[k].added) { delete AUTO[k]; delete FR[k]; } else if (!P.removed.includes(k)) P.removed.push(k);
  st.site = Object.keys(S)[0] || ''; if (st.site) pick(st.site); else { panel(); redraw(false); persist(); } toast(`Implant ${k} removed. Undo brings it back.`); }

// ---------------- canal tracing (scan cases)
function canalChanged(){ if (H.canal || !hasArch()) return; traceSdf(); glCanal(); for (const v of Object.values(V)) v.key = ''; }
function canalSide(q){ return arcIndex(q) * ARC.step < ARC.L / 2 ? 'right' : 'left'; }
function insertCanal(q){ const side = canalSide(q), L = P.canal[side]; if (L.length < 2) { L.push(q); L.sort((a, b) => arcIndex(a) - arcIndex(b)); return; }
  let best = 0, bc = 1e18; // where it adds the least length
  for (let i = 0; i <= L.length; i++) { const c = i === 0 ? norm(sub(q, L[0])) : i === L.length ? norm(sub(q, L[L.length - 1])) : norm(sub(q, L[i-1])) + norm(sub(q, L[i])) - norm(sub(L[i], L[i-1])); if (c < bc) { bc = c; best = i; } }
  L.splice(best, 0, q); }
function canalTap(v, f, p){
  push(); const w = toWorld(v, f, p[0], p[1]);
  if (v.id === 'xs') { const side = canalSide(w), L = P.canal[side], i0 = arcIndex(w); const j = L.findIndex(q => Math.abs(arcIndex(q) - i0) * ARC.step < 1.2 && Math.abs(toScreen(v, f, q)[2]) < 1.5); if (j >= 0) L[j] = w; else insertCanal(w); }
  else insertCanal(w);
  canalChanged(); update(false);
}
function setToolUI(){ $('#tMeasure').setAttribute('aria-pressed', st.tool === 'measure'); $('#tCanal').setAttribute('aria-pressed', st.tool === 'canal'); $('#canalBar').hidden = st.tool !== 'canal'; redraw(false); }

// ---------------- pointer interaction
function bindView(v){
  const el = v.el, pts = new Map(); let mode = null, start = null, last = null, pinch = null;
  const local = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  el.addEventListener('contextmenu', e => e.preventDefault());
  el.addEventListener('pointerdown', e => {
    if (e.target.closest('button,input,select') || el.closest('.side')) return;
    el.setPointerCapture(e.pointerId); pts.set(e.pointerId, local(e)); hint();
    if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch = {d: Math.hypot(a[0]-b[0], a[1]-b[1]), z: v.zoom, mid: [(a[0]+b[0])/2, (a[1]+b[1])/2], pan: v.pan.slice()}; if (mode === 'move' || mode === 'tilt') undo.pop(); if (mode === 'ruler') v.ruler = null; mode = 'pinch'; return; }
    const p = local(e), f = frameOf(v); start = p; last = p; mode = 'pending';
    if (e.button === 2 || e.shiftKey) { mode = 'wl'; return; }
    if (!hasArch()) return;
    if (st.tool === 'measure' && v.id !== 'pano') { mode = 'ruler'; const w = toWorld(v, f, p[0], p[1]); v.ruler = {a: w, b: w}; redraw(true); return; }
    if (st.tool === 'canal') return;
    if (!S[st.site]) return;
    const sh = implantShape(v, f, st.site);
    if (sh && sh.apex && Math.hypot(p[0] - sh.apex[0], p[1] - sh.apex[1]) < 20) { mode = 'tilt'; push(); return; }
    if (sh && hitImplant(v, f, p)) { mode = 'move'; push(); st.follow = false; }
  });
  el.addEventListener('pointermove', e => {
    if (!pts.has(e.pointerId)) return; pts.set(e.pointerId, local(e));
    if (mode === 'pinch' && pts.size === 2) { const [a, b] = [...pts.values()], d = Math.hypot(a[0]-b[0], a[1]-b[1]), f0 = frameOf(v), mid = [(a[0]+b[0])/2, (a[1]+b[1])/2];
      v.zoom = clamp(pinch.z * d / pinch.d, .6, 10); v.pan = [pinch.pan[0] - (mid[0] - pinch.mid[0]) / f0.s, pinch.pan[1] - (mid[1] - pinch.mid[1]) / f0.s]; redraw(true); return; }
    const p = local(e), f = frameOf(v);
    if (mode === 'pending' && Math.hypot(p[0] - start[0], p[1] - start[1]) > 6) mode = v.id === 'pano' || v.zoom > 1.3 ? 'pan' : 'scroll';
    if (mode === 'move') { const a = toWorld(v, f, last[0], last[1]), b = toWorld(v, f, p[0], p[1]), q = pose(st.site); let d = sub(b, a); if (v.id === 'pano') { const n = AB(arcIndex(q.p)); d = sub(d, mul(n, dot(d, n))); } setPose(st.site, add(q.p, d), q.ax); update(true); }
    else if (mode === 'tilt') { const q = pose(st.site), w = toWorld(v, f, p[0], p[1]); const n = v.id === 'pano' ? AB(arcIndex(q.p)) : unit(cross(plane(v).U, plane(v).Vd));
      const ip = sub(w, q.p), inPlane = sub(ip, mul(n, dot(ip, n))), out = dot(q.ax, n), dir = add(mul(unit(inPlane), Math.sqrt(Math.max(0, 1 - out * out))), mul(n, out));
      if (norm(inPlane) > 2 && dot(dir, AUTO[st.site].ax) > .8) { setPose(st.site, q.p, unit(dir)); update(true); } }
    else if (mode === 'ruler') { v.ruler.b = toWorld(v, f, p[0], p[1]); redraw(true); }
    else if (mode === 'scroll') scrollSlices(v, (p[1] - last[1]) * (v.id === 'xs' ? .1 : .06));
    else if (mode === 'pan') { v.pan[0] -= (p[0] - last[0]) / f.s; v.pan[1] -= (p[1] - last[1]) / f.s; redraw(true); }
    else if (mode === 'wl') { const t = WL[st.wl], span = (H.grey.enamel - H.grey.air) / 600; t[1] = clamp(t[1] + (p[1] - last[1]) * span, H.grey.air - 500, t[2] - 40); t[2] = clamp(t[2] + (p[0] - last[0]) * span, t[1] + 40, H.grey.enamel * 2); redraw(true); }
    last = p;
  });
  const end = e => {
    if (!pts.has(e.pointerId)) return; pts.delete(e.pointerId);
    if (mode === 'pending') { const f = frameOf(v);
      if (!hasArch()) { if (st.setup && v.id === 'ax') { st.setup.pts.push(toWorld(v, f, start[0], start[1])); setupUI(); redraw(false); } }
      else if (st.tool === 'canal' && v.id !== 'ax') canalTap(v, f, start);
      else aim(v, f, start); }
    if (mode === 'ruler' && norm(sub(v.ruler.a, v.ruler.b)) < .2) v.ruler = null;
    if (mode === 'move' || mode === 'tilt') { st.follow = true; update(false); }
    if (pts.size === 0) { mode = null; redraw(false); }
  };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
  el.addEventListener('wheel', e => { if (el.closest('.side')) return; e.preventDefault(); hint();
    if (e.ctrlKey || e.metaKey || v.id === 'pano') { const f = frameOf(v), p = local(e), bx = (p[0] - f.cx) / f.s, by = (p[1] - f.cy) / f.s; v.zoom = clamp(v.zoom * Math.exp(-e.deltaY * .0025), .6, 10); const g = frameOf(v); v.pan[0] += bx - (p[0] - g.cx) / g.s; v.pan[1] += by - (p[1] - g.cy) / g.s; redraw(true); return; }
    scrollSlices(v, Math.sign(e.deltaY) * (v.id === 'xs' ? .5 : .25)); }, {passive: false});
  el.addEventListener('dblclick', e => { if (e.target.closest('button,input')) return; v.zoom = 1; v.pan = [0, 0]; redraw(false); });
}
function hitImplant(v, f, p){
  const q = pose(st.site);
  if (v.id === 'ax') { const N = cross(f.P.U, f.P.Vd), t = dot(sub(f.P.O, q.p), N) / dot(q.ax, N); if (t < 0 || t > q.s.L) return false; const c = toScreen(v, f, add(q.p, mul(q.ax, t))); return Math.hypot(p[0] - c[0], p[1] - c[1]) < env(q.s, t) * f.s + 12; }
  const a = toScreen(v, f, q.p), b = toScreen(v, f, apexOf(q)), dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1, t = clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2, 0, 1);
  return Math.hypot(p[0] - (a[0] + dx * t), p[1] - (a[1] + dy * t)) < q.s.d / 2 * f.s + 12;
}
function aim(v, f, p){ st.xi = v.id === 'xs' && hasArch() ? xsIndex() : null; st.C = toWorld(v, f, p[0], p[1]); st.follow = false; redraw(false); }
function scrollSlices(v, amt){
  st.follow = false;
  if (v.id === 'xs') { const i0 = xsIndex(), h = dot(sub(st.C, AP(i0)), ARC.up), i = clamp(i0 + Math.round(amt / ARC.step), 0, ARC.N - 1); st.C = add(AP(i), mul(ARC.up, h)); st.xi = i; }
  if (v.id === 'ax') { const h = dot(sub(st.C, AX.ctr), UP), h2 = clamp(h - amt, AX.lo, AX.hi); st.C = add(st.C, mul(UP, h2 - h)); }
  redraw(true);
}
let hinted = false; function hint(){ if (!hinted) { hinted = true; setTimeout(() => $('#hint').classList.add('off'), 1200); } }

// ---------------- layout
const phoneMQ = matchMedia('(max-width:820px)');
function layout(){
  const focus = $('#focus'), side = $('#side'), pool = $('#views');
  for (const k of ['xs', 'pano', 'ax', '3d']) pool.appendChild($('#v-' + k));
  if (!hasArch()) st.focus = 'ax';
  focus.appendChild($('#v-' + st.focus)); for (const id of ['tools', 'nudge', 'scrub', 'hint', 'sharp', 'setup', 'canalBar']) focus.appendChild($('#' + id));
  if (hasArch()) for (const k of ['xs', 'pano', 'ax', '3d']) if (k !== st.focus) side.appendChild($('#v-' + k));
  $('.work').classList.toggle('solo', !hasArch());
  $('#nudge').hidden = st.focus === '3d' || !S[st.site]; $('#tools').hidden = st.focus === '3d'; $('#tMeasure').hidden = st.focus === 'pano' || !hasArch();
  $('#tCanal').hidden = !(hasArch() && JAW === 'lower' && !H.canal) || st.focus === 'ax';
  $('#scrub').hidden = !(st.focus === 'xs' || st.focus === 'ax');
  for (const v of Object.values(V)) v.key = '';
  requestAnimationFrame(() => { window.resize3d && window.resize3d(); redraw(false); });
}
function setFocus(k){ if (!hasArch() && k !== 'ax') return; st.focus = k; for (const v of Object.values(V)) { v.zoom = 1; v.pan = [0, 0]; } layout(); }

// ---------------- first-time setup of a scan case: which jaw, then the arch line
function setupUI(){
  const el = $('#setup'); if (hasArch() || !st.setup) { el.hidden = true; return; } el.hidden = false;
  const n = st.setup.pts.length;
  if (!st.setup.jaw) el.innerHTML = `<b>Which jaw are you planning?</b><span class="row"><button class="pri" data-j="lower">Lower jaw</button><button class="pri" data-j="upper">Upper jaw</button></span>`;
  else el.innerHTML = `<b>Draw the arch line</b><span>Scroll to the level of the ${st.setup.jaw} ridge, then tap along the middle of the ridge from the patient's right to left, 5 to 10 points. The cross-sections will be cut at right angles to this line.</span>
    <span class="row"><button class="txt" id="suUndo"${n ? '' : ' disabled'}>Undo point</button><button class="txt" id="suJaw">Change jaw</button><button class="pri" id="suDone"${n >= 3 ? '' : ' disabled'}>Done (${n} point${n === 1 ? '' : 's'})</button></span>`;
  for (const b of el.querySelectorAll('[data-j]')) b.onclick = () => { st.setup.jaw = b.dataset.j; JAW = b.dataset.j; setupUI(); };
  if ($('#suUndo')) $('#suUndo').onclick = () => { st.setup.pts.pop(); setupUI(); redraw(false); };
  if ($('#suJaw')) $('#suJaw').onclick = () => { st.setup.jaw = null; setupUI(); };
  if ($('#suDone')) $('#suDone').onclick = finishArch;
}
async function finishArch(){
  const ctrl = st.setup.pts.slice(); JAW = st.setup.jaw; P.arch = {pts: ctrl, jaw: JAW}; REC.jaw = JAW; REC.header.jaw = JAW;
  const pf = archFromPoints(ctrl); buildArch(pf); glArch();
  st.setup = null; setupUI(); $('#hint').hidden = false; $('#hint').innerHTML = '<b>Tap a gap</b> in the panoramic or scroll the cross-sections to it, then press <b>+ Implant</b>. <b>Canal tool</b>: trace the mandibular canal.'; $('#hint').classList.remove('off'); hinted = false; st.C = AP(ARC.N >> 1); st.focus = 'xs'; layout(); panel(); persist(); await putCase(REC);
  toast('Arch saved. Tap a gap in the panoramic, then + Implant.', 3500);
  await fullDetailAlongArch(pf);
}
async function fullDetailAlongArch(pf){
  const V0 = REC.header.vol; if (V0.hi_voxels && V0.bricks.length === 1 && V0.bricks[0].dims.join() === V0.dims.join()) return; // the whole scan is already full detail
  const plan = archBricks(REC.header, pf.pts, pf.up, JAW);
  if (plan.voxels > plan.budget) { toast('The scan around the arch is too large for full detail on this computer; showing the preview.', 4000); return; }
  if (Math.max(...plan.bricks.flatMap(b => b.dims)) > GLS.maxTex) return;
  const sh = $('#sharp'), bar = sh.querySelector('s'); sh.hidden = false; sh.querySelector('span').textContent = 'Loading full detail';
  try { const cut = await cutBricks(REC, plan.bricks, (t, fr) => { bar.style.width = Math.round(fr * 100) + '%'; });
    await saveBricks(REC, cut); VM = REC.header.vol; GLS.vol.hi = cut.data; glVolume('hi'); for (const v of Object.values(V)) v.key = ''; redraw(false); sh.hidden = true; }
  catch (e) { sh.querySelector('span').textContent = 'Showing the preview only: ' + (e.message || e); }
}

// ---------------- report and exports
function planOut(){
  return {format: 'implant-planner/guide-plan', version: 1, frame: 'LPS', units: 'mm', jaw: JAW, insertion_direction_lps: (H.plan && H.plan.insertion_direction_lps) || null,
    sleeve_overrides: (H.plan && H.plan.sleeve_overrides) || {}, windows_lps: (H.plan && H.plan.windows_lps) || null,
    implants: Object.keys(S).sort((a, b) => FDI_ORDER(a) - FDI_ORDER(b)).map(k => { const q = pose(k), s = q.s, r = st.res[k] || {}, auto = (H.plan.implants || []).find(i => String(i.site_fdi) === k);
      return {site_fdi: +k, status: AUTO[k].added ? 'planned' : (auto ? auto.status : 'planned'), platform_lps: q.p.map(v => +v.toFixed(4)), apex_lps: apexOf(q).map(v => +v.toFixed(4)),
        spec: {system: DEF.system || 'Neodent GM Helix', reference: s.ref, diameter_mm: s.d, length_mm: s.L, apex_diameter_mm: s.ad, platform_diameter_mm: s.pd},
        clearances_mm: Object.fromEntries(KEYS.filter(n => r[n] != null).map(n => [n, +r[n].toFixed(3)])),
        findings: (auto && !AUTO[k].added ? auto.findings : []).concat(r._exact ? [] : [{level: 'WARNING', code: 'BROWSER_UNCHECKED', message: 'Bone wall, roots and bone below the apex were not measured (placed in the browser without the planner\'s maps).'}]),
        reason: AUTO[k].added ? 'Placed by the dentist in the browser planner.' : (changed(k) ? 'Automatic plan, adjusted by the dentist in the browser planner.' : (auto ? auto.reason : ''))}; }),
    browser: {case: REC.name, saved: new Date().toISOString(), from_plan_sha256: H.plan_sha256 || null, canal_traced: traced()}};
}
async function snap(k, view){
  const v = V[view]; if (!v || !v.el.isConnected) return null;
  const f = frameOf(v); if (f.W < 50) return null; glDraw(v, f, 2, true); v.key = ''; overlay(v, f);
  const c = document.createElement('canvas'); c.width = v.cv.width; c.height = v.cv.height; const g = c.getContext('2d'); g.drawImage(v.cv, 0, 0);
  const svg = new XMLSerializer().serializeToString(v.svg).replace('<svg', `<svg xmlns="http://www.w3.org/2000/svg" width="${c.width}" height="${c.height}"`);
  try { const img = new Image(); await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg); }); g.drawImage(img, 0, 0, c.width, c.height); } catch (e) {}
  return c.toDataURL('image/jpeg', .9);
}
async function reportHtml(){
  const keep = {site: st.site, focus: st.focus, C: st.C, follow: st.follow}, shots = {};
  for (const k of Object.keys(S)) { st.site = k; st.follow = true; follow(); st.focus = 'xs'; layout(); await new Promise(r => setTimeout(r, 60)); shots[k] = await snap(k, 'xs'); }
  Object.assign(st, keep); layout(); update(false);
  const pl = planOut(), rows = pl.implants.map(im => { const s = im.spec, c = im.clearances_mm, ch = changed(String(im.site_fdi));
    const cl = KEYS.map(n => c[n] == null ? `<td class="na">not measured</td>` : `<td class="${cls(c[n], LIMITS[n])}">${c[n].toFixed(1)} mm <small>(min ${LIMITS[n].toFixed(1)})</small></td>`).join('');
    return `<tr><td><b>${im.site_fdi}</b></td><td>${esc(s.system)} Ø${s.diameter_mm} × ${s.length_mm} mm<br><small>ref ${esc(s.reference || '-')}</small></td>${cl}<td>${AUTO[String(im.site_fdi)].added ? 'placed in browser' : ch ? 'adjusted' : 'automatic'}</td></tr>`; }).join('');
  const imgs = Object.entries(shots).filter(([, u]) => u).map(([k, u]) => `<figure><img src="${u}" alt="Cross-section at site ${esc(k)}"><figcaption>Site ${esc(k)}, cross-section through the implant</figcaption></figure>`).join('');
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Implant plan ${esc(REC.name)}</title><style>
body{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;color:#111;max-width:980px;margin:24px auto;padding:0 20px}h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:26px 0 8px}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top}th{font-weight:600;background:#f4f5f6}
.bad{color:#b3261e;font-weight:600}.warn{color:#9a5b00;font-weight:600}.na{color:#888}small{color:#666}figure{display:inline-block;margin:0 12px 12px 0;width:300px}figure img{width:100%;border-radius:4px;background:#000}
figcaption{font-size:12px;color:#555}pre{white-space:pre-wrap;font:12px/1.5 ui-monospace,Menlo,monospace;background:#f6f7f8;padding:10px;border-radius:6px}.warnbox{border:1px solid #e0b25b;background:#fff7e6;padding:8px 12px;border-radius:6px}
@media print{body{margin:0}figure{break-inside:avoid}}</style></head><body>
<h1>Implant plan: ${esc(REC.name)}</h1><div>${esc(JAW)} jaw · ${esc(today())} · ${H.kind === 'scan' ? 'planned by hand in the browser planner (no segmentation)' : 'automatic plan by the implant planner, reviewed in the browser'}</div>
<p class="warnbox">Planning aid, not a medical device. Check every implant on the original images before surgery.</p>
<h2>Implants</h2><table><tr><th>Site</th><th>Implant</th>${KEYS.map(n => `<th>${SHORT[n]}</th>`).join('')}<th>Position</th></tr>${rows}</table>
<h2>Images</h2>${imgs || '<p>No images.</p>'}
${P.notes ? `<h2>Notes</h2><pre>${esc(P.notes)}</pre>` : ''}
<h2>Positions (LPS mm)</h2><table><tr><th>Site</th><th>Platform</th><th>Apex</th></tr>${pl.implants.map(im => `<tr><td>${im.site_fdi}</td><td>${im.platform_lps.map(v => v.toFixed(2)).join(', ')}</td><td>${im.apex_lps.map(v => v.toFixed(2)).join(', ')}</td></tr>`).join('')}</table>
${H.report ? `<h2>Safety report of the automatic plan</h2><pre>${esc(H.report)}</pre>` : ''}${H.guide_report ? `<h2>Surgical guide (automatic plan)</h2><pre>${esc(H.guide_report)}</pre>` : ''}
</body></html>`;
}
function exportSheet(){
  const sh = $('#exportS'); sh.classList.add('on');
  const base = fileSafe(REC.name) + ' ' + today(), n = Object.keys(S).length;
  $('#exList').innerHTML = [
    ['plan', 'Adjusted plan (.json)', 'Positions, sizes and clearances. The desktop planner makes a surgical guide from it: python tools/make_guide.py SCAN.stl PLAN.json OUT'],
    ['stl', `Implants as STL (${n})`, 'One file with every implant, in the scan\'s coordinates (LPS mm), for your CAD or guide software.'],
    ['report', 'Printable report (.html)', 'Table of implants and clearances with a cross-section of each. Open it and print or save as PDF.'],
    ['backup', 'Back up the whole case (.ipcase)', 'Scan and every adjustment in one file. Open it here or on another computer to continue.'],
    ['copy', 'Copy the plan to the clipboard', 'The same JSON as the plan file.'],
  ].map(([k, t, d]) => `<button class="exrow" data-x="${k}"${n || k === 'backup' ? '' : ' disabled'}><b>${t}</b><span>${esc(d)}</span></button>`).join('');
  for (const b of $$('#exList [data-x]')) b.onclick = async () => { const x = b.dataset.x; b.disabled = true;
    try {
      if (x === 'plan') await saveFile(`${base} plan_${JAW}.json`, new Blob([JSON.stringify(planOut(), null, 2)], {type: 'application/json'}));
      if (x === 'stl') { const parts = Object.keys(S).map(k => { const q = pose(k), m = implantMesh(q.s, DEF); return {V: placeMesh(m.V, q.p, apexOf(q)), F: m.F}; }); await saveFile(`${base} implants.stl`, stl(parts, 'implants ' + REC.name)); }
      if (x === 'report') await saveFile(`${base} report.html`, new Blob([await reportHtml()], {type: 'text/html'}));
      if (x === 'backup') { toast('Packing the case…', 4000); await saving; await saveFile(`${base}.ipcase`, await exportBackup(REC)); }
      if (x === 'copy') { await navigator.clipboard.writeText(JSON.stringify(planOut(), null, 2)); toast('Plan copied'); }
      else toast('Saved');
    } catch (e) { toast('Could not save: ' + (e.message || e), 4000); }
    b.disabled = false; };
}

// ---------------- open a case
export async function openCase(rec, defaults, onp){
  REC = rec; H = rec.header; DEF = defaults; READ = blobReader(rec); F = H.fields; LIB = H.library; VM = H.vol; LIMITS = H.limits;
  P = Object.assign({imp: null, added: {}, removed: [], canal: {right: [], left: []}, arch: null, notes: '', scans: {}}, JSON.parse(JSON.stringify(rec.state || {})));
  JAW = H.jaw || P.jaw || (P.arch && P.arch.jaw) || 'lower';
  window.__D = H; window.__READ = READ;
  const A = inv3(H.full.matrix); FULL = {A, t: mul(mv(A, H.full.origin), -1)};
  const g = H.grey, bs = g.bone - g.soft;
  WL = [['Bone', g.soft - .42 * bs, g.cortex + .75 * bs], ['Soft tissue', g.soft - 1.0 * bs, g.bone + .5 * bs], ['Wide', g.soft - 1.0 * bs, g.enamel + .3 * bs]];
  st.wl = P.wl || 0; st.thick = P.thick != null ? P.thick : 2 * Math.min(...H.spacing); st.scanOn = P.scanOn !== false;
  $('#cname').textContent = rec.name;
  $('#csub').textContent = `${Math.min(...H.spacing).toFixed(2).replace(/0$/, '')} mm CBCT · ${H.kind === 'scan' ? 'your scan, planned by hand' : 'automatic plan'}${JAW ? ' · ' + JAW + ' jaw' : ''}`;
  $('#about1').textContent = `${H.source || ''} Voxel size ${H.spacing.map(x => +x.toFixed(3)).join(' × ')} mm. ${VM.hi_voxels ? `Full detail: ${(VM.hi_voxels / 1e6).toFixed(1)} million of the scanner's own voxels.` : ''}`;
  $('#about2').textContent = H.kind === 'scan' ? 'Opened straight from the scan in this browser. There is no segmentation, so only the traced canal and the distance between implants are measured. For bone, roots and canal measured automatically, run the desktop planner on this scan.' : 'Segmentation, implant sites, the automatic plan and the guide were computed by the desktop planner. This page re-measures every adjustment with the planner\'s own distance maps.';
  glInit();
  onp && onp('Loading the scan', .1);
  const ld = loDims(), lo = await READ('vol_lo'); GLS.vol.lo = {dims: ld, data: decode16(lo, 0, ld[0], ld[0] * ld[1] * ld[2])};
  if (H.canal && H.blobs.canal) GLS.canal = await READ('canal');
  onp && onp('Loading the planner\'s measurements', .4);
  if (H.blobs.fields) { const fl = await READ('fields'); for (const k in F.sites) { const f = F.sites[k], n = f.dims[0] * f.dims[1] * f.dims[2]; FM[k] = {}; f.maps.forEach((name, i) => { FM[k][name] = decode16(fl, f.offset + i * 2 * n, f.dims[0], n); }); } }
  UP = H.arch ? unit(H.arch.up) : (() => { const c = unit([VM.matrix[0][2], VM.matrix[1][2], VM.matrix[2][2]]); return c[2] < 0 ? mul(c, -1) : c; })();
  if (H.arch) buildArch(H.arch); else if (P.arch && P.arch.pts && P.arch.pts.length >= 2) buildArch(archFromPoints(P.arch.pts));
  buildAxial(); if (hasArch()) glArch(); if (!H.canal) traceSdf(); glCanal(); glVolume('lo');
  $('#report').textContent = H.report || 'No automatic plan for this case.'; $('#greport').textContent = H.guide_report || 'No guide in this case.';
  // implants: the automatic plan, then the dentist's changes
  const removed = new Set(P.removed || []);
  for (const im of (H.plan.implants || [])) { const k = String(im.site_fdi); if (removed.has(k) || im.status === 'not-possible') continue;
    const ax = unit(sub(im.apex_lps, im.platform_lps)); AUTO[k] = {p: im.platform_lps.slice(), ax, lib: LIB.findIndex(s => s.ref === im.spec.reference && s.d === im.spec.diameter_mm && s.L === im.spec.length_mm)};
    if (AUTO[k].lib < 0) AUTO[k].lib = LIB.findIndex(s => s.d === im.spec.diameter_mm && s.L === im.spec.length_mm); }
  for (const [k, a] of Object.entries(P.added || {})) AUTO[k] = a;
  if (hasArch()) for (const k of Object.keys(AUTO)) { FR[k] = frameFor(k, AUTO[k]); S[k] = Object.assign({}, ZERO, {lib: AUTO[k].lib}, (P.imp || {})[k] || {}); }
  // intraoral scans
  onp && onp('Loading the intraoral scans', .6);
  for (const sc of (H.scans || [])) { try {
    let tri; if (sc.stl) tri = parseStl((await READ(sc.stl)).buffer); else { const m = H.meshes.items[sc.mesh], b = await READ('mesh_' + sc.mesh); tri = meshTriangles(b, m, H.meshes.scale); }
    const sp = (P.scans || {})[sc.name] || {}; SCANS.push({name: sc.name, tri, aligned: sc.aligned || !!sp.aligned, show: sc.aligned || !!sp.aligned}); } catch (e) { console.warn(e); } }
  if (SCANS.length) $('#tScan').hidden = false;
  for (const id of ['xs', 'ax', 'pano']) bindView(makePlaneView(id));
  bindUI();
  window.__S = () => ({keys: Object.keys(S), pose, site: st.site, res: st.res, worst, env, plane: () => hasArch() ? plane(V.xs) : null, scans: SCANS, jaw: JAW});
  window.__T = {clearances, evaluate, LIB: () => LIB, st, V, frameOf, glDraw, GLS, WL: () => WL, redraw, toScreen, toWorld, plane, ARC, AX, pick, setFocus, addImplant, removeImplant, planOut, reportHtml, P: () => P, S: () => S, AUTO: () => AUTO, canalTap, finishArch, archFromPoints};
  new ResizeObserver(() => redraw(false)).observe($('.work'));
  phoneMQ.addEventListener('change', layout);
  if (!hasArch()) { st.setup = {jaw: H.jaw || null, pts: []}; st.C = AX.ctr.slice(); }
  layout(); setupUI(); if (!hasArch()) $('#hint').hidden = true;
  const first = Object.keys(S).sort((a, b) => FDI_ORDER(a) - FDI_ORDER(b))[0];
  if (first) pick(first); else { if (hasArch()) st.C = AP(ARC.N >> 1); panel(); redraw(false); }
  setTimeout(() => $('#hint').classList.add('off'), 7000);
  window.__ready = true; if (window.init3d) window.init3d(H, READ);
  // full detail: the scanner's own voxels
  if (H.blobs.vol_hi && VM.bricks.length) {
    const sh = $('#sharp'), bar = sh.querySelector('s'); sh.hidden = false;
    try {
      if (Math.max(...VM.atlas) > GLS.maxTex) throw new Error('scan larger than this graphics card allows');
      const total = H.blobs.vol_hi.raw_length || 0, hi = await READ('vol_hi', got => { bar.style.width = (total ? Math.min(100, got / total * 100) : 50) + '%'; });
      if (VM.hi_layout === 'atlas') GLS.vol.hi = decode16(hi, 0, VM.atlas[0], VM.atlas[0] * VM.atlas[1] * VM.atlas[2]);
      else { const [aw, ah, ad] = VM.atlas, atlas = new Int16Array(aw * ah * ad);
        for (const b of VM.bricks) { const [bx, by, bz] = b.dims, d = decode16(hi, b.byte, bx, bx * by * bz); for (let z = 0; z < bz; z++) for (let y = 0; y < by; y++) atlas.set(d.subarray((z * by + y) * bx, (z * by + y + 1) * bx), ((z + b.at[2]) * ah + y + b.at[1]) * aw + b.at[0]); }
        GLS.vol.hi = atlas; }
      glVolume('hi'); for (const v of Object.values(V)) v.key = ''; redraw(false); sh.hidden = true;
    } catch (e) { sh.querySelector('span').textContent = 'Showing the preview only: ' + (e.message || e); bar.parentNode.remove(); }
  } else if (hasArch() && H.kind === 'scan') fullDetailAlongArch(archFromPoints(P.arch.pts));
  window.__full = true;
}
export function meshTriangles(b, m, scale){
  const pos = new Int16Array(b.buffer, b.byteOffset, m.nv * 3), ib = b.slice(m.nv * 6, m.nv * 6 + m.nf * 3 * (m.idx32 ? 4 : 2)), idx = m.idx32 ? new Uint32Array(ib.buffer) : new Uint16Array(ib.buffer), out = new Float32Array(m.nf * 9);
  for (let i = 0; i < idx.length; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = pos[idx[i] * 3 + c] / scale;
  return out;
}

function bindUI(){
  for (const el of $$('.vw')) el.addEventListener('click', e => { if (el.closest('.side') && !e.target.closest('.layers')) setFocus(el.dataset.v); });
  for (const b of $$('#nudge [data-n]')) { let t1 = 0, t2 = 0; const stop = () => { if (!t1) return; clearTimeout(t1); clearInterval(t2); t1 = 0; update(false); };
    b.addEventListener('pointerdown', e => { e.preventDefault(); hint(); nudge(b.dataset.n); t1 = setTimeout(() => { t2 = setInterval(() => nudge(b.dataset.n), 90); }, 350); });
    for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(ev, stop); }
  $('#size').onchange = e => { push(); S[st.site].lib = +e.target.value; update(false); };
  $('#undo').onclick = () => { if (!undo.length) return; restore(undo.pop()); st.follow = true; layout(); update(false); };
  $('#reset').onclick = () => { if (!S[st.site] || !changed(st.site)) return; push(); S[st.site] = Object.assign({}, ZERO, {lib: AUTO[st.site].lib}); st.follow = true; update(false); toast(`Site ${st.site} is back to ${AUTO[st.site].added ? 'where you placed it' : 'the automatic plan'}`); };
  $('#remove').onclick = () => removeImplant(st.site);
  $('#tWl').onclick = () => { st.wl = (st.wl + 1) % WL.length; toast('Contrast: ' + WL[st.wl][0].toLowerCase()); redraw(false); persist(); };
  $('#tFit').onclick = () => { const v = V[st.focus]; if (v) { v.zoom = 1; v.pan = [0, 0]; } st.follow = true; update(false); };
  $('#tMeasure').onclick = () => { st.tool = st.tool === 'measure' ? 'move' : 'measure'; setToolUI(); if (st.tool === 'measure') toast('Drag between two points to measure'); };
  $('#tCanal').onclick = () => { st.tool = st.tool === 'canal' ? 'move' : 'canal'; setToolUI(); if (st.tool === 'canal' && st.focus !== 'pano') setFocus('pano'); };
  $('#canalUndo').onclick = () => $('#undo').click();
  $('#canalClear').onclick = () => { const side = st.C && hasArch() ? canalSide(st.C) : 'right'; push(); P.canal[side] = []; canalChanged(); update(false); toast(`Canal on the patient's ${side} cleared`); };
  $('#canalDone').onclick = () => { st.tool = 'move'; setToolUI(); };
  $('#tScan').onclick = () => { st.scanOn = !st.scanOn; $('#tScan').setAttribute('aria-pressed', st.scanOn); if (st.scanOn) for (const s of SCANS) if (!s.aligned) toast(`${s.name} is not aligned to the CBCT; see Report > Intraoral scans`, 3500); redraw(false); persist(); };
  $('#tScan').setAttribute('aria-pressed', st.scanOn);
  $('#scrubR').addEventListener('input', e => { const t = e.target.value / 1000; st.follow = false; hint(); syncScrub.busy = true;
    if (st.focus === 'xs') { const i0 = xsIndex(), h = dot(sub(st.C, AP(i0)), ARC.up), i = clamp(Math.round(t * ARC.L / ARC.step), 0, ARC.N - 1); st.C = add(AP(i), mul(ARC.up, h)); st.xi = i; $('#scrubT').textContent = (i * ARC.step).toFixed(1) + ' mm'; }
    else { const h = dot(sub(st.C, AX.ctr), UP), h2 = AX.hi - t * (AX.hi - AX.lo); st.C = add(st.C, mul(UP, h2 - h)); $('#scrubT').textContent = (AX.hi - h2).toFixed(1) + ' mm'; }
    redraw(true); });
  $('#scrubR').addEventListener('change', () => { syncScrub.busy = false; });
  for (const ev of ['pointerup', 'pointercancel', 'blur']) $('#scrubR').addEventListener(ev, () => { syncScrub.busy = false; });
  $('#repB').onclick = () => { scanList(); $('#caseNotes').value = P.notes || ''; $('#sheet').classList.add('on'); };
  $('#closeS').onclick = () => $('#sheet').classList.remove('on');
  $('#sheet').onclick = e => { if (e.target.id === 'sheet') $('#sheet').classList.remove('on'); };
  $('#caseNotes').oninput = e => { P.notes = e.target.value; persist(); };
  $('#exportB').onclick = exportSheet;
  $('#closeX').onclick = () => $('#exportS').classList.remove('on');
  $('#exportS').onclick = e => { if (e.target.id === 'exportS') $('#exportS').classList.remove('on'); };
  $('#addImp').onclick = openAdd;
  $('#addFirst').onclick = openAdd;
  $('#closeA').onclick = () => $('#addS').classList.remove('on');
  $('#addS').onclick = e => { if (e.target.id === 'addS') $('#addS').classList.remove('on'); };
  $('#cname').onclick = () => { const el = $('#cname'); el.contentEditable = 'true'; el.focus(); document.getSelection().selectAllChildren(el); };
  $('#cname').onblur = async () => { const el = $('#cname'); el.contentEditable = 'false'; const n = el.textContent.trim(); if (n && n !== REC.name) { REC.name = n; await putCase(REC); toast('Renamed'); } else el.textContent = REC.name; };
  $('#cname').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); e.target.blur(); } };
  document.addEventListener('keydown', e => { hint();
    if (e.target.matches('select,input,textarea,[contenteditable=true]') || e.metaKey || e.ctrlKey || e.altKey) return;
    const m = {ArrowLeft: 'lf', ArrowRight: 'rt', ArrowUp: 'up', ArrowDown: 'dn', '[': 'rl', ']': 'rr'}[e.key];
    if (m && S[st.site]) { e.preventDefault(); nudge(m); clearTimeout(nudge.t); nudge.t = setTimeout(() => update(false), 200); return; }
    const keys = Object.keys(S).sort((a, b) => FDI_ORDER(a) - FDI_ORDER(b));
    if (/^[1-9]$/.test(e.key) && keys[+e.key - 1]) pick(keys[+e.key - 1]);
    else if (e.key === 'm' || e.key === 'M') $('#tMeasure').click();
    else if (e.key === 'z' || e.key === 'Z') $('#undo').click(); else if (e.key === 'r' || e.key === 'R') $('#reset').click();
    else if (e.key === 'Tab' && !e.target.closest('button,select')) { e.preventDefault(); const o = ['xs', 'pano', 'ax', '3d']; setFocus(o[(o.indexOf(st.focus) + 1) % 4]); }
    else if (e.key === 'Escape') { for (const s of $$('.sheet')) s.classList.remove('on'); if (st.tool !== 'move') { st.tool = 'move'; setToolUI(); } }
  });
}
function scanList(){
  const el = $('#scanList'); if (!SCANS.length) { el.innerHTML = '<p>No intraoral scans in this case. Drop an STL file on this page to add one.</p>'; return; }
  el.innerHTML = SCANS.map((s, i) => `<div class="scanrow"><b>${esc(s.name)}</b> <span>${s.aligned ? 'aligned to the CBCT' + ((H.scans || []).find(x => x.name === s.name && x.aligned) ? ' by the desktop planner' : ' (as you confirmed)') : 'not aligned'}</span>
    ${!s.aligned ? `<button class="txt" data-al="${i}">It is already aligned to this CBCT</button>` : ''}</div>`).join('') +
    `<p>The browser shows a scan only when it is already in the CBCT's coordinates (the desktop planner aligns scans automatically and puts them in the case file). An unaligned scan from the intraoral scanner needs the desktop planner's alignment first.</p>`;
  for (const b of el.querySelectorAll('[data-al]')) b.onclick = () => { const s = SCANS[+b.dataset.al]; s.aligned = true; s.show = true; P.scans = P.scans || {}; P.scans[s.name] = {aligned: true}; st.scanOn = true; $('#tScan').setAttribute('aria-pressed', true); scanList(); redraw(false); persist(); };
}
export async function addScanFiles(files){
  for (const f of files) { const tri = parseStl(await f.arrayBuffer()), i = (H.scans || []).length, key = 'stl' + i;
    const {putBlobs} = await import('./caseio.js'); await putBlobs(REC.id, {['stl/' + i]: f}); H.blobs[key] = {store: 'stl/' + i, encoding: 'raw'}; H.scans = (H.scans || []).concat([{stl: key, name: f.name.replace(/\.stl$/i, ''), aligned: false}]);
    SCANS.push({name: f.name.replace(/\.stl$/i, ''), tri, aligned: false, show: false}); }
  await putCase(REC); $('#tScan').hidden = false; toast('Scan added. Open Report > Intraoral scans to confirm its alignment.', 3500);
}
function openAdd(){
  if (!hasArch()) return; const i = xsIndex(), sug = toothAt(i), list = JAW === 'upper' ? FDI_UPPER : FDI_LOWER;
  $('#addTeeth').innerHTML = list.map(n => `<button class="chip${n === sug ? ' on' : ''}${S[String(n)] ? ' used' : ''}" data-t="${n}"${S[String(n)] ? ' disabled' : ''}>${n}</button>`).join('');
  let chosen = S[String(sug)] ? list.find(n => !S[String(n)]) : sug;
  const sizes = () => { const cap = maxDiameter(chosen), def = defaultSize(chosen); $('#addSize').innerHTML = LIB.map((s, i) => [s, i]).filter(([s]) => s.L >= 8 && s.L <= 16).map(([s, i]) => `<option value="${i}"${i === def ? ' selected' : ''}>GM Helix ${sizeName(s)}${s.d > cap ? ' (over cap)' : ''}</option>`).join(''); };
  for (const b of $$('#addTeeth [data-t]')) b.onclick = () => { chosen = +b.dataset.t; for (const x of $$('#addTeeth .chip')) x.classList.toggle('on', x === b); sizes(); };
  sizes(); $('#addGo').onclick = () => { $('#addS').classList.remove('on'); addImplant(chosen, +$('#addSize').value); };
  $('#addWhere').textContent = `It goes where the crosshair is (${(i * ARC.step).toFixed(1)} mm along the arch, near tooth ${sug}), pointing straight ${JAW === 'upper' ? 'up' : 'down'}. Drag it into place after.`;
  $('#addS').classList.add('on');
}
