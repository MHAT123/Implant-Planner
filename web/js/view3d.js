// 3D view: bone, teeth and canal surfaces from the planner, the guide, intraoral scans, implants and the cross-section plane.
import * as THREE from 'three';
import { OrbitControls } from '../lib/OrbitControls.js';
import { RoomEnvironment } from '../lib/RoomEnvironment.js';
let started = false;
window.init3d = async function(H, READ){
  if (started || !H) return; started = true;
  const host = document.getElementById('v-3d');
  const r = new THREE.WebGLRenderer({antialias: true}); r.setPixelRatio(Math.min(2.5, window.devicePixelRatio || 1)); r.setClearColor(0x000000);
  r.toneMapping = THREE.ACESFilmicToneMapping;
  r.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;touch-action:none'; host.prepend(r.domElement);
  const scene = new THREE.Scene(), pm = new THREE.PMREMGenerator(r); scene.environment = pm.fromScene(new RoomEnvironment(), .04).texture;
  const cam = new THREE.PerspectiveCamera(26, 1, 1, 3000); cam.up.set(0, 0, 1);
  const key = new THREE.DirectionalLight(0xffffff, 1.5); cam.add(key); key.position.set(60, 120, 80); scene.add(cam);
  const ctl = new OrbitControls(cam, r.domElement); ctl.enableDamping = true; ctl.dampingFactor = .12;
  const groups = {bone: [], teeth: [], canal: [], implants: [], guide: [], plane: [], scans: []};
  const mats = {
    bone: new THREE.MeshStandardMaterial({color: 0xE9DFCB, roughness: .7, metalness: 0, transparent: true, opacity: .42, depthWrite: false, side: THREE.DoubleSide}),
    teeth: new THREE.MeshStandardMaterial({color: 0xF4EEE0, roughness: .38, metalness: 0}),
    canal: new THREE.MeshStandardMaterial({color: 0xFFB23E, roughness: .5, emissive: 0x4a2c00}),
    guide: new THREE.MeshStandardMaterial({color: 0x7FC4E0, roughness: .55, transparent: true, opacity: .6, depthWrite: false}),
    scans: new THREE.MeshStandardMaterial({color: 0xC9A2FF, roughness: .6, transparent: true, opacity: .55, depthWrite: false, side: THREE.DoubleSide})};
  const M = H.meshes || {items: {}};
  async function mesh(name, grp, order){
    const m = M.items[name]; if (!m || !H.blobs['mesh_' + name]) return;
    const B = await READ('mesh_' + name), pos = new Int16Array(B.buffer, B.byteOffset, m.nv * 3), f = new Float32Array(m.nv * 3); for (let i = 0; i < f.length; i++) f[i] = pos[i] / M.scale;
    const ib = B.slice(m.nv * 6, m.nv * 6 + m.nf * 3 * (m.idx32 ? 4 : 2)), idx = m.idx32 ? new Uint32Array(ib.buffer) : new Uint16Array(ib.buffer);
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(f, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals();
    const o = new THREE.Mesh(g, mats[grp]); o.renderOrder = order; scene.add(o); groups[grp].push(o);
  }
  try { await mesh('canal', 'canal', 1); await mesh('teeth', 'teeth', 2); await mesh('bone', 'bone', 5); await mesh('mandible', 'bone', 5); await mesh('guide', 'guide', 6); }
  catch (e) { const ld = document.getElementById('v3load'); if (ld) ld.textContent = 'Could not load the 3D models'; }
  groups.guide.forEach(o => o.visible = false);
  const has = n => groups[n].length > 0;
  const ld = document.getElementById('v3load'); if (ld) ld.remove();
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({color: 0x56B6DC, transparent: true, opacity: .13, side: THREE.DoubleSide, depthWrite: false}));
  plane.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)), new THREE.LineBasicMaterial({color: 0x56B6DC, transparent: true, opacity: .75})));
  plane.renderOrder = 7; scene.add(plane); groups.plane.push(plane);
  const COL = {ok: 0xC3CAD2, warn: 0xF2A93B, bad: 0xF2575C}, cache = {}, imp = {}, Y = new THREE.Vector3(0, 1, 0), scanObj = {};
  function geo(s, env){ if (!cache[s.ref + s.d + s.L]) { const pts = [new THREE.Vector2(0, 0)]; for (let z = 0; z <= s.L + 1e-9; z += .1) { const th = z > .8 && (z % .8) < .4 ? .16 : 0; pts.push(new THREE.Vector2(Math.max(.2, env(s, Math.min(z, s.L)) - th), z)); } pts.push(new THREE.Vector2(0, s.L)); cache[s.ref + s.d + s.L] = new THREE.LatheGeometry(pts, 56); } return cache[s.ref + s.d + s.L]; }
  const btn = n => document.querySelector(`.layers [data-m=${n}]`), shown = n => btn(n).getAttribute('aria-pressed') === 'true';
  for (const n of ['bone', 'teeth', 'canal', 'guide']) btn(n).hidden = !has(n);
  window.set3d = () => {
    const {keys, pose, site, res, worst, env, plane: pl, scans} = window.__S();
    for (const k of Object.keys(imp)) if (!keys.includes(k)) { scene.remove(imp[k]); groups.implants.splice(groups.implants.indexOf(imp[k]), 1); delete imp[k]; }
    for (const k of keys) { const q = pose(k);
      if (!imp[k]) { imp[k] = new THREE.Mesh(geo(q.s, env), new THREE.MeshStandardMaterial({metalness: .9, roughness: .28})); scene.add(imp[k]); groups.implants.push(imp[k]); if (!has('teeth') && !groups.scans.length) setTimeout(refit, 0); }
      const o = imp[k]; o.geometry = geo(q.s, env); o.material.color.setHex(COL[worst(res[k])]); o.material.emissive.setHex(k === site ? 0x0d2a35 : 0);
      o.position.set(q.p[0], q.p[1], q.p[2]); o.quaternion.setFromUnitVectors(Y, new THREE.Vector3(q.ax[0], q.ax[1], q.ax[2])); o.visible = shown('implants'); }
    for (const s of scans) { if (!s.aligned) continue; if (!scanObj[s.name]) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(s.tri, 3)); g.computeVertexNormals();
        const o = new THREE.Mesh(g, mats.scans); o.renderOrder = 4; scene.add(o); groups.scans.push(o); scanObj[s.name] = o; btn('scans').hidden = false; refit(); }
      scanObj[s.name].visible = shown('scans'); }
    const P = pl(); if (!P) { plane.visible = false; return; }
    const U = new THREE.Vector3(...P.U), Vd = new THREE.Vector3(...P.Vd), N = new THREE.Vector3().crossVectors(U, Vd);
    plane.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(U, Vd.clone().negate(), N)); plane.scale.set(P.w, P.h, 1);
    plane.position.set(P.O[0], P.O[1], P.O[2]); plane.visible = shown('plane');
  };
  let c = new THREE.Vector3(), sz = 80;
  function refit(){ const box = new THREE.Box3(); for (const g of ['teeth', 'scans', 'implants', 'bone']) { groups[g].forEach(o => box.expandByObject(o)); if (!box.isEmpty()) break; }
    if (box.isEmpty()) { const P = window.__S().plane(); if (P) box.setFromCenterAndSize(new THREE.Vector3(...P.O), new THREE.Vector3(60, 60, 30)); else return; }
    c = box.getCenter(new THREE.Vector3()); sz = Math.max(30, box.getSize(new THREE.Vector3()).length()); front(); }
  const front = () => { ctl.target.copy(c); cam.position.set(c.x, c.y - sz * 2.0, c.z + sz * .9); ctl.update(); };
  window.set3d(); refit();
  host.addEventListener('dblclick', front);
  for (const b of document.querySelectorAll('.layers [data-m]')) b.onclick = e => { e.stopPropagation(); const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', on); groups[b.dataset.m].forEach(o => o.visible = on); if (b.dataset.m === 'implants' || b.dataset.m === 'scans') window.set3d(); };
  window.resize3d = () => { const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return; r.setSize(w, h, false); cam.aspect = w / h; cam.zoom = Math.min(1, w / h / 1.15); cam.updateProjectionMatrix(); };
  new ResizeObserver(window.resize3d).observe(host); window.resize3d();
  (function loop(){ requestAnimationFrame(loop); if (!host.clientWidth || host.closest('#views')) return; ctl.enabled = !!host.closest('.focus'); ctl.update(); r.render(scene, cam); })();
  window.__3d = true;
};
if (window.__ready && window.__D) window.init3d(window.__D, window.__READ);
