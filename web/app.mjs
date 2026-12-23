// app.mjs -- the browser demo: MuJoCo (WASM) + the policy (onnxruntime-web) in sim.mjs, drawn with three.js.
// Tap the floor: Chhaya walks there. Tap Chhaya: a push. Why the page looks and works the way it does: docs/DEMO.md
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/mujoco.js';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs';
import { createSim, goToAxes } from './sim.mjs';
import { ROOM, furnish } from './room.mjs';

const $ = id => document.getElementById(id), say = t => { $('progress').textContent = t; };
const KEYS = { up: [1, 0, 0], down: [-1, 0, 0], left: [0, 0, 1], right: [0, 0, -1], sleft: [0, 1, 0], sright: [0, -1, 0], stop: [0, 0, 0] };

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1;                     // GitHub Pages sends no cross-origin isolation headers
const load = async p => { const r = await fetch(p); if (!r.ok) throw new Error(`${p}: ${r.status}`); return new Uint8Array(await r.arrayBuffer()); };
const mujoco = await loadMujoco();
say('Building Chhaya…');
const sim = await createSim(mujoco, load);
say('Loading how Chhaya walks…');
const session = await ort.InferenceSession.create('assets/policy.onnx', { executionProviders: ['wasm'] });
const policy = async o => (await session.run({ obs: new ort.Tensor('float32', sim.norm(o), [1, o.length]) })).action.data;

// ---- picture ----
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;
$('stage').append(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(34, 1, 0.05, 20);
camera.up.set(0, 0, 1); camera.position.set(1.55, -1.35, .78);            // from the front, a little to its right (the robot faces +x)
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, .25); controls.enableDamping = true; controls.enablePan = false; controls.maxPolarAngle = Math.PI * .485; controls.minDistance = .7; controls.maxDistance = 3.4;
furnish(scene, renderer);

// ---- the robot: one three.js mesh per visible MuJoCo geom, posed from geom_xpos / geom_xmat ----
const { m, d } = sim, geoms = [], surfaces = {};
const { mesh_face, mesh_facenormal, mesh_vert, mesh_normal } = m;
const surface = c => surfaces[[...c]] ??= new THREE.MeshPhysicalMaterial(c[0] > .8 ? { color: '#f1efea', roughness: .5, clearcoat: .15, clearcoatRoughness: .5 }      // printed parts
  : { color: new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace), roughness: .38, clearcoat: .3, clearcoatRoughness: .3 });
for (let g = 0; g < m.ngeom; g++) {
  const type = m.geom_type[g], s = m.geom_size.subarray(3 * g, 3 * g + 3);
  if (m.geom_group[g] > 2 || type === 0) continue;                        // collision-only geoms, the MuJoCo floor
  const mat = m.geom_matid[g], c = mat >= 0 ? m.mat_rgba.subarray(4 * mat, 4 * mat + 4) : m.geom_rgba.subarray(4 * g, 4 * g + 4);
  if (c[3] < 0.05) continue;
  let geo;
  if (type === 7) {                                                       // mesh
    const id = m.geom_dataid[g], v0 = m.mesh_vertadr[id], f0 = m.mesh_faceadr[id], nf = m.mesh_facenum[id];
    const a0 = m.mesh_normaladr[id], P = new Float32Array(9 * nf), N = new Float32Array(9 * nf);      // MuJoCo's own normals: round parts smooth, edges sharp
    for (let k = 0; k < 3 * nf; k++) for (let j = 0, v = 3 * (v0 + mesh_face[3 * f0 + k]), n = 3 * (a0 + mesh_facenormal[3 * f0 + k]); j < 3; j++) { P[3 * k + j] = mesh_vert[v + j]; N[3 * k + j] = mesh_normal[n + j]; }
    geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(P, 3)); geo.setAttribute('normal', new THREE.BufferAttribute(N, 3));
  } else if (type === 6) geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
  else if (type === 2) geo = new THREE.SphereGeometry(s[0], 24, 16);
  else if (type === 5) geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2);
  else if (type === 3) geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2);
  else continue;
  const mesh = new THREE.Mesh(geo, surface(c));
  mesh.castShadow = mesh.receiveShadow = true; mesh.matrixAutoUpdate = false;
  scene.add(mesh); geoms.push([g, mesh]);
}
const pose = () => {
  for (const [g, mesh] of geoms) {
    const p = d.geom_xpos.subarray(3 * g, 3 * g + 3), r = d.geom_xmat.subarray(9 * g, 9 * g + 9);
    mesh.matrix.set(r[0], r[1], r[2], p[0], r[3], r[4], r[5], p[1], r[6], r[7], r[8], p[2], 0, 0, 0, 1);
  }
};

// ---- footprints: where each foot came down, the last 16 ----
const FEET = ['l_foot_link_1', 'r_foot_link_1'].map(n => m.body(n).id), prints = [], lifted = [false, false], down = [true, true];
const soleGeo = new THREE.CircleGeometry(1, 28).scale(.045, .022, 1);
for (let i = 0; i < 16; i++) { const o = new THREE.Mesh(soleGeo, new THREE.MeshBasicMaterial({ color: '#372f5c', transparent: true, opacity: 0, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 })); o.position.z = .0008; scene.add(o); prints.push(o); }
let printNo = 0; const soles = FEET.map(b => {                            // the lowest corners of each foot: its feet lift only 2 to 6 mm, so the middle of the foot is not enough
  const [g, mesh] = geoms.find(([g]) => m.geom_bodyid[g] === b), P = mesh.geometry.attributes.position.array, r = d.geom_xmat.slice(9 * g, 9 * g + 9), seen = new Map();
  for (let i = 0; i < P.length; i += 3) seen.set([P[i], P[i + 1], P[i + 2]].join(), [P[i], P[i + 1], P[i + 2]]);
  const z = p => r[6] * p[0] + r[7] * p[1] + r[8] * p[2], all = [...seen.values()], low = Math.min(...all.map(z)), corners = all.filter(p => z(p) < low + .006);
  return { g, corners, mid: [0, 1, 2].map(k => corners.reduce((s, p) => s + p[k], 0) / corners.length) };
});
function steps() {
  soles.forEach(({ g, corners, mid }, k) => {
    const p = d.geom_xpos.subarray(3 * g, 3 * g + 3), r = d.geom_xmat.subarray(9 * g, 9 * g + 9), at = (c, i) => p[i] + r[3 * i] * c[0] + r[3 * i + 1] * c[1] + r[3 * i + 2] * c[2];
    let z = 1; for (const c of corners) z = Math.min(z, at(c, 2));
    down[k] = z < .0008; if (z > .0013) lifted[k] = true;
    if (down[k] && lifted[k]) { lifted[k] = false; const o = prints[printNo++ % prints.length]; o.position.x = at(mid, 0); o.position.y = at(mid, 1); o.rotation.z = Math.atan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]), 1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2)); o.material.opacity = .36; }
  });
  prints.forEach(o => { o.material.opacity *= .9985; });
}

// ---- what the visitor asks for ----
const marker = new THREE.Mesh(new THREE.RingGeometry(.034, .046, 48), new THREE.MeshBasicMaterial({ color: '#f2a33a' })); marker.position.z = .0015; marker.visible = false; scene.add(marker);
let axes = [0, 0, 0], target = null, press = null, following = false, held = null, note = '', noteEnd = 0, fallen = 0;
const tell = (t, ms = 2200) => { note = t; noteEnd = performance.now() + ms; };
const keep = v => Math.min(Math.max(v, -ROOM.walk), ROOM.walk);
const goTo = (x, y) => { target = [keep(x), keep(y)]; held = null; marker.position.set(...target, .0015); marker.visible = true; };
const stop = () => { axes = [0, 0, 0]; target = held = null; marker.visible = false; };
const ray = new THREE.Raycaster(), ground = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), touches = new Set();
const aim = e => ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), camera);
const spot = e => { aim(e); const h = ray.ray.intersectPlane(ground, new THREE.Vector3()); return h && h.distanceTo(camera.position) < 8 ? h : null; };
function shove(a = Math.random() * 2 * Math.PI) {                         // training pushes up to 0.3 m/s; at 0.2 it caught itself in 96 of 96 tries, right after stopping too
  if (fallen) return;
  d.qvel[0] += .2 * Math.cos(a); d.qvel[1] += .2 * Math.sin(a); tell('Pushed: steps to catch itself');
}
const canvas = renderer.domElement;
canvas.addEventListener('pointerdown', e => { touches.add(e.pointerId); press = touches.size === 1 ? [e.clientX, e.clientY] : null; });
canvas.addEventListener('pointermove', e => { if (following && (e.pointerType === 'mouse' || touches.size)) { const h = spot(e); if (h) goTo(h.x, h.y); } });
for (const n of ['pointerup', 'pointercancel']) addEventListener(n, e => touches.delete(e.pointerId));
canvas.addEventListener('pointerup', e => {
  if (!press || Math.hypot(e.clientX - press[0], e.clientY - press[1]) > 8) return;      // a drag, not a tap
  aim(e);
  if (ray.intersectObjects(geoms.map(g => g[1])).length) { const v = camera.getWorldDirection(new THREE.Vector3()); return shove(Math.atan2(v.y, v.x)); }
  const h = spot(e); if (h) goTo(h.x, h.y);
});
const toggle = (id, on) => $(id).setAttribute('aria-pressed', on);
$('push').onclick = () => shove();
$('follow').onclick = () => { following = !following; toggle('follow', following); controls.enableRotate = !following; if (!following) stop(); else tell('Follows your finger or mouse', 3500); };
$('steer').onclick = () => { $('pad').hidden = !$('pad').hidden; toggle('steer', !$('pad').hidden); if (!$('pad').hidden && !$('feel').hidden && innerWidth < 641) sense(); };
const sense = () => { $('feel').hidden = !$('feel').hidden; toggle('sense', !$('feel').hidden); if (!$('feel').hidden && !$('pad').hidden && innerWidth < 641) $('steer').onclick(); resize(); };
$('sense').onclick = $('feelclose').onclick = sense;
const drive = k => { target = null; marker.visible = false; held = k; axes = KEYS[k]; };
for (const b of document.querySelectorAll('[data-k]')) {
  b.addEventListener('pointerdown', () => drive(b.dataset.k)); for (const n of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(n, () => held === b.dataset.k && stop());
  b.addEventListener('keydown', e => { if (e.key === 'Enter') drive(b.dataset.k); }); b.addEventListener('keyup', () => held && stop()); b.addEventListener('contextmenu', e => e.preventDefault());
}
const KB = { ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right', ',': 'sleft', '.': 'sright' };
addEventListener('keydown', e => { if (KB[e.key] && !$('about').open) { e.preventDefault(); drive(KB[e.key]); } });
addEventListener('keyup', e => { if (KB[e.key] && held === KB[e.key]) stop(); });
addEventListener('blur', () => held && stop());
$('info').onclick = () => $('about').showModal(); $('close').onclick = () => $('about').close(); $('about').onclick = e => { if (e.target === $('about')) $('about').close(); };

// ---- one sentence about what it does ----
const SAYS = { up: 'Walks forward', down: 'Walks backward', left: 'Turns left', right: 'Turns right', sleft: 'Steps left', sright: 'Steps right' };
const HINT = 'Tap the floor and it walks there. Tap Chhaya to push it.';
function sentence() {
  if (fallen) return 'Fell over. Gets a new start.';
  if (performance.now() < noteEnd) return note;
  if (held) return SAYS[held];
  if (target) { const [x, y] = sim.pose(), l = Math.hypot(target[0] - x, target[1] - y); return `${following ? 'Follows you' : 'Walks to your spot'}: ${(100 * l).toFixed(0)} cm`; }
  return HINT;
}

// ---- senses: lean, feet on the floor, what the network asks of the joints ----
const past = []; let asked = new Float32Array(20);
function plot() {
  const c = $('plot'), k = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight; if (c.width !== W * k) { c.width = W * k; c.height = H * k; }
  const g = c.getContext('2d'); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H); g.font = '14px Mukta, sans-serif'; g.textBaseline = 'middle';
  const word = (t, x, y, col = '#5b556e', al = 'left') => { g.fillStyle = col; g.textAlign = al; g.fillText(t, x, y); }, bar = (x, y, w, h, col) => { g.fillStyle = col; g.fillRect(x, y, w, h); };
  const [w, x, y, z] = d.qpos.subarray(3, 7), pitch = Math.asin(Math.max(-1, Math.min(1, 2 * (w * y - z * x)))) * 57.3, roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) * 57.3;
  g.strokeStyle = '#d6d2de'; g.lineWidth = 1.5; for (const r of [12, 24]) { g.beginPath(); g.arc(28, 28, r, 0, 7); g.stroke(); }
  g.fillStyle = '#372f5c'; g.beginPath(); g.arc(28 - Math.max(-24, Math.min(24, 2.4 * -roll)), 28 - Math.max(-24, Math.min(24, 2.4 * pitch)), 5, 0, 7); g.fill();
  word('Lean', 66, 18); word(`${Math.hypot(pitch, roll).toFixed(1)}°`, 66, 38, '#221d38');
  word('Speed', 150, 18); word(`${Math.hypot(d.qvel[0], d.qvel[1]).toFixed(2)} m/s`, 150, 38, '#221d38');
  word('Feet on the floor, last 4 seconds', 0, 72);
  ['L', 'R'].forEach((n, i) => { const Y = 86 + 17 * i; word(n, 0, Y + 6, '#221d38'); bar(18, Y, W - 18, 12, '#eceaf0'); past.forEach((p, t) => p[i] && bar(18 + (t + 200 - past.length) * (W - 18) / 200, Y, (W - 18) / 200 + .5, 12, i ? '#7d6fc0' : '#372f5c')); });
  word('What the network asks of its 20 joints', 0, 140);
  const s = (W + 3) / 20, mid = 184; bar(0, mid, W, 1, '#d6d2de'); asked.forEach((v, i) => { const h = 28 * Math.max(-1, Math.min(1, v)); bar(i * s, h > 0 ? mid - h : mid, s - 3, Math.abs(h) + 1, i < 12 ? '#372f5c' : '#7d6fc0'); });
  word('legs', 0, 224); word('arms', 12 * s, 224);
}

// ---- 50 Hz control loop (sim time follows the wall clock, at most 4 steps per tick) + render loop ----
let obs = sim.reset(), simT = performance.now(), busy = false;
function getUp() { const [x, y] = sim.pose(); obs = sim.reset(); d.qpos[0] = keep(x); d.qpos[1] = keep(y); mujoco.mj_forward(m, d); lifted.fill(false); fallen = 0; stop(); }      // the network never sees x and y
setInterval(async () => {
  if (busy) return;
  busy = true;
  for (let n = 0; n < 4 && simT < performance.now(); n++, simT += sim.STEP_DT * 1000) {
    if (fallen && performance.now() - fallen > 1600) getUp();
    if (target) axes = goToAxes(...sim.pose(), ...target);
    if (target && axes.every(v => v === 0)) { target = null; marker.visible = false; if (!following) tell('Here it is'); }
    const [x, y, yaw] = sim.pose(), out = held && Math.max(Math.abs(x), Math.abs(y)) > ROOM.walk + .15 && (x * Math.cos(yaw) + y * Math.sin(yaw)) * axes[0] + (y * Math.cos(yaw) - x * Math.sin(yaw)) * axes[1] > 0;
    sim.axesToCommand(...(out ? [0, 0, axes[2]] : axes));                 // the wall ends the walk
    asked = await policy(obs); obs = sim.step(asked); steps();
    past.push([...down]); if (past.length > 200) past.shift();
    if (sim.fell && !fallen) fallen = performance.now();
  }
  simT = Math.max(simT, performance.now() - 100);                         // drop time we could not keep up with
  busy = false;
}, 10);

const resize = () => {
  renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight;
  camera.fov = camera.aspect < 1 ? 50 : 34;                               // portrait phones: keep the robot and floor in view
  camera.setViewOffset(innerWidth, innerHeight, 0, innerWidth < 641 && !$('feel').hidden ? innerHeight * .2 : 0, innerWidth, innerHeight);      // the open panel must not hide the legs
};
addEventListener('resize', resize); resize();
const look = new THREE.Vector3(); let shown = 0;
renderer.setAnimationLoop(now => {
  pose();
  const [x, y] = sim.pose();
  look.set(x, y, .25).sub(controls.target).multiplyScalar(.08);           // follow the robot, keep the view angle
  controls.target.add(look); camera.position.add(look);
  controls.update();
  renderer.render(scene, camera);
  if (now - shown > 100) { shown = now; const t = sentence(); if ($('status').textContent !== t) $('status').textContent = t; if (!$('feel').hidden) plot(); }
});
$('loading').style.opacity = 0; setTimeout(() => $('loading').remove(), 500);
setTimeout(() => { if (!target && !held && !printNo) goTo(.25, .5); }, 1500);      // the first steps come by themselves
Object.assign(window, { demo: { sim, goTo, shove, camera, controls, scene, renderer } });
