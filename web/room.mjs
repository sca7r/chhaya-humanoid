// room.mjs -- the room Chhaya walks in: wooden floor, walls, a window with low sun, and a printer corner that shows how small Chhaya is.
// Only for the eye: the physics knows just a flat floor, so ROOM.walk keeps targets away from walls and furniture.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export const ROOM = { half: 2.6, high: 2.3, walk: 1.75 };          // m: half the room's width, its height, how far out Chhaya may be sent
const small = matchMedia('(max-width: 820px), (pointer: coarse)').matches;
const std = o => new THREE.MeshStandardMaterial(o);

function planks() {                                                 // 2 m of oak floor, boards of 125 mm
  const n = small ? 1024 : 2048, c = document.createElement('canvas'), g = c.getContext('2d'); c.width = c.height = n;
  let s = 11; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647, w = n / 16;
  for (let i = 0; i < 16; i++) for (let y = -rnd() * n * .6; y < n;) {
    const len = n * (.45 + rnd() * .35), l = 36 + rnd() * 8, x = i * w;
    g.save(); g.beginPath(); g.rect(x, y, w, len); g.clip();
    g.fillStyle = `hsl(${27 + rnd() * 5} ${19 + rnd() * 6}% ${l}%)`; g.fillRect(x, y, w, len);
    for (let k = 0; k < 26; k++) {                                  // grain
      let q = x + rnd() * w, a = rnd() * 6; g.strokeStyle = `hsl(24 26% ${l - 14}% / ${.05 + rnd() * .16})`; g.lineWidth = n / 2048 * (.6 + rnd() * 2.2); g.beginPath(); g.moveTo(q, y);
      for (let t = y; t < y + len; t += n / 40) g.lineTo(q + Math.sin(t / n * 14 + a) * w * .05, t); g.stroke();
    }
    g.fillStyle = 'rgb(38 22 12 / .55)'; g.fillRect(x, y, w, n / 900); g.fillRect(x, y, n / 1100, len); g.restore(); y += len;
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(ROOM.half, ROOM.half); t.anisotropy = 8; return t;
}

export function furnish(scene, renderer) {
  const { half: H, high: Z } = ROOM, add = (geo, mat, x, y, z, solid = true) => { const o = new THREE.Mesh(geo, mat); o.position.set(x, y, z); o.castShadow = solid; o.receiveShadow = true; scene.add(o); return o; };
  const box = (sx, sy, sz, mat, x, y, z) => add(new THREE.BoxGeometry(sx, sy, sz), mat, x, y, z);
  scene.background = new THREE.Color('#cfc8be');
  const light = () => { const p = new THREE.PMREMGenerator(renderer), q = new RoomEnvironment(); scene.environment?.dispose(); scene.environment = p.fromScene(q, .04).texture; p.dispose(); };
  light(); renderer.domElement.addEventListener('webglcontextrestored', light); scene.environmentIntensity = .38; scene.environmentRotation.x = Math.PI / 2;

  const floor = add(new THREE.PlaneGeometry(2 * H, 2 * H), std({ map: planks(), roughness: .62 }), 0, 0, 0, false);
  const wall = std({ color: '#dcd6cc', roughness: .95 }), trim = std({ color: '#f3f0ea', roughness: .6 });
  // walls face inwards, so the one between camera and room disappears
  const plane = (w, h, mat, x, y, z, turn) => { const o = add(new THREE.PlaneGeometry(w, h), mat, x, y, z, false); o.quaternion.setFromEuler(new THREE.Euler(0, 0, turn)).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2)); return o; };
  for (const [x, y, turn] of [[0, H, 0], [H, 0, -Math.PI / 2], [0, -H, Math.PI]]) { plane(2 * H, Z, wall, x, y, Z / 2, turn); plane(2 * H, .09, trim, x * .997, y * .997, .045, turn); }

  // the wall with the window: one shape with holes; an unseen twin throws the shadow from both sides
  const shape = new THREE.Shape([[-H, 0], [H, 0], [H, Z], [-H, Z]].map(p => new THREE.Vector2(...p))), panes = [];
  for (const x of [-1.15, -.41, .33]) for (const z of [.55, 1.27]) { const h = new THREE.Path([[x, z], [x, z + .66], [x + .68, z + .66], [x + .68, z]].map(p => new THREE.Vector2(...p))); shape.holes.push(h); panes.push([x + .34, z + .33]); }
  const face = new THREE.ShapeGeometry(shape), west = add(face, wall, -H, 0, 0, false); west.quaternion.setFromEuler(new THREE.Euler(0, 0, Math.PI / 2)).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2));
  const twin = new THREE.Mesh(face, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, colorWrite: false, depthWrite: false })); twin.material.shadowSide = THREE.DoubleSide; twin.position.copy(west.position); twin.quaternion.copy(west.quaternion); twin.castShadow = true; scene.add(twin);
  const sky = new THREE.MeshBasicMaterial({ color: '#fff4dc' });
  for (const [y, z] of panes) { const o = new THREE.Mesh(new THREE.PlaneGeometry(.68, .66), sky); o.position.set(-H - .02, y, z); o.quaternion.copy(west.quaternion); scene.add(o); }

  // printer corner: a bench, a 3D printer, two spools
  const wood = std({ color: '#b98d5e', roughness: .7 }), dark = std({ color: '#25242b', roughness: .5, metalness: .2 }), metal = std({ color: '#a7a9ae', roughness: .35, metalness: .8 }), x = -.95, y = 2.3;
  box(.95, .55, .035, wood, x, y, .43); for (const a of [-.42, .42]) for (const b of [-.22, .22]) box(.045, .045, .42, wood, x + a, y + b, .21);
  box(.40, .40, .07, dark, x + .1, y, .483); box(.27, .27, .008, metal, x + .1, y - .02, .545); for (const a of [-.17, .17]) box(.03, .04, .42, dark, x + .1 + a, y + .1, .72); box(.38, .04, .035, dark, x + .1, y + .1, .925); box(.34, .02, .02, metal, x + .1, y + .07, .74); box(.06, .07, .08, dark, x + .06, y + .04, .74);
  box(.055, .05, .10, std({ color: '#ebeae6', roughness: .5 }), x + .1, y - .02, .60);
  for (const [dx, dy, dz, c] of [[-.32, -.02, .48, '#ebeae6'], [-.32, -.02, .55, '#f2a33a']]) { const s = new THREE.CylinderGeometry(.075, .075, .05, 40).rotateX(Math.PI / 2), r = new THREE.CylinderGeometry(.1, .1, .006, 40).rotateX(Math.PI / 2); add(s, std({ color: c, roughness: .45 }), x + dx, y + dy, dz); add(r, dark, x + dx, y + dy, dz - .028); add(r, dark, x + dx, y + dy, dz + .028); }

  scene.add(new THREE.HemisphereLight('#dfe6f5', '#8f7f74', .38));
  const sun = new THREE.DirectionalLight('#ffdcae', 5.6); sun.position.set(-5.2, -.75, 2.95); sun.target.position.set(0, .1, 0); sun.castShadow = true;
  sun.shadow.mapSize.set(small ? 2048 : 4096, small ? 2048 : 4096); Object.assign(sun.shadow.camera, { left: -2.7, right: 2.7, top: 2.2, bottom: -2.2, near: .5, far: 10 }); sun.shadow.bias = -.0004; sun.shadow.normalBias = .004; sun.shadow.radius = 2.5; scene.add(sun, sun.target);
  return floor;
}
