import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { SMAAPass } from 'three/addons/postprocessing/SMAAPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

RectAreaLightUniformsLib.init();

const params = new URLSearchParams(location.search);
const VIDEO = params.has('video');
const isTouch = matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;
let quality = params.get('quality') === 'low' || (params.get('quality') !== 'high' && isTouch && !VIDEO) ? 'low' : 'high';
// Default high even on phone unless ?quality=low — user asked for maximum realism, with a toggle.
if (!params.has('quality') && !VIDEO) quality = 'high';

const W = 6.05, D = 8.01, H = 2.55, EYE = 1.6;
const PX = 3.80, TX = 5.12, TZ = 1.25, KZ = 4.42;
const OT = 0.24, IT = 0.12;
const OVK = { x1: W - 1.98, x2: W, z1: D, z2: D + 3.27, h: 1.95 };

const TILE = {
  herringbone_parquet: 3.4,
  floor_tiles_08: 1.5,
  long_white_tiles: 1.27,
  white_plaster_02: 1.0,
  brown_brick_02: 1.0,
  grass_ground: 2.51,
  clay_roof_tiles_03: 2.6,
  oak_veneer_01: 1.83,
  concrete_tiles_02: 1.825,
  dirty_carpet: 0.6,
};

const manager = new THREE.LoadingManager();
const texLoader = new THREE.TextureLoader(manager);
const gltfLoader = new GLTFLoader(manager);
const rgbeLoader = new RGBELoader(manager);
let ktx2Loader;

const barf = document.getElementById('barf');
const loadn = document.getElementById('loadn');
manager.onProgress = (url, loaded, total) => {
  const p = total ? Math.round((loaded / total) * 100) : 0;
  if (barf) barf.style.width = p + '%';
  if (loadn) loadn.textContent = p + '%';
};

const renderer = new THREE.WebGLRenderer({
  antialias: quality === 'high' && !VIDEO,
  preserveDrawingBuffer: VIDEO,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(VIDEO ? 1 : Math.min(devicePixelRatio, quality === 'high' ? 2 : 1.25));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = quality === 'high' ? THREE.VSMShadowMap : THREE.PCFShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.physicallyCorrectLights = true;
document.body.appendChild(renderer.domElement);
ktx2Loader = new KTX2Loader(manager).setTranscoderPath('assets/basis/').detectSupport(renderer);
gltfLoader.setKTX2Loader(ktx2Loader);
gltfLoader.setMeshoptDecoder(MeshoptDecoder);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(68, innerWidth / innerHeight, 0.05, 200);

const colliders = [];
const ceilings = [];
const upperParts = [];
const labels = [];
const pbr = {};
let envTarget = null;
let composer = null;
let gtaoPass = null;

function cloneMap(tex, rx, ry) {
  const t = tex.clone();
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(rx, ry);
  t.anisotropy = quality === 'high' ? 8 : 2;
  t.needsUpdate = true;
  return t;
}

function pbrMat(name, u, v, extra = {}) {
  const src = pbr[name];
  const tile = TILE[name] || 1;
  const rx = Math.max(0.01, u / tile), ry = Math.max(0.01, v / tile);
  const map = cloneMap(src.diff, rx, ry);
  const normalMap = cloneMap(src.nor, rx, ry);
  const arm = cloneMap(src.arm, rx, ry);
  const m = new THREE.MeshStandardMaterial({
    map, normalMap, roughnessMap: arm, metalnessMap: arm, aoMap: arm,
    roughness: extra.roughness ?? 1,
    metalness: extra.metalness ?? 1,
    aoMapIntensity: extra.ao ?? 1,
    envMapIntensity: extra.env ?? 1,
    color: extra.color ?? 0xffffff,
    normalScale: new THREE.Vector2(extra.n || 1, extra.n || 1),
    side: extra.side ?? THREE.FrontSide,
  });
  if (extra.flat) m.normalScale.set(0.15, 0.15);
  return m;
}

function setUV2(geo) {
  if (geo.attributes.uv && !geo.attributes.uv2) geo.setAttribute('uv2', geo.attributes.uv);
}

function worldUVBox(geo, x1, y1, z1, x2, y2, z2) {
  const dx = Math.abs(x2 - x1), dy = Math.abs(y2 - y1), dz = Math.abs(z2 - z1);
  const uv = geo.attributes.uv;
  // BoxGeometry UV: each face 0-1. Scale by face size in meters.
  // faces: +x -x +y -y +z -z — three.js order: px,nx,py,ny,pz,nz
  const sizes = [ [dz, dy], [dz, dy], [dx, dz], [dx, dz], [dx, dy], [dx, dy] ];
  for (let f = 0; f < 6; f++) {
    for (let i = 0; i < 4; i++) {
      const idx = f * 4 + i;
      uv.setXY(idx, uv.getX(idx) * sizes[f][0], uv.getY(idx) * sizes[f][1]);
    }
  }
  uv.needsUpdate = true;
  setUV2(geo);
}

function box(x1, y1, z1, x2, y2, z2, mat, collide = false, shadow = true) {
  const geo = new THREE.BoxGeometry(Math.abs(x2 - x1), Math.abs(y2 - y1), Math.abs(z2 - z1));
  worldUVBox(geo, x1, y1, z1, x2, y2, z2);
  // materials expect repeat already in texture.repeat AND uv in meters → set repeat 1
  const m = mat.clone ? mat.clone() : mat;
  if (m.map) {
    ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap'].forEach(k => {
      if (m[k]) { m[k] = m[k].clone(); m[k].repeat.set(1, 1); m[k].needsUpdate = true; }
    });
  }
  const mesh = new THREE.Mesh(geo, m);
  mesh.position.set((x1 + x2) / 2, (y1 + y2) / 2, (z1 + z2) / 2);
  mesh.castShadow = shadow; mesh.receiveShadow = true;
  scene.add(mesh);
  if (collide) colliders.push({ x1: Math.min(x1, x2), z1: Math.min(z1, z2), x2: Math.max(x1, x2), z2: Math.max(z2, z1) });
  return mesh;
}

function plane(x1, z1, x2, z2, mat, y = 0, rot = -Math.PI / 2) {
  const sx = x2 - x1, sz = z2 - z1;
  const geo = new THREE.PlaneGeometry(sx, sz);
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * sx, uv.getY(i) * sz);
  setUV2(geo);
  const m = mat.clone();
  ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap'].forEach(k => {
    if (m[k]) { m[k] = m[k].clone(); m[k].repeat.set(1, 1); m[k].needsUpdate = true; }
  });
  const mesh = new THREE.Mesh(geo, m);
  mesh.rotation.x = rot;
  mesh.position.set((x1 + x2) / 2, y, (z1 + z2) / 2);
  mesh.receiveShadow = true;
  scene.add(mesh);
  return mesh;
}

const FRONT_OPEN = [
  { a: 0.45, b: 3.25, bottom: 0.55, top: 2.30, glass: true },
  { a: 4.05, b: 4.95, bottom: 0, top: 2.15, door: 'front' },
  { a: 5.45, b: 5.85, bottom: 1.45, top: 2.05, glass: true },
];
const BACK_OPEN = [
  { a: 0.45, b: 3.35, bottom: 0.0, top: 2.30, glass: true },
  { a: 4.20, b: 5.05, bottom: 0, top: 2.15, door: 'back' },
  { a: 5.25, b: 5.85, bottom: 1.05, top: 2.15, glass: true },
];

function wall(axis, c, from, to, t, openings = [], mats) {
  const { inner, outer } = mats;
  const seg = (a, b, y1, y2, collide, mat) => {
    if (b - a < 0.002 || y2 - y1 < 0.002) return;
    if (axis === 'x') box(a, y1, c - t / 2, b, y2, c + t / 2, mat, collide);
    else box(c - t / 2, y1, a, c + t / 2, y2, b, mat, collide);
  };
  const opens = [...openings].sort((p, q) => p.a - q.a);
  let cur = from;
  for (const o of opens) {
    seg(cur, o.a, 0, H, true, inner);
    seg(o.a, o.b, 0, o.bottom, o.bottom > 0.25, inner);
    seg(o.a, o.b, o.top, H, false, inner);
    if (o.glass) addWindow(axis, c, t, o);
    else if (!o.door) {
      // empty opening — just air
    }
    cur = o.b;
  }
  seg(cur, to, 0, H, true, inner);
}

const glassMatHigh = () => new THREE.MeshPhysicalMaterial({
  color: 0xcfe8ff,
  metalness: 0,
  roughness: 0.05,
  transmission: 0.9,
  thickness: 0.012,
  ior: 1.5,
  envMapIntensity: 1.2,
  transparent: true,
  opacity: 1,
  depthWrite: false,
});
const glassMatLow = () => new THREE.MeshPhysicalMaterial({
  color: 0x9ec6e6,
  metalness: 0,
  roughness: 0.08,
  transparent: true,
  opacity: 0.28,
  depthWrite: false,
  envMapIntensity: 1,
});

function addWindow(axis, c, t, o) {
  const frame = pbr['oak_veneer_01'] ? pbrMat('oak_veneer_01', 1, 1, { n: 0.4, env: 0.6 }) :
    new THREE.MeshStandardMaterial({ color: 0x3a2a1c });
  const thick = 0.06, depth = t + 0.04;
  const mid = (o.bottom + o.top) / 2;
  const mkFrame = (x1, y1, z1, x2, y2, z2) => box(x1, y1, z1, x2, y2, z2, frame, false);
  if (axis === 'x') {
    mkFrame(o.a, o.bottom, c - depth / 2, o.b, o.bottom + thick, c + depth / 2);
    mkFrame(o.a, o.top - thick, c - depth / 2, o.b, o.top, c + depth / 2);
    mkFrame(o.a, o.bottom, c - depth / 2, o.a + thick, o.top, c + depth / 2);
    mkFrame(o.b - thick, o.bottom, c - depth / 2, o.b, o.top, c + depth / 2);
    const n = Math.max(1, Math.round((o.b - o.a) / 1.15));
    for (let i = 1; i < n; i++) {
      const x = o.a + ((o.b - o.a) * i) / n;
      mkFrame(x - 0.025, o.bottom, c - depth / 2, x + 0.025, o.top, c + depth / 2);
    }
    const glass = new THREE.Mesh(
      new THREE.PlaneGeometry(o.b - o.a - 0.08, o.top - o.bottom - 0.08),
      quality === 'high' ? glassMatHigh() : glassMatLow(),
    );
    glass.position.set((o.a + o.b) / 2, mid, c);
    glass.receiveShadow = false; glass.castShadow = false;
    scene.add(glass);
    // sill
    box(o.a - 0.02, o.bottom - 0.04, c - depth / 2 - 0.04, o.b + 0.02, o.bottom + 0.01, c + depth / 2 + 0.04, frame, false);
  } else {
    mkFrame(c - depth / 2, o.bottom, o.a, c + depth / 2, o.bottom + thick, o.b);
    mkFrame(c - depth / 2, o.top - thick, o.a, c + depth / 2, o.top, o.b);
    mkFrame(c - depth / 2, o.bottom, o.a, c + depth / 2, o.top, o.a + thick);
    mkFrame(c - depth / 2, o.bottom, o.b - thick, c + depth / 2, o.top, o.b);
    const glass = new THREE.Mesh(
      new THREE.PlaneGeometry(o.b - o.a - 0.08, o.top - o.bottom - 0.08),
      quality === 'high' ? glassMatHigh() : glassMatLow(),
    );
    glass.rotation.y = Math.PI / 2;
    glass.position.set(c, mid, (o.a + o.b) / 2);
    scene.add(glass);
  }
  if (o.bottom < 0.2) colliders.push(
    axis === 'x'
      ? { x1: o.a, z1: c - t / 2, x2: o.b, z2: c + t / 2 }
      : { x1: c - t / 2, z1: o.a, x2: c + t / 2, z2: o.b },
  );
}

function addSkirting(x1, z1, x2, z2) {
  // thin board along a wall segment at floor, 8 cm high
  const oak = () => pbrMat('oak_veneer_01', 1, 1, { n: 0.35, env: 0.5 });
  const h = 0.09, t = 0.016;
  if (Math.abs(x2 - x1) > Math.abs(z2 - z1)) {
    box(x1, 0, z1, x2, h, z1 + (z2 >= z1 ? t : -t), oak(), false, false);
  } else {
    box(x1, 0, z1, x1 + (x2 >= x1 ? t : -t), h, z2, oak(), false, false);
  }
}

function addDoorFrame(axis, c, o) {
  const oak = pbrMat('oak_veneer_01', 1, 1, { n: 0.4, env: 0.55 });
  const t = 0.08, d = 0.14;
  if (axis === 'x') {
    box(o.a, 0, c - d / 2, o.a + t, o.top + t, c + d / 2, oak, false);
    box(o.b - t, 0, c - d / 2, o.b, o.top + t, c + d / 2, oak, false);
    box(o.a, o.top, c - d / 2, o.b, o.top + t, c + d / 2, oak, false);
  } else {
    box(c - d / 2, 0, o.a, c + d / 2, o.top + t, o.a + t, oak, false);
    box(c - d / 2, 0, o.b - t, c + d / 2, o.top + t, o.b, oak, false);
    box(c - d / 2, o.top, o.a, c + d / 2, o.top + t, o.b, oak, false);
  }
}

function detailedStairs() {
  const oak = () => pbrMat('oak_veneer_01', 1, 1, { n: 0.45, env: 0.5 });
  const plaster = () => pbrMat('white_plaster_02', 1, 1, { n: 0.2, flat: true });
  const SX1 = TX + 0.04, SX2 = W - 0.02, SZ1 = TZ + 0.08, SZ2 = KZ - 0.12;
  const rise = H, run = SZ2 - SZ1;
  const steps = 14;
  const rh = rise / steps, rd = run / steps;
  for (let i = 0; i < steps; i++) {
    const z0 = SZ1 + i * rd, y0 = i * rh;
    box(SX1, y0, z0, SX2, y0 + 0.038, z0 + rd + 0.02, oak(), i === 0); // tread + slight nosing
    if (i > 0) box(SX1, y0 - rh + 0.038, z0, SX2, y0, z0 + 0.02, plaster(), false, false);
  }
  // stringer
  box(SX1 - 0.03, 0, SZ1, SX1, rise, SZ2, oak(), false);
  box(SX2, 0, SZ1, SX2 + 0.02, rise * 0.15, SZ2, oak(), false);
  // railing
  const posts = 7;
  for (let i = 0; i <= posts; i++) {
    const f = i / posts;
    const z = SZ1 + f * run, y = 0.12 + f * rise;
    box(SX1 - 0.02, y, z - 0.015, SX1 + 0.02, y + 0.92, z + 0.015, oak(), false);
  }
  // handrail as a rotated box
  const len = Math.hypot(run, rise);
  const rail = new THREE.Mesh(new THREE.BoxGeometry(0.05, len + 0.1, 0.07), oak());
  setUV2(rail.geometry);
  rail.position.set(SX1, rise / 2 + 0.95, (SZ1 + SZ2) / 2);
  rail.rotation.x = -Math.atan2(rise, run);
  rail.castShadow = true;
  scene.add(rail);
  colliders.push({ x1: TX, z1: TZ, x2: W, z2: KZ });
}

function downlight(x, z, intensity = 18) {
  const ring = new THREE.Mesh(
    new THREE.CylinderGeometry(0.07, 0.07, 0.02, 20),
    new THREE.MeshStandardMaterial({ color: 0xefefef, roughness: 0.4, metalness: 0.3 }),
  );
  ring.position.set(x, H - 0.02, z);
  scene.add(ring);
  const emit = new THREE.Mesh(
    new THREE.CircleGeometry(0.05, 20),
    new THREE.MeshStandardMaterial({ color: 0xfff4e0, emissive: 0xfff1d6, emissiveIntensity: 4, roughness: 1 }),
  );
  emit.rotation.x = Math.PI / 2;
  emit.position.set(x, H - 0.031, z);
  scene.add(emit);
  const l = new THREE.PointLight(0xfff1dc, intensity, 7, 2);
  l.position.set(x, H - 0.12, z);
  if (quality === 'high') { l.castShadow = false; }
  scene.add(l);
}

function buildFireplace() {
  const brick = () => pbrMat('brown_brick_02', 1, 1, { n: 0.8 });
  const oak = () => pbrMat('oak_veneer_01', 1, 1, { n: 0.4 });
  const black = new THREE.MeshStandardMaterial({ color: 0x1a1a1a, roughness: 0.45, metalness: 0.2 });
  box(0, 0, 3.62, 0.42, H, 4.58, pbrMat('white_plaster_02', 1, 1, { n: 0.2, flat: true }), true);
  box(0.42, 0, 3.68, 0.56, 1.12, 4.52, brick(), true);
  box(0.42, 1.12, 3.64, 0.62, 1.20, 4.56, oak(), false);
  box(0.40, 0.12, 3.82, 0.44, 1.02, 4.38, black, false, false);
  const glow = new THREE.Mesh(
    new THREE.PlaneGeometry(0.55, 0.55),
    new THREE.MeshStandardMaterial({ color: 0xff6a1a, emissive: 0xff4a00, emissiveIntensity: 3, roughness: 1 }),
  );
  glow.rotation.y = Math.PI / 2;
  glow.position.set(0.47, 0.48, 4.10);
  scene.add(glow);
  const fl = new THREE.PointLight(0xff7a30, 12, 4.5, 2);
  fl.position.set(0.85, 0.45, 4.10);
  scene.add(fl);
}

function buildUpper() {
  const brick = pbrMat('brown_brick_02', 1, 1, { n: 0.85 });
  const soffit = pbrMat('white_plaster_02', 1, 1, { n: 0.15, flat: true });
  const g = new THREE.BoxGeometry(W + 2 * OT + 0.02, 2.65, D + 2 * OT + 0.02);
  worldUVBox(g, -OT, H + 0.04, -OT, W + OT, H + 0.04 + 2.65, D + OT);
  const m = new THREE.Mesh(g, [brick, brick, brick, soffit, brick, brick]);
  m.position.set(W / 2, H + 0.04 + 1.325, D / 2);
  m.castShadow = m.receiveShadow = true;
  scene.add(m); upperParts.push(m);
  // upper windows
  const frame = pbrMat('oak_veneer_01', 1, 1, { n: 0.3 });
  for (const [x, z] of [[1.0, -OT - 0.02], [3.5, -OT - 0.02], [1.0, D + OT + 0.02], [3.5, D + OT + 0.02]]) {
    const w = new THREE.Mesh(new THREE.BoxGeometry(1.5, 1.2, 0.06), frame);
    w.position.set(x + 0.75, H + 1.25, z);
    scene.add(w); upperParts.push(w);
    const gl = new THREE.Mesh(new THREE.BoxGeometry(1.38, 1.08, 0.07), quality === 'high' ? glassMatHigh() : glassMatLow());
    gl.position.set(x + 0.75, H + 1.25, z);
    scene.add(gl); upperParts.push(gl);
  }
  const tiles = pbrMat('clay_roof_tiles_03', 1, 1, { n: 1, side: THREE.DoubleSide });
  const top = H + 2.65, ov = 0.35;
  const sh = new THREE.Shape();
  sh.moveTo(-OT - ov, 0); sh.lineTo(D + OT + ov, 0); sh.lineTo(D / 2, 3.5); sh.closePath();
  const rg = new THREE.ExtrudeGeometry(sh, { depth: W + 2 * OT + 0.12, bevelEnabled: false });
  const roof = new THREE.Mesh(rg, tiles);
  roof.rotation.y = -Math.PI / 2;
  roof.position.set(W + OT + 0.06, top, 0);
  roof.castShadow = true;
  scene.add(roof); upperParts.push(roof);
}

function buildShell() {
  const plaster = (u, v) => pbrMat('white_plaster_02', u, v, { n: 0.22, flat: true, env: 0.8 });
  const brick = (u, v) => pbrMat('brown_brick_02', u, v, { n: 0.9, env: 0.7 });
  const matsIn = { inner: plaster(1, 1) };

  wall('x', -OT / 2, -OT, W + OT, OT, FRONT_OPEN, matsIn);
  wall('x', D + OT / 2, -OT, W + OT, OT, BACK_OPEN, matsIn);
  wall('z', -OT / 2, 0, D, OT, [], matsIn);
  wall('z', W + OT / 2, 0, D, OT, [], matsIn);
  wall('z', PX, 0, D, IT, [
    { a: 2.30, b: 3.15, bottom: 0, top: 2.10, door: 'wh' },
    { a: 5.20, b: 6.05, bottom: 0, top: 2.10, door: 'wk' },
  ], matsIn);
  wall('x', KZ, PX, W, IT, [
    { a: PX + 0.12, b: PX + 1.00, bottom: 0, top: 2.10, door: 'hk' },
  ], matsIn);
  wall('x', TZ, TX, W, IT, [], matsIn);
  wall('z', TX, 0, TZ, IT, [{ a: 0.30, b: 1.00, bottom: 0, top: 2.10, door: 'toil' }], matsIn);

  // exterior brick skin
  const skinT = 0.02;
  const skin = (axis, c, from, to, openings) => {
    const dummy = { inner: brick(1, 1) };
    wall(axis, c, from, to, skinT, openings, dummy);
  };
  skin('x', -OT - skinT / 2, -OT - 0.01, W + OT + 0.01, FRONT_OPEN);
  skin('x', D + OT + skinT / 2, -OT - 0.01, W + OT + 0.01, BACK_OPEN);
  skin('z', -OT - skinT / 2, -OT, D + OT, []);
  skin('z', W + OT + skinT / 2, -OT, D + OT, []);

  // floors
  plane(-25, -20, 25, 25, pbrMat('grass_ground', 1, 1, { n: 1, env: 0.6, color: 0x8fbf5a }), -0.02);
  plane(0, 0, PX, D, pbrMat('herringbone_parquet', 1, 1, { n: 0.5, env: 0.9, roughness: 0.85 }), 0.001);
  plane(PX, KZ, W, D, pbrMat('floor_tiles_08', 1, 1, { n: 0.45, env: 0.7 }), 0.001);
  plane(PX, 0, TX, KZ, pbrMat('floor_tiles_08', 1, 1, { n: 0.45, env: 0.7 }), 0.001);
  plane(TX, TZ, W, KZ, pbrMat('floor_tiles_08', 1, 1, { n: 0.45, env: 0.7 }), 0.001);
  plane(TX, 0, W, TZ, pbrMat('long_white_tiles', 1, 1, { n: 0.4, env: 0.6 }), 0.001);
  plane(3.7, -2.4, 5.3, -OT, pbrMat('concrete_tiles_02', 1, 1, { n: 0.6 }), -0.005);
  plane(0.2, D + OT, OVK.x1, D + 2.5, pbrMat('concrete_tiles_02', 1, 1, { n: 0.6 }), 0);
  plane(OVK.x1 - 0.3, D + OT, OVK.x2 + 0.3, OVK.z2 + 0.4, pbrMat('concrete_tiles_02', 1, 1, { n: 0.6 }), 0);

  // ceilings
  const addCeil = (x1, z1, x2, z2) => {
    const m = plane(x1, z1, x2, z2, pbrMat('white_plaster_02', 1, 1, { n: 0.15, flat: true }), H, Math.PI / 2);
    ceilings.push(m);
  };
  addCeil(0, 0, PX, D);
  addCeil(PX, KZ, W, D);
  addCeil(PX, 0, TX, KZ);
  addCeil(TX, 0, W, TZ);
  addCeil(TX, TZ, W, 2.45); // stair void toward kitchen

  // door frames
  addDoorFrame('x', -OT / 2, FRONT_OPEN[1]);
  addDoorFrame('x', D + OT / 2, BACK_OPEN[1]);
  addDoorFrame('z', PX, { a: 2.30, b: 3.15, top: 2.10 });
  addDoorFrame('z', PX, { a: 5.20, b: 6.05, top: 2.10 });
  addDoorFrame('x', KZ, { a: PX + 0.12, b: PX + 1.00, top: 2.10 });
  addDoorFrame('z', TX, { a: 0.30, b: 1.00, top: 2.10 });

  // skirting (main stretches, skip openings roughly)
  addSkirting(0.02, 0.02, PX - 0.02, 0.02);
  addSkirting(0.02, D - 0.02, PX - 0.02, D - 0.02);
  addSkirting(0.02, 0.02, 0.02, 3.45);
  addSkirting(0.02, 4.75, 0.02, D - 0.02);
  addSkirting(PX - 0.02, 0.02, PX - 0.02, 2.30);
  addSkirting(PX - 0.02, 3.15, PX - 0.02, 5.20);
  addSkirting(PX - 0.02, 6.05, PX - 0.02, D - 0.02);

  // back glass is solid collider already via addWindow if bottom==0
  colliders.push({ x1: 0.45, z1: D, x2: 3.35, z2: D + OT });

  detailedStairs();
  buildFireplace();
  buildUpper();

  // overkapping roof + posts
  const oak = () => pbrMat('oak_veneer_01', 1, 1, { n: 0.4 });
  const beam = pbrMat('oak_veneer_01', 1, 1, { n: 0.4 });
  box(OVK.x1 - 0.15, OVK.h, OVK.z1 + OT, OVK.x2 + 0.15, OVK.h + 0.08, OVK.z2 + 0.12, beam);
  for (const [x, z] of [[OVK.x1, OVK.z2], [OVK.x2 - 0.1, OVK.z2]]) {
    box(x, 0, z - 0.1, x + 0.1, OVK.h, z, oak(), true);
  }

  // garden fence — textured boards
  const fenceZ = D + 8;
  for (let x = -OT; x < W + OT; x += 0.14) {
    box(x, 0, fenceZ, x + 0.11, 1.7, fenceZ + 0.03, oak(), x < -OT + 0.2);
  }
  box(-OT - 0.03, 0, D + OT, -OT, 1.7, fenceZ, oak(), true);
  box(W + OT, 0, D + OT, W + OT + 0.03, 1.7, fenceZ, oak(), true);

  // lights
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x6a5a48, 0.35));
  const sun = new THREE.DirectionalLight(0xfff3d4, quality === 'high' ? 6.5 : 4.5);
  sun.position.set(-6, 14, 18);
  sun.target.position.set(2.5, 0, 4);
  scene.add(sun.target);
  sun.castShadow = true;
  const sh = quality === 'high' ? 2048 : 1024;
  sun.shadow.mapSize.set(sh, sh);
  Object.assign(sun.shadow.camera, { left: -12, right: 12, top: 14, bottom: -10, near: 2, far: 50 });
  sun.shadow.bias = -0.0003;
  sun.shadow.normalBias = 0.03;
  if (sun.shadow.radius !== undefined) sun.shadow.radius = 3;
  scene.add(sun);

  // window area lights (sun spill)
  const addArea = (x, y, z, w, h, rotY, inten) => {
    const a = new THREE.RectAreaLight(0xfff4e4, inten, w, h);
    a.position.set(x, y, z);
    a.rotation.y = rotY;
    scene.add(a);
  };
  addArea(1.85, 1.4, -OT - 0.02, 2.6, 1.6, 0, 8);
  addArea(1.9, 1.2, D + OT + 0.02, 2.7, 2.2, Math.PI, 14);
  addArea(5.55, 1.6, D + OT + 0.02, 0.5, 1.0, Math.PI, 6);

  downlight(1.6, 2.0, 16);
  downlight(1.9, 5.2, 14);
  downlight(1.9, 7.0, 12);
  downlight(4.6, 6.4, 16);
  downlight(4.4, 2.2, 12);
  downlight(5.55, 0.65, 6);

  // rug in living room
  const rug = new THREE.Mesh(
    (() => { const g = new THREE.BoxGeometry(2.15, 0.015, 2.7); setUV2(g); return g; })(),
    pbrMat('dirty_carpet', 2.15, 2.7, { n: 1.1, env: 0.4, roughness: 1, metalness: 0 }),
  );
  rug.position.set(1.7, 0.01, 4.15);
  rug.receiveShadow = true;
  scene.add(rug);
}

function label(text, x, z, sub = '') {
  const c = document.createElement('canvas'); c.width = 512; c.height = 160;
  const g = c.getContext('2d');
  g.fillStyle = 'rgba(20,30,40,0.7)';
  g.beginPath(); g.roundRect(8, 8, 496, 144, 36); g.fill();
  g.fillStyle = '#fff'; g.textAlign = 'center';
  g.font = 'bold 60px system-ui,sans-serif';
  g.fillText(text, 256, sub ? 78 : 98);
  if (sub) { g.font = '36px system-ui,sans-serif'; g.fillStyle = '#d6e4f0'; g.fillText(sub, 256, 128); }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true, depthTest: true }));
  s.userData = { x, z }; s.visible = false;
  scene.add(s); labels.push(s);
}
function layoutLabels(top) {
  for (const s of labels) {
    s.visible = top;
    if (top) { s.position.set(s.userData.x, 3.2, s.userData.z); s.scale.set(1.6, 0.5, 1); s.material.depthTest = false; }
  }
}

const gltfLib = {};
async function loadGLB(name) {
  if (!gltfLib[name]) {
    const path = name.endsWith('.gltf') || name.endsWith('.glb') ? `assets/models/${name}` : `assets/models/${name}.glb`;
    gltfLib[name] = gltfLoader.loadAsync(path);
  }
  const gltf = await gltfLib[name];
  return gltf.scene.clone(true);
}

function prepareModel(root) {
  root.traverse(o => {
    if (o.isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
      if (o.geometry) setUV2(o.geometry);
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach(m => {
        if (!m) return;
        m.envMapIntensity = m.envMapIntensity ?? 1;
        if (m.transparent && m.opacity < 0.99) m.depthWrite = false;
      });
    }
  });
  return root;
}

function sitAndPlace(root, { x, z, y = 0, rotY = 0, scale = 1, collide = true, align = 'center' }) {
  prepareModel(root);
  root.scale.multiplyScalar(scale);
  root.rotation.y = rotY;
  scene.add(root);
  root.updateMatrixWorld(true);
  const box3 = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3(); box3.getSize(size);
  const center = new THREE.Vector3(); box3.getCenter(center);
  root.position.x += x - center.x;
  root.position.z += z - center.z;
  root.position.y += y - box3.min.y;
  if (align === 'back+z') root.position.z += (size.z / 2);
  if (align === 'back-z') root.position.z -= (size.z / 2);
  if (align === 'back+x') root.position.x += (size.x / 2);
  if (align === 'back-x') root.position.x -= (size.x / 2);
  root.updateMatrixWorld(true);
  if (collide) {
    const b = new THREE.Box3().setFromObject(root);
    // shrink slightly so walking isn't too tight
    const pad = 0.04;
    colliders.push({ x1: b.min.x + pad, z1: b.min.z + pad, x2: b.max.x - pad, z2: b.max.z - pad, y2: b.max.y });
  }
  return root;
}

async function place(name, opts) {
  const root = await loadGLB(name);
  return sitAndPlace(root, opts);
}

function findNode(root, pred) {
  let found = null;
  root.traverse(o => { if (!found && pred(o)) found = o; });
  return found;
}

async function placeDoor(opts) {
  const root = await loadGLB('wooden-interior-door');
  prepareModel(root);
  scene.add(root);
  // Prefer rotating the inner 'door' node so the frame stays, if present
  const doorNode = findNode(root, o => o.name === 'door' || o.name.endsWith('_door') || o.name === 'Door');
  if (doorNode && opts.open) doorNode.rotation.y += opts.open;
  root.updateMatrixWorld(true);
  const b = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3(); b.getSize(size);
  // Place hinge at opts.hinge {x,z}, opening along opts.rotY (model faces +Z by default, hinge roughly at local x min or as given)
  root.rotation.y = opts.rotY || 0;
  root.position.set(opts.hx, 0, opts.hz);
  // Lift to floor
  root.updateMatrixWorld(true);
  const b2 = new THREE.Box3().setFromObject(root);
  root.position.y -= b2.min.y;
  // Small collider for the open leaf — skip, doors are open enough to walk
  return root;
}

async function furnish() {
  const jobs = [];
  const p = (name, opts) => jobs.push(place(name, opts).catch(err => console.warn(name, err)));

  // woonkamer
  p('sofa', { x: 2.85, z: 4.15, rotY: Math.PI / 2, collide: true });
  p('armchair', { x: 2.6, z: 5.35, rotY: Math.PI * 0.7, collide: true });
  p('coffee-table', { x: 1.7, z: 4.15, collide: true });
  p('tv-stand', { x: 0.45, z: 1.7, rotY: Math.PI / 2, collide: true });
  p('television_02/television_02_1k.gltf', { x: 0.45, z: 1.7, y: 0.52, rotY: Math.PI / 2, collide: false });
  p('floor-lamp', { x: 3.35, z: 3.15, collide: true });
  p('table-lamp', { x: 0.45, z: 2.35, collide: false });
  p('dining-table', { x: 1.85, z: 6.55, collide: true });
  p('dining-chair', { x: 1.35, z: 6.15, rotY: Math.PI, collide: true });
  p('dining-chair', { x: 2.35, z: 6.15, rotY: Math.PI, collide: true });
  p('dining-chair', { x: 1.35, z: 6.95, rotY: 0, collide: true });
  p('dining-chair', { x: 2.35, z: 6.95, rotY: 0, collide: true });
  p('dome-pendant-lamp', { x: 1.85, z: 6.55, y: 1.85, collide: false });
  p('split-leaf-monstera', { x: 3.35, z: 7.55, collide: true });
  p('potted-aspidistra', { x: 0.45, z: 7.55, collide: true });
  p('snake-plant-in-concrete-pot', { x: 3.4, z: 0.45, collide: true });
  p('framed-seascape-photo', { x: 3.70, z: 1.3, y: 1.25, rotY: -Math.PI / 2, collide: false });
  p('wall-clock', { x: 0.08, z: 6.2, y: 1.7, rotY: Math.PI / 2, collide: false });
  p('white-panel-radiator', { x: 1.85, z: 0.12, rotY: 0, collide: false });
  p('white-panel-radiator', { x: 1.9, z: D - 0.12, rotY: Math.PI, collide: false });

  // keuken — 60 cm modules along the right wall, facing into the room
  // kitchen depth 3.59 m from KZ to D; start at the back
  const kw = 0.6;
  let zz = D - 0.35;
  p('kitchen-base-unit-sink', { x: W - 0.32, z: zz - 0.3, rotY: -Math.PI / 2, collide: true });
  zz -= 1.25;
  p('kitchen-base-unit-drawers', { x: W - 0.32, z: zz, rotY: -Math.PI / 2, collide: true });
  zz -= 0.62;
  p('cooker', { x: W - 0.32, z: zz, rotY: -Math.PI / 2, collide: true });
  p('range-hood', { x: W - 0.25, z: zz, y: 1.48, rotY: -Math.PI / 2, collide: false });
  zz -= 0.62;
  p('kitchen-base-unit-door', { x: W - 0.32, z: zz, rotY: -Math.PI / 2, collide: true });
  p('white-kitchen-wall-cabinet', { x: W - 0.18, z: D - 0.5, y: 1.45, rotY: -Math.PI / 2, collide: false });
  p('white-kitchen-wall-cabinet-2', { x: W - 0.18, z: D - 1.1, y: 1.45, rotY: -Math.PI / 2, collide: false });
  p('refrigerator', { x: PX + 0.35, z: KZ + 0.45, rotY: Math.PI / 2, collide: true });
  p('black-microwave-oven', { x: W - 0.32, z: D - 1.55, y: 0.9, collide: false });
  p('drip-coffee-maker', { x: W - 0.32, z: D - 0.85, y: 0.9, collide: false });
  p('stainless-stock-pot', { x: W - 0.35, z: D - 0.45, y: 0.9, collide: false });

  // hal
  p('oak-coat-hook-rail', { x: PX + 0.08, z: 1.1, y: 1.55, rotY: Math.PI / 2, collide: false });
  p('white-panel-radiator', { x: 4.45, z: 0.12, collide: false });

  // toilet
  p('toilet', { x: (TX + W) / 2 + 0.05, z: TZ - 0.38, rotY: 0, collide: true });
  p('bathroom-vanity', { x: W - 0.28, z: 0.45, rotY: -Math.PI / 2, collide: true });
  p('round-brass-mirror', { x: W - 0.06, z: 0.45, y: 1.25, rotY: -Math.PI / 2, collide: false });
  p('folded-towel-stack', { x: TX + 0.18, z: 0.25, collide: false });

  // tuin
  p('picnic-table', { x: 5.05, z: 9.7, rotY: 0, collide: true });
  p('potted-houseplant', { x: 4.35, z: 8.6, collide: true });

  // deuren (open naar binnen)
  jobs.push(placeDoor({ hx: 4.05, hz: 0.05, rotY: 0, open: -1.15 }).catch(e => console.warn('door front', e)));
  jobs.push(placeDoor({ hx: 5.05, hz: D - 0.05, rotY: Math.PI, open: -1.05 }).catch(e => console.warn('door back', e)));
  jobs.push(placeDoor({ hx: PX + 0.02, hz: 2.30, rotY: Math.PI / 2, open: -1.2 }).catch(e => console.warn('door wh', e)));
  jobs.push(placeDoor({ hx: PX + 0.02, hz: 5.20, rotY: Math.PI / 2, open: 1.15 }).catch(e => console.warn('door wk', e)));
  jobs.push(placeDoor({ hx: PX + 0.12, hz: KZ - 0.02, rotY: 0, open: 1.2 }).catch(e => console.warn('door hk', e)));
  jobs.push(placeDoor({ hx: TX + 0.02, hz: 0.30, rotY: Math.PI / 2, open: 1.25 }).catch(e => console.warn('door toilet', e)));

  await Promise.all(jobs);

  label('Woonkamer', 1.9, 2.2, '3,72 × 7,89 m');
  label('Keuken', 4.85, 6.6, '2,16 × 3,57 m');
  label('Hal', 4.45, 1.8, '1,18 m breed');
  label('Toilet', 5.6, 0.7);
  label('Trap', 5.6, 3.4);
  label('Overkapping', 5.05, 9.7, '1,98 × 3,27 m');
}

const P = (x, z, y = EYE) => new THREE.Vector3(x, y, z);
const tour = [
  [0, P(3.6, -8.5), P(3.0, 0.4, 2.5)],
  [3.5, P(4.4, -3.2), P(4.5, 0.2, 1.55)],
  [5.5, P(4.5, -0.9), P(4.5, 1.2, 1.5)],
  [8.0, P(4.45, 0.75), P(5.45, 3.3, 1.7)],
  [10.5, P(4.55, 0.9), P(5.7, 3.3, 1.35)],
  [13.0, P(4.6, 0.7), P(5.75, 0.6, 0.85)],
  [16.0, P(4.35, 2.7), P(2.0, 2.7, 1.35)],
  [18.0, P(3.3, 2.7), P(1.2, 2.3, 1.3)],
  [21.0, P(2.7, 2.3), P(0.7, 0.7, 1.2)],
  [24.0, P(2.15, 3.15), P(0.4, 4.1, 0.95)],
  [27.5, P(1.6, 5.0), P(0.45, 4.1, 0.95)],
  [31.0, P(2.2, 5.5), P(1.9, 7.6, 1.15)],
  [34.0, P(3.15, 5.62), P(4.7, 5.7, 1.2)],
  [37.0, P(3.9, 5.7), P(5.6, 6.4, 1.05)],
  [40.0, P(4.55, 6.15), P(5.9, 6.9, 0.95)],
  [43.0, P(4.62, 7.4), P(4.62, 10.2, 1.35)],
  [45.5, P(4.7, 8.8), P(5.1, 11.0, 1.2)],
  [48.0, P(4.95, 10.5), P(3.8, 7.2, 1.5)],
];
const tourPos = new THREE.CatmullRomCurve3(tour.map(k => k[1]), false, 'centripetal');
const TOUR_LEN = tour[tour.length - 1][0];
const _look = new THREE.Vector3();
function tourAt(t) {
  t = Math.max(0, Math.min(TOUR_LEN, t));
  let i = 0; while (i < tour.length - 2 && t > tour[i + 1][0]) i++;
  const u = (t - tour[i][0]) / Math.max(0.001, tour[i + 1][0] - tour[i][0]);
  const p = (i + u) / (tour.length - 1);
  camera.position.copy(tourPos.getPoint(p));
  _look.copy(tour[i][2]).lerp(tour[i + 1][2], u);
  camera.lookAt(_look);
}

const state = {
  mode: 'walk', yaw: Math.PI, pitch: 0,
  pos: new THREE.Vector3(4.5, EYE, -2.8),
  touring: false, tourT: 0,
  orbit: { theta: 0.45, phi: 0.75, r: innerWidth < innerHeight ? 21 : 14 },
};
const keys = {};
addEventListener('keydown', e => { keys[e.code] = true; });
addEventListener('keyup', e => { keys[e.code] = false; });
const el = renderer.domElement;

el.addEventListener('click', () => {
  if (!isTouch && state.mode === 'walk' && !state.touring) el.requestPointerLock?.();
});
addEventListener('mousemove', e => {
  if (document.pointerLockElement === el) look(e.movementX, e.movementY, 0.0022);
});
let mouseDrag = null;
el.addEventListener('mousedown', e => {
  if (state.mode === 'top' || (!document.pointerLockElement && state.mode === 'walk'))
    mouseDrag = { x: e.clientX, y: e.clientY };
});
addEventListener('mouseup', () => { mouseDrag = null; });
addEventListener('mousemove', e => {
  if (!mouseDrag || document.pointerLockElement) return;
  const dx = e.clientX - mouseDrag.x, dy = e.clientY - mouseDrag.y;
  mouseDrag = { x: e.clientX, y: e.clientY };
  if (state.mode === 'top') orbitDrag(dx, dy); else look(dx, dy, 0.004);
});
el.addEventListener('wheel', e => {
  if (state.mode === 'top') {
    state.orbit.r = THREE.MathUtils.clamp(state.orbit.r * (1 + e.deltaY * 0.001), 4, 30);
    e.preventDefault();
  }
}, { passive: false });
function look(dx, dy, s) {
  stopTour();
  state.yaw -= dx * s;
  state.pitch = THREE.MathUtils.clamp(state.pitch - dy * s, -1.3, 1.3);
}
function orbitDrag(dx, dy) {
  state.orbit.theta -= dx * 0.008;
  state.orbit.phi = THREE.MathUtils.clamp(state.orbit.phi - dy * 0.008, 0.15, 1.45);
}

const joy = document.getElementById('joy'), knob = document.getElementById('knob');
const touches = new Map(); let joyVec = { x: 0, y: 0 }, pinch = null;
el.addEventListener('touchstart', e => {
  e.preventDefault();
  for (const t of e.changedTouches) {
    const role = state.mode === 'top' ? 'orbit' : (t.clientX < innerWidth / 2 ? 'joy' : 'look');
    if (role === 'joy' && [...touches.values()].some(v => v.role === 'joy')) continue;
    touches.set(t.identifier, { role, x0: t.clientX, y0: t.clientY, x: t.clientX, y: t.clientY });
    if (role === 'joy') {
      stopTour();
      joy.style.display = 'block';
      joy.style.left = (t.clientX - 60) + 'px';
      joy.style.top = (t.clientY - 60) + 'px';
      knob.style.transform = 'translate(0px,0px)';
    }
  }
  if (state.mode === 'top' && e.touches.length === 2) pinch = dist(e.touches[0], e.touches[1]);
}, { passive: false });
el.addEventListener('touchmove', e => {
  e.preventDefault();
  if (state.mode === 'top' && e.touches.length === 2 && pinch) {
    const d = dist(e.touches[0], e.touches[1]);
    state.orbit.r = THREE.MathUtils.clamp(state.orbit.r * pinch / d, 4, 30);
    pinch = d; return;
  }
  for (const t of e.changedTouches) {
    const s = touches.get(t.identifier); if (!s) continue;
    const dx = t.clientX - s.x, dy = t.clientY - s.y;
    s.x = t.clientX; s.y = t.clientY;
    if (s.role === 'look') look(dx, dy, 0.006);
    else if (s.role === 'orbit') orbitDrag(dx, dy);
    else {
      let jx = t.clientX - s.x0, jy = t.clientY - s.y0;
      const l = Math.hypot(jx, jy), m = 50;
      if (l > m) { jx *= m / l; jy *= m / l; }
      joyVec = { x: jx / m, y: jy / m };
      knob.style.transform = `translate(${jx}px,${jy}px)`;
    }
  }
}, { passive: false });
const endTouch = e => {
  for (const t of e.changedTouches) {
    const s = touches.get(t.identifier);
    if (s?.role === 'joy') { joyVec = { x: 0, y: 0 }; joy.style.display = 'none'; }
    touches.delete(t.identifier);
  }
  if (e.touches.length < 2) pinch = null;
};
el.addEventListener('touchend', endTouch);
el.addEventListener('touchcancel', endTouch);
function dist(a, b) { return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY); }

const RADIUS = 0.22;
function collide(x, z) {
  for (const c of colliders) {
    const cx = Math.max(c.x1, Math.min(x, c.x2));
    const cz = Math.max(c.z1, Math.min(z, c.z2));
    if ((x - cx) ** 2 + (z - cz) ** 2 < RADIUS * RADIUS) return true;
  }
  return false;
}
function moveWalk(dt) {
  let f = 0, s = 0;
  if (keys.KeyW || keys.ArrowUp) f += 1;
  if (keys.KeyS || keys.ArrowDown) f -= 1;
  if (keys.KeyD) s += 1;
  if (keys.KeyA) s -= 1;
  if (keys.ArrowLeft) state.yaw += 1.8 * dt;
  if (keys.ArrowRight) state.yaw -= 1.8 * dt;
  f -= joyVec.y; s += joyVec.x;
  if (f || s) stopTour();
  const speed = (keys.ShiftLeft || keys.ShiftRight ? 2.6 : 1.45) * dt;
  const sin = Math.sin(state.yaw), cos = Math.cos(state.yaw);
  const dx = (-sin * f + cos * s) * speed;
  const dz = (-cos * f - sin * s) * speed;
  const p = state.pos;
  if (!collide(p.x + dx, p.z)) p.x += dx;
  if (!collide(p.x, p.z + dz)) p.z += dz;
  camera.position.copy(p);
  camera.rotation.set(state.pitch, state.yaw, 0, 'YXZ');
}

const btnView = document.getElementById('view');
const btnTour = document.getElementById('tour');
const btnQ = document.getElementById('quality');
const help = document.getElementById('help');

function setMode(m) {
  state.mode = m; stopTour();
  const top = m === 'top';
  ceilings.forEach(c => { c.visible = !top; });
  upperParts.forEach(c => { c.visible = !top; });
  layoutLabels(top);
  if (btnView) btnView.textContent = top ? 'Rondlopen' : 'Bovenaanzicht';
  if (help) help.textContent = top
    ? (isTouch ? 'Sleep om te draaien, knijp om te zoomen' : 'Sleep om te draaien, scroll om te zoomen')
    : (isTouch ? 'Links slepen = lopen, rechts slepen = rondkijken' : 'Klik, dan WASD/pijltjes lopen en muis kijken (Esc = los)');
  if (document.pointerLockElement) document.exitPointerLock();
}
btnView?.addEventListener('click', e => { e.stopPropagation(); setMode(state.mode === 'top' ? 'walk' : 'top'); });
btnTour?.addEventListener('click', e => {
  e.stopPropagation();
  if (state.mode === 'top') setMode('walk');
  state.touring = true; state.tourT = 0;
  if (btnTour) btnTour.textContent = 'Stop';
});
btnQ?.addEventListener('click', e => {
  e.stopPropagation();
  const next = quality === 'high' ? 'low' : 'high';
  const u = new URL(location.href);
  u.searchParams.set('quality', next);
  location.href = u.toString();
});
if (btnQ) btnQ.textContent = quality === 'high' ? 'Lichtere weergave' : 'Scherper beeld';

function stopTour() {
  if (!state.touring) return;
  state.touring = false;
  if (btnTour) btnTour.textContent = 'Rondleiding';
  state.pos.set(camera.position.x, EYE, camera.position.z);
  const eu = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ');
  state.yaw = eu.y; state.pitch = eu.x;
  if (collide(state.pos.x, state.pos.z)) state.pos.set(4.5, EYE, -2.8);
}

addEventListener('resize', () => {
  if (VIDEO) return;
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  composer?.setSize(innerWidth, innerHeight);
  gtaoPass?.setSize(innerWidth, innerHeight);
});

function setupComposer() {
  if (quality !== 'high' && !VIDEO) return;
  composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  gtaoPass = new GTAOPass(scene, camera, innerWidth, innerHeight);
  gtaoPass.output = GTAOPass.OUTPUT.Default;
  composer.addPass(gtaoPass);
  composer.addPass(new SMAAPass());
  composer.addPass(new OutputPass());
}

function render() {
  if (composer) composer.render();
  else renderer.render(scene, camera);
}

const clock = new THREE.Clock();
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (state.mode === 'top') {
    const o = state.orbit, c = new THREE.Vector3(W / 2, 0, D / 2 + 1);
    camera.position.set(
      c.x + o.r * Math.sin(o.phi) * Math.sin(o.theta),
      o.r * Math.cos(o.phi),
      c.z + o.r * Math.sin(o.phi) * Math.cos(o.theta),
    );
    camera.lookAt(c);
  } else if (state.touring) {
    state.tourT += dt;
    tourAt(state.tourT);
    if (state.tourT >= TOUR_LEN) stopTour();
  } else moveWalk(dt);
  render();
}

function loadTextureSet(name) {
  const base = `assets/tex/${name}/${name}`;
  return Promise.all([
    texLoader.loadAsync(`${base}_diff_2k.jpg`),
    texLoader.loadAsync(`${base}_nor_gl_2k.jpg`),
    texLoader.loadAsync(`${base}_arm_2k.jpg`),
  ]).then(([diff, nor, arm]) => {
    diff.colorSpace = THREE.SRGBColorSpace;
    [diff, nor, arm].forEach(t => {
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = quality === 'high' ? 8 : 2;
      if (quality === 'low' && t.image) {
        // runtime downsample happens via renderer max size; keep 2k but lower anisotropy
      }
    });
    pbr[name] = { diff, nor, arm };
  });
}

async function boot() {
  if (MeshoptDecoder.ready) await MeshoptDecoder.ready;
  const hdriName = quality === 'low' ? '1k' : '2k';
  const [hdr] = await Promise.all([
    rgbeLoader.loadAsync(`assets/hdri/kloppenheim_06_puresky_${hdriName}.hdr`),
    ...Object.keys(TILE).map(loadTextureSet),
  ]);
  hdr.mapping = THREE.EquirectangularReflectionMapping;
  const pmrem = new THREE.PMREMGenerator(renderer);
  envTarget = pmrem.fromEquirectangular(hdr);
  scene.environment = envTarget.texture;
  scene.background = hdr;
  scene.backgroundBlurriness = 0.02;
  scene.environmentIntensity = 0.85;
  pmrem.dispose();

  buildShell();
  await furnish();

  document.getElementById('load')?.remove();
  setMode('walk');
  setupComposer();

  if (VIDEO) {
    document.body.classList.add('video');
    const [vw, vh] = (params.get('video') || '1280x720').split('x').map(Number);
    renderer.setSize(vw, vh, false);
    el.style.width = vw + 'px'; el.style.height = vh + 'px';
    camera.aspect = vw / vh; camera.fov = 68; camera.updateProjectionMatrix();
    composer?.setSize(vw, vh);
    gtaoPass?.setSize(vw, vh);
    layoutLabels(false);
    window.__tourLen = TOUR_LEN;
    window.__renderAt = t => { tourAt(t); render(); return true; };
    window.__look = (x,y,z,lx,ly,lz) => { camera.position.set(x,y,z); camera.lookAt(lx,ly,lz); render(); };
    window.__ready = true;
  } else {
    renderer.setAnimationLoop(frame);
  }
}

boot().catch(err => {
  console.error(err);
  if (loadn) loadn.textContent = 'Fout bij laden: ' + err.message;
});
