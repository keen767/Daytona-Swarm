// SwarmForge 3D view: search drones over a collapsed-building rubble field.
// Usage: const view = createScene(container, { getTick, onHud }); view.load(result);
import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

const DRONE_COLORS = [0x2b6cb0, 0xc2307a, 0x0f8c7a, 0xc98f00];
const PAPER = 0xeaefe9;
const RESCUE = 0xf26b1d;
const HOVER = 2.6;
const DRONE_SCALE = 1.7;

const cellToWorld = (x, y, n) => new THREE.Vector3(x - (n - 1) / 2, 0, y - (n - 1) / 2);
const hash = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
const smooth = (t) => t * t * (3 - 2 * t);

function buildDrone(color) {
  const g = new THREE.Group();
  const dark = new THREE.MeshStandardMaterial({ color: 0x1d2b36, roughness: 0.45, metalness: 0.35 });
  const paint = new THREE.MeshStandardMaterial({ color, roughness: 0.35, metalness: 0.2 });

  const body = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.12, 0.44), dark);
  body.castShadow = true;
  g.add(body);
  const shell = new THREE.Mesh(new THREE.SphereGeometry(0.17, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2), paint);
  shell.position.y = 0.06;
  shell.castShadow = true;
  g.add(shell);

  for (const a of [Math.PI / 4, -Math.PI / 4]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.04, 0.06), dark);
    arm.rotation.y = a;
    arm.castShadow = true;
    g.add(arm);
  }
  const rotors = [];
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0x2a3640, roughness: 0.6 });
  const discMat = new THREE.MeshBasicMaterial({ color: 0x55656f, transparent: true, opacity: 0.22, depthWrite: false });
  for (const [dx, dz] of [[0.35, 0.35], [-0.35, 0.35], [0.35, -0.35], [-0.35, -0.35]]) {
    const hub = new THREE.Group();
    hub.position.set(dx, 0.07, dz);
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.012, 0.05), bladeMat);
    const blade2 = blade.clone();
    blade2.rotation.y = Math.PI / 2;
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.005, 24), discMat);
    hub.add(blade, blade2, disc);
    g.add(hub);
    rotors.push(hub);
  }
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.05, 10, 8),
    new THREE.MeshBasicMaterial({ color }));
  led.position.set(0, -0.08, 0.2);
  g.add(led);
  return { group: g, rotors, led, paint, color };
}

function buildFootprint(color) {
  // The drone's 3x3 sensor window, projected on the ground.
  const grp = new THREE.Group();
  const fill = new THREE.Mesh(new THREE.PlaneGeometry(3, 3),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.2, depthWrite: false }));
  fill.rotation.x = -Math.PI / 2;
  const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(3, 3)),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.6 }));
  edge.rotation.x = -Math.PI / 2;
  grp.add(fill, edge);
  grp.position.y = 0.1;
  return grp;
}

function buildBeacon() {
  const g = new THREE.Group();
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.14, 20),
    new THREE.MeshStandardMaterial({ color: RESCUE, roughness: 0.5 }));
  base.position.y = 0.11;
  base.castShadow = true;
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.035, 8, 32),
    new THREE.MeshBasicMaterial({ color: RESCUE, transparent: true, opacity: 0.9 }));
  ring.rotation.x = Math.PI / 2;
  ring.position.y = 0.1;
  const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.3, 7, 20, 1, true),
    new THREE.MeshBasicMaterial({ color: RESCUE, transparent: true, opacity: 0.28, depthWrite: false, side: THREE.DoubleSide }));
  beam.position.y = 3.6;
  beam.visible = false;
  g.add(base, ring, beam);
  return { group: g, ring, beam };
}

export function createScene(container, { getTick, onHud } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(PAPER);
  scene.fog = new THREE.Fog(PAPER, 30, 62);

  const camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.1, 200);
  camera.position.set(-13, 15.5, 16.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0, 0);
  controls.enableDamping = true;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.45;
  controls.maxPolarAngle = 1.32;
  controls.minDistance = 10;
  controls.maxDistance = 48;
  controls.addEventListener("start", () => { controls.autoRotate = false; });

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8f9c94, 1.7));
  const sun = new THREE.DirectionalLight(0xffffff, 2.3);
  sun.position.set(12, 22, 9);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -15, right: 15, top: 15, bottom: -15, near: 1, far: 60 });
  sun.shadow.bias = -0.0005;
  scene.add(sun);

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(120, 120),
    new THREE.MeshStandardMaterial({ color: 0xd9e0da, roughness: 1 }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.02;
  ground.receiveShadow = true;
  scene.add(ground);

  let world = null;   // everything that belongs to the loaded result
  const clock = new THREE.Clock();

  function clearWorld() {
    if (!world) return;
    scene.remove(world.root);
    world.root.traverse((o) => { o.geometry?.dispose?.(); (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m?.dispose?.()); });
    world = null;
  }

  function load(result) {
    clearWorld();
    const map = result.map || { size: 20, walls: [], targets: [], starts: [] };
    const n = map.size || 20;
    const root = new THREE.Group();
    scene.add(root);
    const wallSet = new Set(map.walls.map(([x, y]) => x + "," + y));

    // Ground tiles: one instance per open cell, recoloured as drones explore.
    const open = [];
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (!wallSet.has(x + "," + y)) open.push([x, y]);
    const tiles = new THREE.InstancedMesh(new THREE.BoxGeometry(0.94, 0.08, 0.94),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 }), open.length);
    tiles.receiveShadow = true;
    const tileIndex = new Map();
    const m4 = new THREE.Matrix4();
    const base = new THREE.Color(0xf6f8f4);
    open.forEach(([x, y], i) => {
      m4.makeTranslation(cellToWorld(x, y, n).setY(0.04));
      tiles.setMatrixAt(i, m4);
      tiles.setColorAt(i, base);
      tileIndex.set(x + "," + y, i);
    });
    root.add(tiles);

    // Rubble: collapsed buildings of varying height; the border is a low perimeter wall.
    const rubble = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.85 }), map.walls.length);
    rubble.castShadow = true;
    rubble.receiveShadow = true;
    const q = new THREE.Quaternion(), s = new THREE.Vector3(), c = new THREE.Color();
    map.walls.forEach(([x, y], i) => {
      const border = x === 0 || y === 0 || x === n - 1 || y === n - 1;
      const r = hash(x, y);
      const h = border ? 0.35 : 0.45 + r * 1.35;
      const p = cellToWorld(x, y, n).setY(h / 2);
      q.setFromEuler(new THREE.Euler(border ? 0 : (r - 0.5) * 0.12, border ? 0 : (r - 0.5) * 0.5, 0));
      s.set(border ? 1 : 0.84 + r * 0.14, h, border ? 1 : 0.84 + (1 - r) * 0.14);
      m4.compose(p, q, s);
      rubble.setMatrixAt(i, m4);
      rubble.setColorAt(i, c.setHSL(0.56, 0.08, border ? 0.3 : 0.36 + r * 0.16));
    });
    root.add(rubble);

    const beacons = map.targets.map(([x, y]) => {
      const b = buildBeacon();
      b.group.position.copy(cellToWorld(x, y, n));
      root.add(b.group);
      return { key: x + "," + y, ...b };
    });

    const starts = map.starts && map.starts.length ? map.starts : [[1, 1], [2, 1], [1, 2], [2, 2]];
    const drones = starts.map((_, i) => {
      const d = buildDrone(DRONE_COLORS[i % 4]);
      d.group.scale.setScalar(DRONE_SCALE);
      const fp = buildFootprint(DRONE_COLORS[i % 4]);
      root.add(d.group, fp);
      return { ...d, footprint: fp, heading: 0, downAt: null };
    });

    world = { root, n, map, frames: result.frames || [], tiles, tileIndex, beacons, drones, starts,
              visitors: new Map(), painted: -1, crashed: result.status !== "completed" };
    paintUpTo(-1, true);
  }

  // Colour each explored tile by the drones that searched it; overlap shows as a darker mix.
  function paintUpTo(k, reset = false) {
    const w = world;
    if (reset) {
      w.visitors.clear();
      w.painted = -1;
      const base = new THREE.Color(0xf6f8f4);
      for (const i of w.tileIndex.values()) w.tiles.setColorAt(i, base);
      w.starts.forEach(([x, y], r) => addVisit(x, y, r));
    }
    for (let t = w.painted + 1; t <= k && t < w.frames.length; t++) {
      w.frames[t].robots.forEach((p, r) => { if (p) addVisit(p[0], p[1], r); });
      w.painted = t;
    }
    w.tiles.instanceColor.needsUpdate = true;
  }

  function addVisit(x, y, r) {
    const w = world, key = x + "," + y;
    const i = w.tileIndex.get(key);
    if (i === undefined) return;
    const set = w.visitors.get(key) || new Set();
    set.add(r);
    w.visitors.set(key, set);
    const mix = new THREE.Color(0, 0, 0);
    set.forEach((id) => mix.add(new THREE.Color(DRONE_COLORS[id % 4])));
    mix.multiplyScalar(1 / set.size);
    const tile = new THREE.Color(0xf6f8f4).lerp(mix, set.size > 1 ? 0.78 : 0.42);
    w.tiles.setColorAt(i, tile);
  }

  function posAt(r, k) {
    if (k < 0) return world.starts[r];
    const f = world.frames[Math.min(k, world.frames.length - 1)];
    return f ? f.robots[r] : world.starts[r];
  }

  function update(time) {
    const w = world;
    if (!w) return;
    const total = Math.max(1, w.frames.length);
    const tf = Math.max(0, Math.min(getTick ? getTick() : total, total));
    const k = Math.min(Math.floor(tf), total - 1);
    const a = smooth(Math.min(1, tf - Math.floor(tf)));
    if (tf >= total) paintUpTo(total - 1); else if (k - 1 < w.painted) paintUpTo(k - 1, true); else paintUpTo(k - 1);

    // Victims: pulse until found, then a rescue flare.
    // A victim counts as found once the drone is past the midpoint of the move onto it.
    const shown = tf >= total ? w.frames[total - 1] : (a > 0.5 ? w.frames[k] : w.frames[k - 1]);
    const found = new Set((shown ? shown.found_targets : []).map(([x, y]) => x + "," + y));
    w.beacons.forEach((b) => {
      const hit = found.has(b.key);
      b.beam.visible = hit;
      const pulse = hit ? 1 : 1 + 0.35 * Math.sin(time * 4);
      b.ring.scale.setScalar(pulse);
      b.ring.material.opacity = hit ? 0.95 : 0.55 + 0.35 * Math.sin(time * 4);
    });

    w.drones.forEach((d, r) => {
      const from = posAt(r, k - 1), to = posAt(r, k);
      if (!to) {                       // offline: fall to the ground where it was last seen
        const last = from || d.lastSeen || w.starts[r];
        d.lastSeen = last;
        if (d.downAt === null) d.downAt = time;
        const fall = Math.min(1, (time - d.downAt) / 0.8);
        const p = cellToWorld(last[0], last[1], w.n);
        d.group.position.set(p.x, HOVER + (0.12 - HOVER) * fall * fall, p.z);
        d.group.rotation.set(0.5 * fall, d.heading, 0.35 * fall);
        d.led.material.color.set(0xb42318);
        d.paint.color.set(0x8a949a);
        d.footprint.visible = false;
        return;
      }
      if (d.downAt !== null) {         // replay restarted: bring it back
        d.downAt = null;
        d.led.material.color.set(d.color);
        d.paint.color.set(d.color);
        d.footprint.visible = true;
      }
      d.lastSeen = to;
      const pa = cellToWorld(...(from || to), w.n), pb = cellToWorld(...to, w.n);
      const p = pa.clone().lerp(pb, tf >= total ? 1 : a);
      const moving = pb.distanceToSquared(pa) > 0.01 && tf < total;
      if (moving) d.heading = Math.atan2(pb.x - pa.x, pb.z - pa.z);
      d.group.position.set(p.x, HOVER + 0.07 * Math.sin(time * 3 + r * 1.7), p.z);
      const tilt = moving ? 0.22 * Math.sin(Math.PI * a) : 0;
      d.group.rotation.set(tilt, d.heading, 0, "YXZ");
      d.rotors.forEach((h, i) => { h.rotation.y += (i % 2 ? -1 : 1) * 0.9; });
      d.footprint.position.set(p.x, 0.1, p.z);
    });

    if (onHud) onHud({ tick: Math.min(total, Math.floor(tf) + 1), total, found: found.size, targets: w.beacons.length });
  }

  function resize() {
    const wdt = container.clientWidth, hgt = container.clientHeight;
    if (!wdt || !hgt) return;
    renderer.setSize(wdt, hgt, false);
    camera.aspect = wdt / hgt;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);
  resize();

  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) controls.autoRotate = false;
  renderer.setAnimationLoop(() => {
    const time = clock.getElapsedTime();
    update(time);
    controls.update();
    renderer.render(scene, camera);
  });

  return { load, resetView: () => { camera.position.set(-13, 15.5, 16.5); controls.target.set(0, 0, 0); controls.autoRotate = !reduce; } };
}
