// A field panel: a field an agent made (made.py, /api/field?path=), each of its meshes (/api/mesh?made=) drawn once
// and repeated at its spots with InstancedMesh, so a few kinds of plant fill thousands of spots.
//
// How it looks is the agent's: the field's "scene" (sky panorama, ground texture, sun, shadows, haze, where you start;
// made.py). Without a scene: Helios's look (helios_look.js) on plain soil under a pale sky.
//
// Walking: near plants are full meshes, plants beyond `near` metres are flat cut-outs (two crossed pictures of the
// plant, made here once per kind), so a field of thousands of plants stays smooth. Each plant is full or cut-out by
// its own distance from the eye (a circle round you, not blocks). With a scene, cut-outs hold the plant's own colours
// and are lit and shaded by the scene's sun like the full plants, so the change from one to the other is slight.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { panning, heliosButtons } from "./plant3d.js";
import { heliosMaterial } from "./helios_look.js";

const words = (s) => s.replaceAll("_", " ");
const RAD = Math.PI / 180;
// full-detail plants drawn at once, by the Detail setting (each plant is tens of thousands of triangles)
const DETAIL = { Low: 250, Medium: 700, High: 1800 };
const HEIGHTS = { "Ground, 0.3 m": 0.3, "Cart, 1 m": 1.0, "Standing, 1.6 m": 1.6, "Drone, 4 m": 4, "Drone, 15 m": 15 };

export function viewField(p, box, onClose, { el, say }) {
  let closed = false;
  const ctl = new AbortController();
  onClose(() => { closed = true; ctl.abort(); });
  (async () => {
    const field = await fetch("/api/field?" + new URLSearchParams({ path: p.field }), { signal: ctl.signal }).then((r) => r.json());
    if (!field.ok) throw new Error(field.error);
    box.replaceChildren(`Loading ${field.plants.length} plants for ${field.layout.length} spots…`);
    const loader = new GLTFLoader(), tl = new THREE.TextureLoader();
    const img = (path) => path ? tl.loadAsync("/api/asset?" + new URLSearchParams({ path })) : Promise.resolve(null);
    const sc = field.scene || {};
    const [loaded, skyTex, groundTex] = await Promise.all([
      Promise.all(field.plants.map((x) => loader.loadAsync("/api/mesh?" + new URLSearchParams({ made: x.mesh })))),
      img(sc.sky?.image), img(sc.ground?.image)]);
    if (!closed) draw(field, loaded, skyTex, groundTex);
  })().catch((e) => { if (!closed) box.replaceChildren(el("p", { class: "error" }, String(e))); });

  function draw(field, loaded, skyTex, groundTex) {
    const sc = field.scene || {}, lit = Object.keys(sc).length > 0;     // lit: the agent's scene, three.js lights
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    if (lit) { renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.1; }
    renderer.shadowMap.enabled = !!sc.shadows;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    const scene = new THREE.Scene();

    // ---- sky, light, haze, ground (the agent's scene) ----
    const sunDir = (() => {
      const e = (sc.sun?.elevation ?? 45) * RAD, a = (sc.sun?.azimuth ?? 30) * RAD;
      return new THREE.Vector3(Math.cos(e) * Math.cos(a), Math.sin(e), Math.cos(e) * Math.sin(a)).normalize();
    })();
    const sun = new THREE.DirectionalLight(sc.sun?.color ?? "#fff3e0", sc.sun?.intensity ?? 2.6);
    const hemi = new THREE.HemisphereLight("#dfe8f0", "#5a4636", sc.ambient ?? 0.9);
    sun.castShadow = !!sc.shadows;
    sun.shadow.mapSize.set(4096, 4096); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.01;
    scene.add(sun, sun.target, hemi);
    if (skyTex) {
      skyTex.mapping = THREE.EquirectangularReflectionMapping;
      skyTex.colorSpace = THREE.SRGBColorSpace;
      scene.background = skyTex;
      const pm = new THREE.PMREMGenerator(renderer);
      scene.environment = pm.fromEquirectangular(skyTex).texture;
      scene.environmentIntensity = 0.6;
      pm.dispose();
    } else scene.background = new THREE.Color(sc.sky?.color ?? "#cfe0ee");
    if (sc.haze) scene.fog = new THREE.Fog(sc.haze.color ?? "#c8ccc8", sc.haze.near ?? 40, sc.haze.far ?? 400);

    const L = field.plot.length, W = field.plot.width;
    const groundSize = sc.ground?.size ?? (lit ? Math.max(400, 10 * Math.max(L, W)) : Math.max(L, W) + 0.4);
    let groundMat;
    if (groundTex) {
      groundTex.colorSpace = THREE.SRGBColorSpace;
      groundTex.wrapS = groundTex.wrapT = THREE.RepeatWrapping;
      const tile = sc.ground?.tile ?? 2;
      groundTex.repeat.set(groundSize / tile, groundSize / tile);
      groundTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
      groundMat = new THREE.MeshStandardMaterial({ map: groundTex, roughness: 1, color: sc.ground?.color ?? "#ffffff" });
    } else {
      const c = new THREE.Color(sc.ground?.color ?? "#7a5c3e");
      groundMat = lit ? new THREE.MeshStandardMaterial({ color: c, roughness: 1 }) : heliosMaterial({ color: c });
    }
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(groundSize, groundSize), groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(L / 2, -0.002, W / 2);
    ground.receiveShadow = true;
    scene.add(ground);

    // ---- the kinds of plant: their parts (geometry in the plant's own frame) and a cut-out for far away ----
    let tallest = 0;
    const kinds = loaded.map((g) => {
      g.scene.updateMatrixWorld(true);
      const box3 = new THREE.Box3().setFromObject(g.scene);
      tallest = Math.max(tallest, box3.max.y);
      const parts = [];
      g.scene.traverse((o) => {
        if (!o.isMesh) return;
        let n = o;
        while (n && !n.userData.organ) n = n.parent;
        const geo = o.geometry.clone().applyMatrix4(o.matrixWorld);
        let mat;
        if (lit) {
          mat = o.material;
          mat.side = THREE.DoubleSide;
          if (mat.transparent && !mat.alphaTest) { mat.transparent = false; mat.alphaTest = 0.5; }
        } else mat = heliosMaterial(o.material);
        parts.push({ geo, mat, organ: n?.userData.organ ?? "other" });
      });
      return { parts, box: box3, cut: cutOut(parts, box3) };
    });

    // two crossed pictures of the plant (from +z and from +x), lit like the scene, on two vertical quads
    function cutOut(parts, b) {
      const r = Math.max(0.02, ...[b.min.x, b.max.x, b.min.z, b.max.z].map(Math.abs)), h = Math.max(0.02, b.max.y);
      const H = 512, Wd = Math.max(64, Math.min(1024, Math.round((H * 2 * r) / h)));
      const rt = new THREE.WebGLRenderTarget(2 * Wd, H, { samples: 4 });
      rt.texture.colorSpace = THREE.SRGBColorSpace;
      const s = new THREE.Scene();
      s.environment = scene.environment;
      s.environmentIntensity = scene.environmentIntensity;
      const sunC = sun.clone();
      sunC.position.copy(sunDir).multiplyScalar(5);
      s.add(sunC, sunC.target, hemi.clone());
      // with a scene: the plant's own colours (unlit), lit later by the scene where the cut-out stands
      const flat = lit ? parts.map((x) => new THREE.MeshBasicMaterial({ map: x.mat.map ?? null, color: x.mat.color ?? 0xffffff,
        vertexColors: !!x.mat.vertexColors, alphaTest: x.mat.alphaTest || 0, side: THREE.DoubleSide })) : [];
      parts.forEach((x, n) => s.add(new THREE.Mesh(x.geo, lit ? flat[n] : x.mat)));
      const cam = new THREE.OrthographicCamera(-r, r, h, 0, 0.1, 20);
      const wasAlpha = renderer.getClearAlpha(), wasColor = renderer.getClearColor(new THREE.Color());
      renderer.setClearColor(0x000000, 0);
      renderer.setRenderTarget(rt);
      renderer.setScissorTest(true);
      [[0, 0, 1], [1, 1, 0]].forEach(([k, x, z]) => {     // view k: from +z, then from +x
        cam.position.set(x * 5, 0, z * 5); cam.lookAt(0, 0, 0); cam.updateMatrixWorld();
        renderer.setViewport(k * Wd, 0, Wd, H); renderer.setScissor(k * Wd, 0, Wd, H);
        renderer.clear(); renderer.render(s, cam);
      });
      renderer.setScissorTest(false);
      renderer.setRenderTarget(null);
      renderer.setClearColor(wasColor, wasAlpha);
      flat.forEach((x) => x.dispose());
      const a = new THREE.PlaneGeometry(2 * r, h).translate(0, h / 2, 0);
      const bq = a.clone().rotateY(Math.PI / 2);
      const uv = (g, u0) => { const t = g.attributes.uv; for (let i = 0; i < t.count; i++) t.setX(i, u0 + 0.5 * t.getX(i)); };
      uv(a, 0); uv(bq, 0.5);
      let geo = mergeTwo(a, bq), mat;
      if (lit) {
        // both faces of each quad, each with its own facing: a cut-out is lit like leaves facing those ways
        const back = geo.clone();
        const ix = back.index.array;
        for (let i = 0; i < ix.length; i += 3) { const t = ix[i + 1]; ix[i + 1] = ix[i + 2]; ix[i + 2] = t; }
        const bn = back.attributes.normal;
        for (let i = 0; i < bn.count; i++) bn.setXYZ(i, -bn.getX(i), -bn.getY(i), -bn.getZ(i));
        geo = mergeTwo(geo, back);
        mat = new THREE.MeshStandardMaterial({ map: rt.texture, alphaTest: 0.4, roughness: 1, metalness: 0, alphaToCoverage: true });
      } else {
        mat = new THREE.MeshBasicMaterial({ map: rt.texture, alphaTest: 0.4, side: THREE.DoubleSide, alphaToCoverage: true });
        mat.toneMapped = false;
      }
      return { geo, mat, rt };
    }

    // ---- each kind's spots as full meshes (near the eye) and cut-outs (beyond), chosen plant by plant ----
    const spots = field.layout.length, area = Math.max(1, L * W);
    let budget = DETAIL.Medium, near = 1;
    const pickable = [], sets = [];
    const turn = new THREE.Matrix4(), place = new THREE.Matrix4(), m = new THREE.Matrix4();
    const lastEye = new THREE.Vector3(1e9, 0, 0);
    kinds.forEach((kind, k) => {
      const mine = field.layout.filter((x) => x[3] === k);
      if (!mine.length) return;
      const xz = new Float32Array(2 * mine.length), mats = new Float32Array(16 * mine.length);
      mine.forEach(([x, z, deg], n) => {
        turn.makeRotationY(deg * RAD); place.makeTranslation(x, 0, z);
        m.multiplyMatrices(place, turn).toArray(mats, 16 * n);
        xz[2 * n] = x; xz[2 * n + 1] = z;
      });
      const inst = (geo, mat) => {
        const o = new THREE.InstancedMesh(geo, mat, mine.length);
        o.count = 0; o.frustumCulled = false;
        o.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        o.castShadow = !!sc.shadows; o.receiveShadow = !!sc.shadows && lit;
        scene.add(o);
        return o;
      };
      const full = kind.parts.map((part) => {
        const o = inst(part.geo, part.mat);
        pickable.push({ mesh: o, k, organ: part.organ });
        return o;
      });
      const cut = inst(kind.cut.geo, kind.cut.mat);
      pickable.push({ mesh: cut, k, organ: null });
      sets.push({ n: mine.length, xz, mats, full, cut });
    });
    function build() {   // how far full plants reach: a half circle in front of the eye holds about `budget` plants
      near = Math.min(25, Math.max(1.2, Math.sqrt((2 * budget) / (Math.PI * (spots / area)))));
      lastEye.set(1e9, 0, 0);
    }
    function detailFor(eye) {        // full plants within `near` of the eye, cut-outs beyond
      if (eye.distanceTo(lastEye) < 0.1) return;
      lastEye.copy(eye);
      const r2 = eye.y < near * 2 + tallest ? near * near : -1;
      sets.forEach((st) => {
        const fa = st.full[0]?.instanceMatrix.array, ca = st.cut.instanceMatrix.array;
        let nf = 0, nc = 0;
        for (let i = 0; i < st.n; i++) {
          const dx = st.xz[2 * i] - eye.x, dz = st.xz[2 * i + 1] - eye.z;
          const mi = st.mats.subarray(16 * i, 16 * i + 16);
          if (fa && dx * dx + dz * dz < r2) { fa.set(mi, 16 * nf); nf++; } else { ca.set(mi, 16 * nc); nc++; }
        }
        st.full.forEach((o, j) => {
          if (j) o.instanceMatrix.array.set(fa.subarray(0, 16 * nf));
          o.count = nf; o.visible = nf > 0;
          o.instanceMatrix.clearUpdateRanges(); o.instanceMatrix.addUpdateRange(0, 16 * nf); o.instanceMatrix.needsUpdate = true;
        });
        st.cut.count = nc; st.cut.visible = nc > 0;
        st.cut.instanceMatrix.clearUpdateRanges(); st.cut.instanceMatrix.addUpdateRange(0, 16 * nc); st.cut.instanceMatrix.needsUpdate = true;
      });
    }

    // ---- camera, orbit and walking ----
    const camera = new THREE.PerspectiveCamera(50, 1, 0.02, Math.max(2000, groundSize * 1.5));
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.maxPolarAngle = Math.PI / 2 - 0.03;     // never below the ground (it cannot be seen from beneath)
    const stage = el("div", { class: "stage field-stage" }, renderer.domElement);
    const fwd = new THREE.Vector3();
    // The sun's shadow box. A field that fits (with its shadows) in 80 m gets one fixed box over all of it, so its
    // shadows never move; a bigger field gets a 30 m box that follows the view, moved in whole shadow-map texels.
    const shadowReach = tallest / Math.max(0.15, sunDir.y) * Math.hypot(sunDir.x, sunDir.z);
    const fieldRadius = Math.hypot(L, W) / 2 + shadowReach + 0.5;
    const fixedShadows = fieldRadius <= 40;
    function shadowsFollow() {
      if (!sc.shadows) return;
      if (fixedShadows) {
        if (sun.userData.fixed) return;
        const c = new THREE.Vector3(L / 2, 0, W / 2);
        sun.target.position.copy(c); sun.position.copy(c).addScaledVector(sunDir, 60);
        const s = sun.shadow.camera;
        s.left = s.bottom = -fieldRadius; s.right = s.top = fieldRadius; s.near = 1; s.far = 140;
        s.updateProjectionMatrix(); sun.target.updateMatrixWorld(); sun.userData.fixed = true;
        return;
      }
      camera.getWorldDirection(fwd);
      const span = 30;
      const flat = new THREE.Vector3(fwd.x, 0, fwd.z);
      if (flat.lengthSq() < 1e-6) flat.set(1, 0, 0);
      const c = camera.position.clone().addScaledVector(flat.normalize(), span * 0.6);
      c.y = 0;
      // move the box only in whole shadow-map texels (in the light's own x/y), so shadow edges stay put as you walk
      const texel = (2 * span) / sun.shadow.mapSize.x;
      const right = new THREE.Vector3(0, 1, 0).cross(sunDir);
      if (right.lengthSq() > 1e-8) {
        right.normalize();
        const up = sunDir.clone().cross(right).normalize();
        const a = c.dot(right), b = c.dot(up);
        c.addScaledVector(right, Math.round(a / texel) * texel - a).addScaledVector(up, Math.round(b / texel) * texel - b);
      }
      sun.target.position.copy(c);
      sun.position.copy(c).addScaledVector(sunDir, 60);
      const s = sun.shadow.camera;
      s.left = s.bottom = -span; s.right = s.top = span; s.near = 1; s.far = 140;
      s.updateProjectionMatrix();
    }
    if (!sc.shadows) { sun.position.copy(sunDir).multiplyScalar(60).add(new THREE.Vector3(L / 2, 0, W / 2)); sun.target.position.set(L / 2, 0, W / 2); }

    let asked = false;
    const frame = () => {
      if (camera.position.y < 0.05) camera.position.y = 0.05;
      if (controls.target.y < 0) controls.target.y = 0;
      detailFor(camera.position); shadowsFollow(); renderer.render(scene, camera); };
    const render = () => {
      if (asked) return;
      asked = true;
      requestAnimationFrame(() => { asked = false; frame(); });
    };
    controls.addEventListener("change", render);
    const dragMode = panning(THREE, controls, renderer.domElement, el, render);

    // walk: drag to look around, W A S D or the arrow keys to walk, Shift to run; the eye stays at its height
    const walk = { on: false, yaw: 0, pitch: -0.05, height: sc.start?.height ?? 1.0, keys: new Set(), last: 0, drag: null };
    const canvas = renderer.domElement;
    const aim = () => {
      const d = new THREE.Vector3(Math.cos(walk.pitch) * Math.cos(walk.yaw), Math.sin(walk.pitch), Math.cos(walk.pitch) * Math.sin(walk.yaw));
      camera.lookAt(camera.position.clone().add(d));
    };
    const walkButton = el("button", { type: "button", title: "Walk through the field: drag to look around; W A S D or the arrow keys to walk; Shift to run; Esc stops",
      onclick: () => setWalk(!walk.on) }, "Walk");
    function setWalk(on) {
      walk.on = on;
      controls.enabled = !on;
      walkButton.textContent = on ? "Walking (Esc: stop)" : "Walk";
      walkButton.classList.toggle("on", on);
      if (on) {
        camera.getWorldDirection(fwd);
        walk.yaw = Math.atan2(fwd.z, fwd.x);
        walk.pitch = Math.max(-1.2, Math.min(1.2, Math.asin(fwd.y)));
        camera.position.y = walk.height;
        aim();
        canvas.focus({ preventScroll: true });
      } else {
        camera.getWorldDirection(fwd);
        controls.target.copy(camera.position).addScaledVector(fwd, Math.max(2, walk.height * 3));
        controls.update();
      }
      render();
    }
    function step(t) {
      if (closed || !walk.on || !walk.keys.size) { walk.last = 0; return; }
      const dt = walk.last ? Math.min(0.1, (t - walk.last) / 1000) : 0;
      walk.last = t;
      const k = walk.keys, speed = (k.has("shift") ? 5 : 1.4) * dt;
      const f = (k.has("w") || k.has("arrowup") ? 1 : 0) - (k.has("s") || k.has("arrowdown") ? 1 : 0);
      const r = (k.has("d") ? 1 : 0) - (k.has("a") ? 1 : 0);
      const turnBy = (k.has("arrowright") ? 1 : 0) - (k.has("arrowleft") ? 1 : 0);
      walk.yaw += turnBy * 1.4 * dt;
      camera.position.x += (Math.cos(walk.yaw) * f - Math.sin(walk.yaw) * r) * speed;
      camera.position.z += (Math.sin(walk.yaw) * f + Math.cos(walk.yaw) * r) * speed;
      camera.position.y = walk.height;
      aim();
      frame();
      requestAnimationFrame(step);
    }
    const WALK_KEYS = ["w", "a", "s", "d", "arrowup", "arrowdown", "arrowleft", "arrowright", "shift"];
    canvas.addEventListener("keydown", (e) => {
      if (!walk.on) return;
      const key = e.key.toLowerCase();
      if (key === "escape") { setWalk(false); return; }
      if (!WALK_KEYS.includes(key)) return;
      e.preventDefault(); e.stopPropagation();
      const was = walk.keys.size;
      walk.keys.add(key);
      if (!was) requestAnimationFrame(step);
    }, true);
    canvas.addEventListener("keyup", (e) => { walk.keys.delete(e.key.toLowerCase()); }, true);
    canvas.addEventListener("blur", () => walk.keys.clear());
    canvas.addEventListener("pointerdown", (e) => { if (walk.on) { walk.drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); } });
    canvas.addEventListener("pointermove", (e) => {
      if (!walk.on || !walk.drag) return;
      walk.yaw += (e.clientX - walk.drag[0]) * 0.004;
      walk.pitch = Math.max(-1.4, Math.min(1.4, walk.pitch - (e.clientY - walk.drag[1]) * 0.004));
      walk.drag = [e.clientX, e.clientY];
      aim(); render();
    });
    canvas.addEventListener("pointerup", () => { walk.drag = null; });
    const heightSel = el("select", { title: "Eye height when walking", onchange: () => {
      walk.height = Number(heightSel.value);
      if (walk.on) { camera.position.y = walk.height; aim(); render(); }
    } }, ...Object.entries(HEIGHTS).map(([n, v]) => el("option", { value: String(v) }, n)));
    if (!Object.values(HEIGHTS).includes(walk.height)) heightSel.prepend(el("option", { value: String(walk.height) }, `Eye ${walk.height} m (the field's)`));
    heightSel.value = String(walk.height);
    const detailSel = el("select", { title: "How many plants are drawn in full near you (the rest are flat cut-outs)", onchange: () => {
      budget = DETAIL[detailSel.value]; build(); render();
    } }, ...Object.keys(DETAIL).map((n) => el("option", { value: n }, `Detail: ${n.toLowerCase()}`)));
    detailSel.value = "Medium";

    const VIEWS = {     // the presentation's oblique camera (2 m up, about 50 degrees down), from above, along the rows
      "Oblique, 2 m up": () => { camera.position.set(L / 2, 2, W / 2 + 2 / Math.tan(50 * RAD)); controls.target.set(L / 2, 0, W / 2); },
      "From above": () => { camera.position.set(L / 2, Math.max(2, 1.4 * Math.max(L, W)), W / 2 + 0.001); controls.target.set(L / 2, 0, W / 2); },
      "Along the rows": () => { camera.position.set(-0.6, 0.9 * tallest, W / 2); controls.target.set(L / 2, 0.6 * tallest, W / 2); },
      "Whole field": () => { const size = Math.max(L, W, tallest); camera.position.set(L / 2 + 0.6 * size, tallest / 2 + 0.9 * size, W / 2 + 1.3 * size); controls.target.set(L / 2, tallest / 2, W / 2); },
    };
    const look = (name) => { if (walk.on) setWalk(false); VIEWS[name](); controls.update(); render(); };
    function start() {
      const s = sc.start;
      if (!s) { look("Oblique, 2 m up"); return; }
      const h = s.height ?? 1.0, a = (s.heading ?? 0) * RAD;
      camera.position.set(s.x ?? 0, h, s.z ?? 0);
      controls.target.set(camera.position.x + Math.cos(a) * 3, Math.max(0, h - 0.3), camera.position.z + Math.sin(a) * 3);
      controls.update();
      if (s.walk !== false) setWalk(true); else render();
    }

    const picked = el("span", { role: "status" }, "Click a plant to see which it is. Drag to turn, scroll to zoom; " +
      "move with Shift + drag, a right-drag or “Drag: move”. Walk: drag to look, W A S D or arrows to walk, Shift to run.");
    let down = null;
    canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      const r = canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
      ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera);
      const vis = pickable.filter((x) => x.mesh.visible);
      const hit = ray.intersectObjects(vis.map((x) => x.mesh), false)[0];
      const part = hit && vis.find((x) => x.mesh === hit.object);
      const where = hit ? `, ${hit.distance.toFixed(1)} m away` : "";
      picked.textContent = part ? `${field.plants[part.k].label}: ${part.organ ? words(part.organ) + ", " + (100 * hit.point.y).toFixed(0) + " cm above the ground" : "a far plant (cut-out)"}${where} ` +
        `(${field.counts[part.k]} spots).` : "Ground.";
    });

    const full = el("button", { type: "button", title: "Show only the field, filling the screen (Esc leaves)",
      onclick: () => (document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen()).catch(() => {}) }, "Full screen");
    const onFull = () => { full.textContent = document.fullscreenElement === stage ? "Leave full screen" : "Full screen"; canvas.focus({ preventScroll: true }); };
    document.addEventListener("fullscreenchange", onFull);
    const summary = `${L.toFixed(2)} × ${W.toFixed(2)} m, ${field.layout.length} plants: ` +
      field.plants.map((x, k) => `${x.label} × ${field.counts[k]}`).join(", ") + ".";
    const looks = lit ? ` Scene: ${[skyTex && "sky panorama", groundTex && "ground texture", sc.shadows && "shadows", sc.haze && "haze"].filter(Boolean).join(", ") || "lights only"}.` : " Helios look (the field gives no scene).";
    // Helios's own picture of this view (plants nearest the camera, with Helios's shadows): the camera's aim point is
    // the orbit target, or straight ahead when walking
    const aimAt = { get target() {
      if (!walk.on) return controls.target;
      camera.getWorldDirection(fwd);
      return camera.position.clone().addScaledVector(fwd, 3);
    } };
    // with a scene the panel shows the plants' own colours under its light: Helios's exact colour mode is the match
    const hb = say ? heliosButtons(el, say, p, camera, aimAt, () => !!lit).slice(0, 1) : [];
    box.replaceChildren(
      el("div", { class: "bar3d" }, walkButton, heightSel, detailSel, full, dragMode,
        ...Object.keys(VIEWS).map((v) => el("button", { type: "button", onclick: () => look(v) }, v)), ...hb),
      field.notes ? el("details", { class: "note" }, el("summary", {}, summary + looks + " How it was made"), el("p", {}, field.notes))
        : el("p", { class: "note" }, summary + looks),
      stage, el("div", { class: "bar3d source" }, picked, el("span", {}, field.path)));

    build();
    let first = true;
    const fit = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = stage;
      if (!w || !h) return;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (first) { first = false; start(); } else render();
    });
    fit.observe(stage);
    onClose(() => {
      walk.on = false;
      fit.disconnect();
      document.removeEventListener("fullscreenchange", onFull);
      controls.dispose();
      sets.forEach((st) => [...st.full, st.cut].forEach((o) => o.dispose()));
      kinds.forEach((k) => { k.parts.forEach((x) => { x.geo.dispose(); x.mat.map?.dispose(); x.mat.dispose(); }); k.cut.geo.dispose(); k.cut.mat.dispose(); k.cut.rt.dispose(); });
      loaded.forEach((g) => g.scene.traverse((o) => { if (o.isMesh) { o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } }));
      [skyTex, groundTex].forEach((t) => t?.dispose());
      scene.environment?.dispose();
      ground.geometry.dispose(); groundMat.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    });
  }
}

// two plane geometries (position, normal, uv) as one
function mergeTwo(a, b) {
  const g = new THREE.BufferGeometry();
  for (const name of ["position", "normal", "uv"]) {
    const x = a.attributes[name], y = b.attributes[name];
    const arr = new Float32Array(x.array.length + y.array.length);
    arr.set(x.array); arr.set(y.array, x.array.length);
    g.setAttribute(name, new THREE.BufferAttribute(arr, x.itemSize));
  }
  const n = a.attributes.position.count;
  g.setIndex([...a.index.array, ...Array.from(b.index.array, (v) => v + n)]);
  a.dispose(); b.dispose();
  return g;
}
