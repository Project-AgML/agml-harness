// A 3D panel: 1 to 6 plants side by side at one scale. The meshes (GLB, one node per organ) are made by the server;
// the panel asks every two seconds until they are ready.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { heliosMaterial } from "./helios_look.js";
import { adjustDrawer } from "./adjust.js";

const COLOURS = ["#4c9f50", "#d9a21b", "#8a6bd1", "#d1603d", "#2f8fb8", "#c2518f", "#7a8a2e", "#5b6f8f", "#b08968", "#3aa692"];
const GRIDS = [0.01, 0.05, 0.1, 0.5, 1];           // m
const words = (s) => s.replaceAll("_", " ");
const query = (p, i) => new URLSearchParams({ library: p.library, plant: i, ...(p.stage != null ? { stage: p.stage } : {}) });
// What the panel shows, left to right: the library's plants, then edited copies (edits.py), each with its own query.
// A panel of meshes an agent made (made.py) has `meshes` instead: [{path, label}].
const entries = (p) => [...(p.plants ?? []).map((i) => ({ q: query(p, i), label: `Plant ${i}` })),
  ...(p.meshes ?? []).map((m) => ({ q: new URLSearchParams({ made: m.path }), label: m.label })),
  ...(p.edits ?? []).map((e) => ({ q: new URLSearchParams({ edit: e }), label: `Edited (${e.slice(-6)})` }))];

// "Save to a library version": the panel's edits (the latest of each plant) into custom library <name>, as its next
// version or in place of its latest. The library the plants came from is never changed.
function saveForm(p, el, say) {
  const name = el("input", { type: "text", placeholder: "custom library name, e.g. wheat-short-awns", size: 30,
    pattern: "[a-z0-9][a-z0-9-]{0,39}", "aria-label": "Custom library name" });
  const mode = el("select", { "aria-label": "New version or replace" },
    el("option", { value: "new" }, "as a new version"), el("option", { value: "replace" }, "replacing its latest version"));
  const why = el("input", { type: "text", placeholder: "what this version is for (optional)", size: 34, "aria-label": "What this version is for" });
  const status = el("span", { class: "hint" });
  const go = el("button", { type: "button", onclick: () => {
    if (!/^[a-z0-9][a-z0-9-]{0,39}$/.test(name.value)) { status.textContent = "Name: lower-case letters, digits and dashes."; return; }
    say({ type: "save_version", library: p.library, edits: p.edits, name: name.value, mode: mode.value, asked: why.value });
    status.textContent = "Saving… the new version opens when it is built (about a minute per edited plant).";
    go.disabled = true;
    setTimeout(() => { go.disabled = false; }, 6000);
  } }, "Save");
  return el("div", { class: "bar3d" }, el("span", {}, "Save the edited plants to a library version:"), name, mode, why, go, status);
}

// One colour per organ. A leaf cut out of a rectangle by its texture keeps that outline, without the texture's colours.
function organMaterial(colour, source) {
  const m = new THREE.MeshStandardMaterial({ color: colour, roughness: 0.85, side: THREE.DoubleSide, flatShading: true,
    map: source.map, alphaTest: source.alphaTest });
  if (source.map) m.onBeforeCompile = (s) => {
    s.fragmentShader = s.fragmentShader.replace("#include <map_fragment>", "diffuseColor.a *= texture2D(map, vMapUv).a;");
  };
  return m;
}

// Moving the view: right-drag or Shift + drag (OrbitControls), the arrow keys once the view is clicked, or a plain
// drag after "Drag: move" (for a trackpad, where a right-drag is awkward).
export function panning(THREE, controls, canvas, el, render) {
  canvas.tabIndex = 0;
  controls.listenToKeyEvents(canvas);
  controls.keyPanSpeed = 20;
  controls.screenSpacePanning = true;
  canvas.addEventListener("pointerdown", () => canvas.focus({ preventScroll: true }));
  let move = false;
  const button = el("button", { type: "button", title: "What a plain drag does", onclick: () => {
    move = !move;
    controls.mouseButtons.LEFT = move ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
    controls.touches.ONE = move ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE;
    button.textContent = move ? "Drag: move" : "Drag: turn";
    render();
  } }, "Drag: turn");
  return button;
}

// The camera of a drawn 3D panel, for a Helios picture of the same view: position, target (viewer frame), fov.
export function cameraOf(camera, controls) {
  const r = (v) => [v.x, v.y, v.z].map((x) => +x.toFixed(4));
  return { position: r(camera.position), target: r(controls.target), fov: camera.fov,
    aspect: +camera.aspect.toFixed(4) };
}

// Two buttons on every 3D panel: Helios's own picture of the view on screen, and Helios's own interactive window.
// exact(): whether the panel shows Helios's exact colours, which the picture then uses too.
export function heliosButtons(el, say, p, camera, controls, exact = () => false) {
  const ask = (kind, b, busy) => {
    say({ type: kind, panel: p.id, camera: cameraOf(camera, controls), exact: exact() });
    const was = b.textContent;
    b.disabled = true;
    b.textContent = busy;
    setTimeout(() => { b.disabled = false; b.textContent = was; }, 5000);
  };
  const picture = el("button", { type: "button", title: "Helios draws this view itself (a few seconds); the picture opens as a panel beside this one",
    onclick: () => ask("helios_picture", picture, "Helios is drawing…") }, "Helios picture");
  const window_ = el("button", { type: "button", title: "Open these plants in Helios's own window on this computer (turn them with the mouse there)",
    onclick: () => ask("helios_window", window_, "Opening…") }, "Open in Helios");
  return [picture, window_];
}

export function view3d(p, box, onClose, { el, build, say }) {
  const ctl = new AbortController();
  let closed = false;
  onClose(() => { closed = true; ctl.abort(); });
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const items = entries(p);
  const states = async () => Promise.all(items.map((x) => fetch("/api/plant3d?" + x.q, { signal: ctl.signal }).then((r) => r.json())));

  (async () => {
    for (;;) {
      const s = await states();
      if (closed) return;
      if (s.every((x) => x.state === "ready")) return await draw(p, box, onClose, el, s.map((x) => x.meta), say);
      const said = new Map();      // plants with the same message share a line
      s.forEach((x, k) => {
        const text = { ready: "ready", building: "being rebuilt in Helios…", failed: `could not be built. ${x.error}`,
          missing: `not built yet. ${x.error ?? ""}` }[x.state];
        said.set(text, [...(said.get(text) ?? []), items[k].label]);
      });
      box.replaceChildren(...[...said].map(([text, labels]) => el("p", { class: text.startsWith("could not") ? "error" : "" },
        `${labels.join(", ")}: ${text}`)));
      if (s.some((x) => x.image)) box.append(el("p", { class: "note" }, "Stored pictures until then:"),
        el("div", { class: "images small" }, ...s.map((x, k) => x.image ? el("figure", {}, el("img", { src: "/api/image?path=" + encodeURIComponent(x.image),
          alt: "" }), el("figcaption", {}, items[k].label)) : "")));
      if (!s.some((x) => x.state === "building")) {
        box.append(el("button", { type: "button", onclick: () => { ask(); } }, "Try again"));
        return;
      }
      await wait(2000);
    }
  })().catch((e) => { if (!closed) box.replaceChildren(el("p", { class: "error" }, String(e))); });

  function ask() {                 // the panel's spec stays the same, so it is not redrawn: start over here
    build();
    box.replaceChildren("Asking again…");
    setTimeout(() => { if (!closed) view3d(p, box, onClose, { el, build, say }); }, 800);
  }
}

async function draw(p, box, onClose, el, metas, say) {
  box.replaceChildren("Loading the plants…");
  const loader = new GLTFLoader();
  const items = entries(p);
  const loaded = await Promise.all(items.map((x) => loader.loadAsync("/api/mesh?" + x.q)));
  const scene = new THREE.Scene(), meshes = [];
  let x = 0, height = 0, depth = 0;
  loaded.forEach((g, k) => {
    const plant = g.scene, b = new THREE.Box3().setFromObject(plant), w = b.max.x - b.min.x;
    plant.position.x += x - b.min.x;                                // side by side, standing on the same ground
    x += w + 0.12 * Math.max(w, 0.1);
    height = Math.max(height, b.max.y);
    depth = Math.max(depth, b.max.z - b.min.z);
    plant.traverse((o) => {
      if (!o.isMesh) return;
      let n = o;
      while (n && !n.userData.organ) n = n.parent;
      meshes.push({ mesh: o, organ: n?.userData.organ ?? "other", label: items[k].label, source: o.material, natural: heliosMaterial(o.material),
        exact: heliosMaterial(o.material, { exact: true }) });
    });
    scene.add(plant);
  });
  const leafy = (o) => /leaf|blade|lamina/.test(o);               // leaves first: they get the green
  const organs = [...new Set(meshes.map((m) => m.organ))].sort((a, b) => leafy(b) - leafy(a) || a.localeCompare(b));
  const colour = Object.fromEntries(organs.map((o, i) => [o, COLOURS[i % COLOURS.length]]));
  meshes.forEach((m) => { m.byOrgan = organMaterial(colour[m.organ], m.source); m.mesh.material = m.byOrgan; });

  const all = new THREE.Box3().setFromObject(scene), centre = all.getCenter(new THREE.Vector3());
  const size = Math.max(all.max.x - all.min.x, height, depth);
  const step = GRIDS.find((g) => size / g <= 25) ?? 1, squares = Math.ceil((1.3 * Math.max(all.max.x - all.min.x, depth)) / step / 2) * 2;
  const grid = new THREE.GridHelper(squares * step, squares, "#888888", "#888888");
  grid.material.transparent = true;
  grid.material.opacity = 0.35;
  grid.position.set(centre.x, 0, centre.z);
  scene.add(grid, new THREE.HemisphereLight("#ffffff", "#d4d8cc", 2.4));
  const sun = new THREE.DirectionalLight("#ffffff", 1.6);
  sun.position.set(0.6, 1, 0.8);
  scene.add(sun);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const camera = new THREE.PerspectiveCamera(35, 1, size / 200, size * 50);
  const controls = new OrbitControls(camera, renderer.domElement);
  const stage = el("div", { class: "stage" }, renderer.domElement);
  let asked = false;
  const render = () => {           // drawn only when something changed
    if (asked) return;
    asked = true;
    requestAnimationFrame(() => { asked = false; renderer.render(scene, camera); });
  };
  const reset = () => {
    const half = Math.tan((camera.fov * Math.PI) / 360);
    const far = 1.15 * Math.max((all.max.y - all.min.y) / 2 / half, (all.max.x - all.min.x) / 2 / half / camera.aspect) + depth / 2;
    controls.target.copy(centre);
    camera.position.set(centre.x + 0.25 * far, centre.y + 0.15 * far, centre.z + far);
    controls.update();
    render();
  };
  controls.addEventListener("change", render);
  const dragMode = panning(THREE, controls, renderer.domElement, el, render);

  const picked = el("span", { role: "status" }, "Click a part to see what it is. Drag to turn, scroll to zoom; " +
    "move with Shift + drag, a right-drag, the arrow keys or “Drag: move”.");
  let down = null;
  renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const r = renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera);
    const hit = ray.intersectObjects(meshes.filter((m) => m.mesh.visible).map((m) => m.mesh), false)[0];
    const m = hit && meshes.find((q) => q.mesh === hit.object);
    picked.textContent = m ? `${m.label}: ${words(m.organ)}, ${(100 * hit.point.y).toFixed(0)} cm above the ground` : "Nothing there.";
  });

  const colours = el("select", { "aria-label": "Colours", onchange: (e) => {
    meshes.forEach((m) => { m.mesh.material = { organ: m.byOrgan, natural: m.natural, exact: m.exact }[e.target.value]; });
    render();
  } }, el("option", { value: "organ" }, "Colour by organ"), el("option", { value: "natural" }, "Helios colours"),
  el("option", { value: "exact" }, "Helios exact colours"));
  const legend = organs.map((o) => {
    const swatch = el("span", { class: "swatch" });
    swatch.style.background = colour[o];
    return el("label", {}, el("input", { type: "checkbox", checked: true, onchange: (e) => {
      meshes.filter((m) => m.organ === o).forEach((m) => { m.mesh.visible = e.target.checked; });
      render();
    } }), swatch, words(o));
  });
  const files = items.map((x, k) => el("a", { href: "/api/mesh?" + x.q, download: true, title: "Save the 3D file (GLB), e.g. for F3D" },
    `${x.label}${metas[k].edit ? ` of plant ${metas[k].plant}` : ""}` +
    (typeof metas[k].height === "number" ? ` (${metas[k].height.toFixed(2)} m)` : "")));
  const warnings = metas.flatMap((m) => [
    ...(m.matches_record ? [] : [`${m.edit ? "Edited plant" : "Plant"} ${m.plant} came out different from its ${m.edit ? "edited " : ""}record (${m.differences[0]})` +
      (m.inputs_changed.length ? `; changed since the library was grown: ${m.inputs_changed.join(", ")}` : "") + "."]),
    ...(m.skipped ? [`Plant ${m.plant}: ${m.skipped} parts could not be drawn.`] : []),
    ...(m.textures_not_found.length ? [`Plant ${m.plant}: leaf outlines missing (${m.textures_not_found.join(", ")}).`] : [])]);
  const adj = say && p.library && p.plants?.length ? adjustDrawer(p, el, say) : null;
  // A staged library: the same plants at another BBCH stage (this panel, without its edited copies).
  const stageBar = say && p.library && p.plants?.length && p.stages?.length ? el("div", { class: "bar3d" }, "Stage:",
    ...p.stages.map((b) => el("button", { type: "button", title: `These plants at BBCH ${b}`,
      disabled: b === (p.stage ?? p.stages[p.stages.length - 1]),
      onclick: () => say({ type: "show_plants", library: p.library, plants: p.plants, stage: b, replace: p.id }) }, `BBCH ${b}`))) : null;
  // Edited copies in this panel: saved into a custom library version (versions.py); the library itself never changes.
  const saveBar = say && p.library && p.edits?.length ? saveForm(p, el, say) : null;
  box.replaceChildren(el("div", { class: "bar3d" }, colours, dragMode, ...(adj ? [adj.button] : []), ...(say ? heliosButtons(el, say, p, camera, controls, () => colours.value === "exact") : []), el("button", { type: "button", onclick: reset }, "Reset view"),
    el("span", {}, `Grid squares: ${step * 100} cm`), el("span", {}, "Left to right:"), ...files),
  el("div", { class: "bar3d" }, ...legend), ...(stageBar ? [stageBar] : []), ...(saveBar ? [saveBar] : []),
  ...warnings.map((w) => el("p", { class: "note error" }, w)),
  adj ? el("div", { class: "row3d" }, stage, adj.drawer) : stage,
  el("div", { class: "bar3d source" }, picked));

  let first = true;
  const fit = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = stage;
    if (!w || !h) return;          // not on screen
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (first) { first = false; reset(); } else render();
  });
  fit.observe(stage);
  onClose(() => {
    fit.disconnect();
    controls.dispose();
    meshes.forEach((m) => { m.mesh.geometry.dispose(); m.source.map?.dispose(); m.source.dispose(); m.natural.dispose(); m.exact.dispose(); m.byOrgan.dispose(); });
    renderer.dispose();
    renderer.forceContextLoss();
  });
}
