// The Adjust drawer of a 3D plants panel: sliders for a library plant's card targets (over the card's range for
// them), its organ forms, and, under Advanced, Helios's own shoot settings (which bypass the card and the build
// file). Build sends only what changed; the server makes an edit (scratch, the library is only read), builds it with
// the library's own build file and shows it in this panel beside the original. Nothing reshapes while dragging: each
// Build is a Helios rebuild (tens of seconds).

const three = (x) => (Math.abs(x) >= 1000 || (x !== 0 && Math.abs(x) < 0.001) ? x.toExponential(2) : Number(x.toPrecision(3)).toString());
const words = (s) => s.replaceAll("_", " ");
const ANGLE = /pitch|yaw|roll$|angle|phyllotactic/;
const UNSIGNED = /length|radius|scale|ratio|max|min|probability|flexibility|aspect|time|nodes|count|fraction|taper|period|amplitude/;

// A Helios setting's slider range around its value: angles +-90 degrees, sizes from 0 to 3 times, others 3 times
// either way. The number box beside it takes any value.
export function heliosRange(path, v, int) {
  const name = path.split(".").pop();
  if (int) return [0, Math.max(10, 3 * v), 1];
  if (ANGLE.test(name)) return [v - 90, v + 90, 0.5];
  const span = Math.max(Math.abs(v), 0.01);
  const lo = UNSIGNED.test(name) && v >= 0 ? 0 : v - 2 * span, hi = v + 2 * span;
  return [lo, hi, (hi - lo) / 200];
}

// The card's range for a target, widened to take in the plant's own value.
export function targetRange(t) {
  const have = [t.min, t.max].every((x) => typeof x === "number");
  let lo = have ? t.min : t.value * 0.5, hi = have ? t.max : t.value * 1.5;
  lo = Math.min(lo, t.value);
  hi = Math.max(hi, t.value);
  if (hi === lo) hi = lo + Math.max(Math.abs(lo), 1);
  return [lo, hi, (hi - lo) / 200];
}

function slider(el, label, value, [lo, hi, step], hint, onChange) {
  const range = el("input", { type: "range", min: lo, max: hi, step, value, "aria-label": label });
  const box = el("input", { type: "number", step: "any", value: three(value), "aria-label": `${label}, value` });
  const row = el("div", { class: "adj-row" }, el("label", { title: hint }, label), range, box, el("span", { class: "hint" }, hint));
  const set = (v, from) => {
    if (!Number.isFinite(v)) return;
    if (from !== range) range.value = v;
    if (from !== box) box.value = three(v);
    row.classList.toggle("changed", Math.abs(v - value) > Math.abs(value) * 1e-6 + 1e-12);
    onChange(Math.abs(v - value) > Math.abs(value) * 1e-6 + 1e-12 ? v : undefined);
  };
  range.addEventListener("input", () => set(Number(range.value), range));
  box.addEventListener("change", () => set(Number(box.value), box));
  row.reset = () => set(value);
  return row;
}

export function adjustDrawer(p, el, say) {
  const drawer = el("div", { class: "adjust", hidden: true });
  const button = el("button", { type: "button", title: "Change this plant with sliders: its card targets, organ forms and (Advanced) Helios's own settings" }, "Adjust…");
  const plant = el("select", { "aria-label": "Plant to adjust" }, ...(p.plants ?? []).map((i) => el("option", { value: i }, `Plant ${i}`)));
  const body = el("div", {});
  let loaded = false;
  button.addEventListener("click", () => {
    drawer.hidden = !drawer.hidden;
    if (!drawer.hidden && !loaded) { loaded = true; load(); }
  });
  plant.addEventListener("change", load);
  const collapse = el("button", { type: "button", class: "collapse", title: "Hide the sliders (Adjust… opens them again)",
    onclick: () => { drawer.hidden = true; } }, "⟩");
  drawer.append(el("div", { class: "adj-head" }, el("strong", {}, "Adjust"), plant, collapse),
    el("p", { class: "hint" }, "Set the sliders, then Build: the library's build file rebuilds the plant (tens of seconds) and it appears beside the original. The library itself never changes."), body);

  async function load() {
    const i = Number(plant.value);
    body.replaceChildren("Reading the plant…");
    const r = await fetch("/api/adjust?" + new URLSearchParams({ library: p.library, plant: i })).then((x) => x.json())
      .catch((e) => ({ ok: false, error: String(e) }));
    if (!r.ok) return body.replaceChildren(el("p", { class: "error" }, r.error));
    const changed = { targets: {}, forms: {}, helios: {} };
    const rows = [];
    const keep = (kind, key) => (v) => { if (v === undefined) delete changed[kind][key]; else changed[kind][key] = v; };

    const targets = r.targets.map((t) => {
      const unit = t.unit && !["count", "ratio"].includes(t.unit) ? ` (${t.unit})` : "";
      const card = [t.min, t.max].every((x) => typeof x === "number") ? `card ${three(t.min)}–${three(t.max)}` : "no card range";
      const row = slider(el, words(t.trait) + unit, t.value, targetRange(t), card, keep("targets", t.trait));
      rows.push(row);
      return row;
    });
    const forms = r.forms.map((f) => {
      const sel = el("select", { "aria-label": words(f.slot) }, ...f.options.map((o) => el("option", { value: o, selected: o === f.current }, words(o))));
      const row = el("div", { class: "adj-row" }, el("label", {}, words(f.slot)), sel);
      sel.addEventListener("change", () => {
        keep("forms", f.slot)(sel.value === f.current ? undefined : sel.value);
        row.classList.toggle("changed", sel.value !== f.current);
      });
      row.reset = () => { sel.value = f.current; sel.dispatchEvent(new Event("change")); };
      rows.push(row);
      return row;
    });

    const advanced = el("details", { class: "advanced" }, el("summary", {}, "Advanced: Helios's own settings (bypass the card and the build file)"));
    if (!r.helios) {
      advanced.append(el("p", {}, "This plant's mesh was made before its Helios settings were recorded. ",
        el("button", { type: "button", onclick: (e) => {
          say({ type: "read_helios", library: p.library, plant: i });
          e.target.disabled = true;
          e.target.textContent = "Rebuilding the plant…";
          setTimeout(load, 45000);
        } }, "Read Helios settings"), " (rebuilds this plant once, about 30 s)"));
    } else {
      const shoots = Object.keys(r.helios);
      const which = el("select", { "aria-label": "Shoot type" }, el("option", { value: "" }, "every shoot type"),
        ...shoots.map((s) => el("option", { value: s }, s)));
      const list = el("div", {});
      const heliosRows = [];
      const drawHelios = () => {
        const shoot = which.value || shoots[0];
        const groups = {};
        for (const [path, s] of Object.entries(r.helios[shoot])) {
          const parts = path.split(".");
          const g = parts.length > 2 ? parts.slice(1, -1).join(".") : parts.length === 2 ? parts[0] : "shoot";
          (groups[g] ??= []).push([path, s]);
        }
        heliosRows.length = 0;
        list.replaceChildren(...Object.entries(groups).map(([g, items]) => el("details", {}, el("summary", {}, `${words(g)} (${items.length})`),
          ...items.map(([path, s]) => {
            const varies = !["constant", "number", "int"].includes(s.distribution)
              ? `${s.distribution} ${s.parameters.map(three).join("–")}; a change fixes it` : "";
            const row = slider(el, words(path.split(".").pop()), s.value, heliosRange(path, s.value, s.distribution === "int"),
              varies || "Helios", (v) => {
                for (const sh of which.value ? [which.value] : shoots.filter((x) => path in r.helios[x])) {
                  changed.helios[sh] ??= {};
                  if (v === undefined) delete changed.helios[sh][path]; else changed.helios[sh][path] = v;
                }
              });
            heliosRows.push(row);
            return row;
          }))));
      };
      which.addEventListener("change", () => { changed.helios = {}; drawHelios(); });
      drawHelios();
      rows.push({ reset: () => { changed.helios = {}; drawHelios(); } });
      advanced.append(el("p", { class: "hint" }, "As this plant's build file left them, per shoot type. A change here is built on top of the build file's own settings, after the plant's height is calibrated, and is not checked against the card."),
        el("div", { class: "adj-row" }, el("label", {}, "Change"), which), list);
    }

    const status = el("span", { class: "hint" });
    const build = el("button", { type: "button", onclick: () => {
      const helios = Object.fromEntries(Object.entries(changed.helios).filter(([, v]) => Object.keys(v).length));
      if (!Object.keys(changed.targets).length && !Object.keys(changed.forms).length && !Object.keys(helios).length) {
        status.textContent = "Nothing changed yet.";
        return;
      }
      say({ type: "adjust", panel: p.id, library: p.library, plant: i, targets: changed.targets, forms: changed.forms, helios,
        ...(p.stage != null ? { stage: p.stage, only_stage: onlyStage.checked } : {}) });
      status.textContent = "Building… it appears in this panel when ready.";
      build.disabled = true;
      setTimeout(() => { build.disabled = false; }, 4000);
    } }, "Build");
    const reset = el("button", { type: "button", onclick: () => rows.forEach((x) => x.reset()) }, "Reset sliders");
    // A staged library's plant shown at one stage: the change is for the whole plant (every stage) unless ticked.
    const onlyStage = el("input", { type: "checkbox" });
    const scope = p.stage != null ? [el("label", { class: "hint", title: "Unticked: the whole plant changes, so every stage is rebuilt from the change (the same plant growing). Ticked: only this stage changes; the others stay as they were." },
      onlyStage, ` Only at BBCH ${p.stage}`)] : [];
    body.replaceChildren(
      el("h4", {}, `Card targets (${targets.length})`), ...targets,
      ...(forms.length ? [el("h4", {}, `Organ forms (${forms.length})`), ...forms] : []),
      advanced, el("div", { class: "bar3d adj-foot" }, build, reset, ...scope, status));
  }
  return { button, drawer };
}
