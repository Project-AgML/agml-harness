import { parse } from "./md.js";

const $ = (id) => document.getElementById(id);

// DOM from plain values: strings become text nodes, never HTML.
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids);
  return e;
}
const link = (href, ...kids) => el("a", { href, target: "_blank", rel: "noopener noreferrer" }, ...kids);
const build = (n) => typeof n === "string" ? n
  : n.tag === "a" ? link(n.attrs.href, ...n.kids.map(build)) : el(n.tag, n.attrs, ...n.kids.map(build));
const markdown = (text) => parse(text).map(build);

let ws, busy = false, models = [], view = { panels: [], shown: [] };
const say = (msg) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg)); };

// ------------------------------------------------------------------------------------------------ chat
let live = null;                  // the block streamed text is being added to: {kind, raw, body}
const tools = new Map();          // tool call id -> its element

function addEvent(ev) {
  const log = $("log");
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  if (ev.kind === "text" || ev.kind === "think") {
    if (live?.kind !== ev.kind) {
      const body = el("div");
      log.append(ev.kind === "text" ? el("div", { class: "msg answer" }, body)
        : el("details", { class: "think" }, el("summary", {}, "Thinking"), body));
      live = { kind: ev.kind, raw: "", body };
    }
    live.raw += ev.text;
    live.body.replaceChildren(...markdown(live.raw));
  } else {
    live = null;
    if (ev.kind === "user") log.append(el("div", { class: "msg user" }, ev.text));
    else if (ev.kind === "tool") {
      const state = el("span", { class: "state" }, "running");
      const box = el("details", { class: "tool" }, el("summary", {}, el("code", {}, ev.name), " ", state),
        el("pre", {}, JSON.stringify(ev.args, null, 1)));
      tools.set(ev.id, { box, state });
      log.append(box);
    } else if (ev.kind === "tool_done") {
      const t = tools.get(ev.id);
      if (t) {
        t.state.textContent = `${ev.ok ? "done" : "failed"}, ${(ev.ms / 1000).toFixed(1)} s`;
        t.box.classList.toggle("failed", !ev.ok);
        t.box.append(el("pre", {}, ev.preview));
      }
    } else if (ev.kind === "done") {
      const n = (x) => x.toLocaleString("en-US");
      log.append(el("div", { class: "usage" }, `This chat so far: ${n(ev.usage.prompt)} tokens in ` +
        `(${n(ev.usage.cached)} cached), ${n(ev.usage.output)} out` + (ev.cost ? `, about $${ev.cost.toFixed(4)}` : "")));
    } else log.append(el("div", { class: ev.kind }, ev.text));          // note, error
  }
  if (atEnd) log.scrollTop = log.scrollHeight;
}

function setBusy(b) {
  busy = b;
  $("send").hidden = b;
  $("stop").hidden = !b;
}

// ---------------------------------------------------------------------------------------------- panels
const built = new Map();          // panel id -> {key, box, draw}: a panel is rebuilt only when its spec changes

const imageUrl = (src) => src.includes("://") ? src : "/api/image?path=" + encodeURIComponent(src);

async function kbPage(p, box) {
  box.replaceChildren("Loading the page…");
  let page;
  try {
    const r = await fetch("/api/kb/page?" + new URLSearchParams([["url", p.url], ...(p.quotes ?? []).map((q) => ["quote", q])]));
    page = await r.json();
  } catch (e) { page = { ok: false, error: String(e) }; }
  if (!page.ok) return box.replaceChildren(el("p", { class: "error" }, page.error));
  const marks = [];               // highlight number -> its elements (several when it runs over sections)
  let current = 0;
  const sections = page.sections.map((s, i) => {
    const text = el("div", { class: s.text.split("|").length > 8 ? "text table" : "text" });
    let at = 0;
    for (const [a, b, n] of s.marks) {
      const mark = el("mark", { onclick: () => go(n) }, s.text.slice(a, b));
      (marks[n] ??= []).push(mark);
      text.append(s.text.slice(at, a), mark);
      at = b;
    }
    text.append(s.text.slice(at));
    return el("section", { "data-n": i }, s.heading ? el("h3", {}, s.heading) : "", text);
  });
  const count = el("span", { role: "status" });
  const go = (n) => {
    marks[current].forEach((m) => m.classList.remove("current"));
    current = (n + marks.length) % marks.length;                         // past the last comes the first
    marks[current].forEach((m) => m.classList.add("current"));
    count.textContent = `Highlight ${current + 1} of ${marks.length}`;
    marks[current][0].scrollIntoView({ block: "center", inline: "nearest" });
  };
  const step = (name, sign, by) => el("button", { type: "button", "aria-label": name, title: name,
    onclick: () => go(current + by) }, sign);
  const bar = marks.length ? [el("div", { class: "hits", onkeydown: (e) => {
    const by = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 }[e.key];
    if (by) { e.preventDefault(); go(current + by); }
  } }, count, step("Previous highlight", "↑", -1), step("Next highlight", "↓", 1))] : [];
  box.replaceChildren(...bar, el("p", { class: "source" }, page.site, " · ", link(page.url, page.url)),
    ...page.quotes_not_found.map((q) => el("p", { class: "note" }, `Not found on this page: “${q}”`)), ...sections);
  if (marks.length) go(0);
  else sections[p.section]?.scrollIntoView({ block: "start" });
}

const sig = (x) => typeof x === "number" ? Number(x.toPrecision(3)).toString() : "";
const words = (s) => String(s ?? "").replaceAll("_", " ");
const table = (heads, rows) => el("table", {}, el("thead", {}, el("tr", {}, ...heads.map((h) => el("th", {}, h)))),
  el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, ...[c ?? ""].flat()))))));

async function card(p, box) {
  box.replaceChildren("Loading the card…");
  const c = await fetch("/api/card?" + new URLSearchParams({ library: p.library })).then((x) => x.json())
    .catch((e) => ({ ok: false, error: String(e) }));
  if (!c.ok) return box.replaceChildren(el("p", { class: "error" }, c.error));
  const sources = (list) => list.map((s, i) => el("button", { type: "button", class: "cite", title: `${s.ref}\n“${s.quote ?? ""}”`,
    onclick: () => say({ type: "show_source", ref: s.ref, quote: s.quote ?? "", panel: p.id }) }, `Source ${i + 1}`));
  const unit = (t) => ["count", "ratio"].includes(t.unit) ? "" : ` ${t.unit ?? ""}`;
  const range = (t) => [el("span", {}, t.min === t.max ? `${sig(t.min)}${unit(t)}` : `${sig(t.min)} to ${sig(t.max)}${unit(t)}`),
    ...(t.typical == null ? [] : [el("small", {}, `typical ${sig(t.typical)}`)])];
  const name = (t) => [el("strong", { title: t.context ?? "" }, words(t.trait)), ...(t.plant_type ? [el("small", {}, words(t.plant_type))] : []),
    ...(t.organ_form ? [el("small", {}, words(t.organ_form))] : []),
    ...(t.by_hand ? [el("small", { class: "by-hand", title: t.by_hand }, "edited by hand")] : [])];
  const reached = (t) => t.reached ? `${sig(t.reached[0])} to ${sig(t.reached[1])}` : "not measured";
  const group = (use, title, note) => {
    const rows = c.traits.filter((t) => t.use === use);
    if (!rows.length) return [];
    const used = use !== "not used";
    return [el("h3", {}, `${title} (${rows.length})`), el("p", { class: "note" }, note), table(
      ["Trait", "Real range on the card", ...(used ? ["Plants reach"] : []), used ? "How it is built" : "Why not", "Where from"],
      rows.map((t) => [name(t), range(t), ...(used ? [reached(t)] : []), t.how ?? "", sources(t.sources)]))];
  };
  const pair = (r) => r.kind === "ratio" ? `${words(r.trait)} = ${words(r.of[0])} ÷ ${words(r.of[1])}` : `${words(r.traits[0])} and ${words(r.traits[1])}, r = ${r.r}`;
  const types = Object.entries(c.plant_types), gaps = Object.entries(c.gaps);
  const hand = c.hand_edits ?? [];
  const forms = (c.organ_forms ?? []).flatMap((a) => [el("h4", {}, `${words(a.organ)}: ${words(a.aspect || "forms")}`),
    table(["Form", "Description", "Plant types", "Size", "Where from"], a.forms.map((f) => [el("strong", {}, words(f.id)),
      f.description, f.types ? f.types.map(words).join(", ") : "all",
      c.traits.filter((t) => t.organ_form === f.id).map((t) => `${words(t.trait)} ${range(t)[0].textContent}`).join("; ")
        || (c.form_sizes?.[f.id] ? el("small", { title: c.form_sizes[f.id] }, "none: " + c.form_sizes[f.id].slice(0, 90) + (c.form_sizes[f.id].length > 90 ? "…" : "")) : ""),
      sources(f.sources)]))]);
  const chars = Object.entries(c.characteristics ?? {});
  const own = (k) => c.traits.filter((t) => t.plant_type === k).length;
  box.replaceChildren(el("p", { class: "source" }, `${c.name}${c.common_names.length ? ` (${c.common_names.join(", ")})` : ""} · ${c.card}`),
    ...(c.changed ? [el("p", { class: "error" }, "This card was changed after the library was grown, so it may not match the plants.")] : []),
    ...(c.link ? [] : [el("p", { class: "note" }, "The build file was changed after the library was grown, so how each trait is built can't be shown.")]),
    ...(hand.length ? [el("p", { class: "by-hand" }, `Edited by hand after the reader wrote it (${hand.length}): `
      + hand.map((h) => `${words(h.trait)}${h.organ_form ? ` (${words(h.organ_form)})` : ""}${h.date ? `, ${h.date}` : ""}${h.why ? `: ${h.why}` : ""}`).join("; ")
      + ". This card is not the reader's alone.")] : []),
    ...(types.length ? [el("h3", {}, "Plant types"), table(["Type", "Description", "Own trait ranges"],
      types.map(([k, v]) => [el("strong", {}, words(k)), v, own(k) ? String(own(k)) : "none: same ranges for all types"]))] : []),
    ...(forms.length ? [el("h3", {}, "Organ forms"), el("p", { class: "note" }, "Forms of one organ, the rest of the plant the same: the library grows each within every plant type. ",
      el("button", { type: "button", onclick: () => say({ type: "show_forms", library: p.library }) }, "Show the plants by type and form")), ...forms] : []),
    ...(chars.length ? [el("h3", {}, "Everything the cited sources grade"), el("p", { class: "note" }, "For each source an organ form cites, every characteristic it grades and where the reader put it."),
      ...chars.map(([ref, list]) => el("details", {}, el("summary", {}, `${ref} (${list.length})`),
        table(["Characteristic", "Put under"], list.map((x) => [x.name, words(x.to)]))))] : []),
    ...group("varied", "Varied from plant to plant", "Each plant gets its own value, drawn from this range or just outside it."),
    ...group("built", "Built, but not varied on purpose", "The build code makes these from one value or from other traits."),
    ...group("not used", "On the card, but not used for the plants", "The build code leaves these out, or keeps them for fields."),
    ...group("unknown", "Use not known", "The build file was changed after the library was grown."),
    ...(c.relations.length ? [el("h3", {}, "How traits go together"), table(["Relation", "Used in the library", "Where from"],
      c.relations.map((r) => [el("span", { title: r.context ?? "" }, pair(r)), r.used ? "yes" : `no: ${r.why_not}`, sources(r.sources)]))] : []),
    ...(c.architecture.length ? [el("h3", {}, "How the plant is put together"), table(["Organ", "What the card says", "Where from"],
      c.architecture.map((a) => [el("strong", {}, words(a.organ)), a.absent ? "absent in this crop"
        : [a.attached_to && `on the ${words(a.attached_to)}${a.position ? ` (${words(a.position)})` : ""}`, a.direction && `points ${words(a.direction)}`,
          a.posture && words(a.posture), a.ends_in && `ends in ${words(a.ends_in)}`, a.shape].filter(Boolean).join("; "), sources(a.sources ?? [])]))] : []),
    ...(gaps.length ? [el("h3", {}, "No value found"), table(["Trait", "Why"], gaps.map(([k, v]) => [words(k), String(v)]))] : []));
}

// What each plant was asked to be and what it became, against the range on the card it was drawn from.
async function plantNumbers(p) {
  const all = await Promise.all(p.plants.map((i) => fetch("/api/plant?" + new URLSearchParams({ library: p.library, plant: i })).then((r) => r.json())));
  return el("details", { class: "numbers" }, el("summary", {}, "Values from the crop card"),
    ...all.filter((x) => x.ok).flatMap((x) => [el("h3", {}, `Plant ${x.plant}${x.plant_type ? ` (${words(x.plant_type)})` : ""}`),
      table(["Trait", "Card range", "Asked for", "Built"], x.traits.map((t) => [words(t.trait) + (t.unit && !["count", "ratio"].includes(t.unit) ? ` (${t.unit})` : ""),
        t.min == null ? "" : `${sig(t.min)} to ${sig(t.max)}`, t.target == null ? "not set" : sig(t.target), sig(t.measured)]))]),
    el("button", { type: "button", onclick: () => say({ type: "show_card", library: p.library }) }, "Open the crop card"));
}

// A run_python result: what the code printed, tables, charts and figures in the order it made them, and the code.
async function python(p, box, onClose) {
  box.replaceChildren("Loading…");
  const r = await fetch("/api/python?" + new URLSearchParams({ run: p.run })).then((x) => x.json()).catch((e) => ({ error: String(e) }));
  if (!r.outputs) return box.replaceChildren(el("p", { class: "error" }, r.error));
  const { chart } = await import("./chart.js");
  const onPlant = (library, plants) => say({ type: "show_plant_pictures", library, plants, panel: p.id });
  const printed = r.outputs.filter((o) => o.type === "text").map((o) => o.text).join("");
  const out = r.outputs.filter((o) => o.type !== "text").map((o) => {
    if (o.type === "markdown") return el("div", { class: "result-md" }, o.title ? el("h3", {}, o.title) : "", ...markdown(o.text));
    if (o.type === "figure") return el("figure", {}, el("img", { src: imageUrl(o.src), alt: o.title }), o.title ? el("figcaption", {}, o.title) : "");
    if (o.type === "table") return el("div", { class: "result-table" }, o.title ? el("h3", {}, o.title) : "",
      table(o.columns.map(words), o.rows.map((row) => o.columns.map((c) => typeof row[c] === "number" ? sig(row[c]) : String(row[c] ?? "")))),
      o.total > o.rows.length ? el("p", { class: "note" }, `First ${o.rows.length} of ${o.total} rows.`) : "");
    const c = chart(o, { el, onPlant });
    onClose(c.close);
    return c.node;
  });
  const used = Object.entries(r.inputs ?? {}).map(([name]) => name);
  box.replaceChildren(...out, ...(r.notes ?? []).map((n) => el("p", { class: "note" }, n)),
    ...(r.error ? [el("pre", { class: "out error" }, r.error)] : []),
    printed.trim() ? el("details", { class: "code" }, el("summary", {}, "What the code printed (for the model)"), el("pre", {}, printed)) : "",
    el("details", { class: "code" }, el("summary", {}, `The code (ran in ${r.seconds ?? "?"} s${used.length ? `, reading ${used.length} librar${used.length > 1 ? "ies" : "y"}` : ""})`),
      el("pre", {}, r.code), ...used.map((u) => el("p", { class: "note" }, u))));
}

// A view the model designed: its page in a locked frame (sandbox: scripts only, no origin; views.py sets the rest).
// The frame may send two things: its size and errors (passed on for the model), and plants to show pictures of.
function viewFrame(p, box, onClose) {
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const frame = el("iframe", { class: "view-frame", sandbox: "allow-scripts", referrerpolicy: "no-referrer", title: p.title,
    src: `/view/${encodeURIComponent(p.view)}?theme=${dark ? "dark" : "light"}` });
  let heard = 0, said = "";
  const report = (errors) => {
    const key = JSON.stringify(errors);
    if (key !== said) { said = key; say({ type: "view_status", panel: p.id, view: p.view, errors }); }
  };
  // Every load must report from the viewer's own wrapper (views.PRELUDE) within 2 s. A frame reloads when its panel
  // moves, which is fine; a page that does not report is not the view's own: it navigated itself, so it goes.
  frame.addEventListener("load", () => {
    const loaded = Date.now();
    setTimeout(() => {
      if (heard >= loaded || !frame.isConnected) return;
      frame.remove();
      box.prepend(el("p", { class: "error" }, "This view tried to load another page, so it was closed."));
      report(["the view loaded another page and was closed"]);
    }, 2000);
  });
  const onMessage = (e) => {
    const m = e.data;
    if (e.source !== frame.contentWindow || !m || m.view !== p.view) return;
    if (m.type === "view_status") {
      heard = Date.now();
      frame.style.height = `${Math.min(Math.max(Number(m.height) || 0, 160), 6000)}px`;
      report((Array.isArray(m.errors) ? m.errors : []).slice(0, 5).map((x) => String(x).slice(0, 300)));
    } else if (m.type === "show_plant_pictures") {
      const plants = (Array.isArray(m.plants) ? m.plants : []).filter(Number.isInteger).slice(0, 12);
      if (plants.length) say({ type: "show_plant_pictures", library: String(m.library), plants, panel: p.id });
    }
  };
  addEventListener("message", onMessage);
  onClose(() => removeEventListener("message", onMessage));
  box.replaceChildren(frame, el("p", { class: "note" }, "Designed by the model; it runs locked, with no network and only the data it was given."));
}

async function library(p, box) {
  box.replaceChildren("Loading the library…");
  const r = await fetch("/api/library?" + new URLSearchParams({ library: p.library })).then((x) => x.json())
    .catch((e) => ({ ok: false, error: String(e) }));
  if (!r.ok) return box.replaceChildren(el("p", { class: "error" }, r.error));
  const traits = Object.keys(r.units), three = (x) => Number(x.toPrecision(3)).toString();
  const name = (t) => t.replaceAll("_", " ") + (r.units[t] && !["count", "ratio"].includes(r.units[t]) ? ` (${r.units[t]})` : "");
  const open = (i) => say({ type: "show_plants", library: r.library, plants: [i] });
  const row = (x) => el("tr", {}, el("th", { scope: "row" }, el("button", { type: "button", title: "Show in 3D",
    onclick: () => open(x.i) }, `Plant ${x.i}`)), el("td", {}, x.group ?? ""),
  ...traits.map((t) => el("td", {}, x.measured[t] === undefined ? "" : three(x.measured[t]))));
  const body = el("tbody", {}, ...r.rows.map(row));
  let sorted = null, up = true;
  const sort = (t) => {
    up = sorted === t ? !up : true;
    sorted = t;
    const v = (x) => x.measured[t] ?? Infinity;
    body.replaceChildren(...[...r.rows].sort((a, b) => (up ? 1 : -1) * (v(a) - v(b))).map(row));
  };
  const cover = Object.entries(r.coverage ?? {}).flatMap(([type, c]) => [
    el("h3", {}, `Real range covered, ${type.replaceAll("_", " ")} (${c.kept} plants)`),
    el("table", {}, el("thead", {}, el("tr", {}, ...["Trait", "Real range", "Plants reach", "Covered"].map((h) => el("th", {}, h)))),
      el("tbody", {}, ...Object.entries(c.traits ?? {}).map(([t, x]) => el("tr", {}, el("td", {}, t.replaceAll("_", " ")),
        el("td", {}, `${three(x.range[0])} to ${three(x.range[1])} ${x.unit ?? ""}`),
        el("td", {}, x.kept_min == null ? "none" : `${three(x.kept_min)} to ${three(x.kept_max)}`),
        el("td", {}, `${Math.round(100 * (x.spanned ?? 0))}%`)))))]);
  const pictures = r.rows.filter((x) => x.image);
  box.replaceChildren(el("p", { class: `role role-${r.role ?? "original"}` }, r.role_label ?? "Original source"),
    el("p", { class: "source" }, `${r.plants} plants · ${r.made_by} · ${r.library}`),
    el("p", { class: "note" }, "Click a plant to see it in 3D. ", el("button", { type: "button",
      onclick: () => say({ type: "show_card", library: r.library }) }, "Open the crop card"), " ",
      el("button", { type: "button", onclick: () => say({ type: "show_forms", library: r.library }) }, "Plants by type and form")),
    el("div", { class: "thumbs" }, ...pictures.map((x) => el("button", { type: "button", title: `Show plant ${x.i} in 3D`,
      onclick: () => open(x.i) }, el("img", { src: imageUrl(x.image), alt: "", loading: "lazy" }), `Plant ${x.i}`))),
    ...(r.changes?.length ? [el("h3", {}, `Changes (custom library, ${r.changes.length} version${r.changes.length > 1 ? "s" : ""})`),
      el("ol", {}, ...r.changes.map((c) => el("li", {}, `v${c.version} (${c.mode === "replace" ? "replaced" : "new"}, ${String(c.saved ?? "").slice(0, 16)}, ${c.by ?? ""}): ${c.asked ?? ""}. From ${c.from}. `,
        ...(c.plants ?? []).map((x) => el("div", { class: "hint" }, `Plant ${x.plant}${x.stages === "all" ? "" : ` (BBCH ${[].concat(x.stages).join(", ")} only)`}: `
          + [...Object.entries(x.changes?.targets ?? {}).map(([t, v]) => `${t.replaceAll("_", " ")} ${three(v[0])} → ${three(v[1])}`),
             ...Object.entries(x.changes?.forms ?? {}).map(([f, v]) => `${f} ${v[0]} → ${v[1]}`),
             ...Object.entries(x.changes?.helios ?? {}).flatMap(([sh, st]) => Object.entries(st).map(([k, v]) => `Helios ${sh} ${k} ${three(v[0])} → ${three(v[1])}`))].join("; ")
          + (x.notes?.length ? ` (outside the card: ${x.notes.join("; ")})` : ""))))))] : []),
    ...cover, el("h3", {}, "Measured traits"),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Plant"), el("th", {}, "Group"),
      ...traits.map((t) => el("th", {}, el("button", { type: "button", title: "Sort", onclick: () => sort(t) }, name(t)))))), body));
}

// The plants by plant type (rows) and organ form (columns), one grid per aspect; an empty cell is a form the library lacks.
async function forms(p, box) {
  box.replaceChildren("Loading the plants…");
  const q = { library: p.library, view: p.view ?? "close-up", ...(p.stage != null ? { stage: p.stage } : {}) };
  const r = await fetch("/api/forms?" + new URLSearchParams(q)).then((x) => x.json())
    .catch((e) => ({ ok: false, error: String(e) }));
  if (!r.ok) return box.replaceChildren(el("p", { class: "error" }, r.error));
  if (!r.aspects.length) return box.replaceChildren(el("p", { class: "note" }, "The card of this library has no organ forms."));
  const pick = (ids) => say({ type: "show_plant_pictures", library: r.library, plants: ids.slice(0, 12), panel: p.id });
  const cell = (c) => !c.plants.length ? el("td", { class: "empty" }, "no plant")
    : el("td", {}, el("button", { type: "button", title: `Plants ${c.plants.join(", ")}: show their pictures`, onclick: () => pick(c.plants) },
      ...(c.image ? [el("img", { src: imageUrl(c.image), alt: "", loading: "lazy" })] : []), `${c.plants.length} plant${c.plants.length > 1 ? "s" : ""}`));
  const missing = r.aspects.reduce((n, a) => n + a.missing.length, 0);
  box.replaceChildren(el("p", { class: "source" }, `${r.plants} plants · ${r.types.length} plant types · ${r.aspects.length} aspects · ${r.library}`),
    ...(r.changed ? [el("p", { class: "error" }, "The card was changed after the library was grown, so the forms may not match the plants.")] : []),
    el("p", { class: "note" }, missing ? `${missing} empty cell${missing > 1 ? "s" : ""}: forms some plant type has no plant of. ` : "Every plant type has a plant of every form. ",
      "Pictures: ", ...["close-up", "side", "top"].map((v) => el("button", { type: "button", disabled: v === r.view,
        onclick: () => say({ type: "show_forms", library: r.library, view: v, stage: r.stage, replace: p.id }) }, v)),
      ...(r.stages?.length ? [" · Stage: ", ...r.stages.map((b) => el("button", { type: "button",
        disabled: b === (r.stage ?? r.stages[r.stages.length - 1]), title: `The pictures at BBCH ${b}`,
        onclick: () => say({ type: "show_forms", library: r.library, view: r.view, stage: b, replace: p.id }) }, `BBCH ${b}`))] : []),
      " · ", el("button", { type: "button", onclick: () => say({ type: "show_card", library: r.library }) }, "Open the crop card")),
    ...r.aspects.flatMap((a) => [el("h3", {}, `${words(a.organ)}: ${words(a.aspect || "forms")}`),
      el("table", { class: "forms" }, el("thead", {}, el("tr", {}, el("th", {}, "Plant type"),
        ...a.forms.map((f) => el("th", { title: f.description }, words(f.id))))),
        el("tbody", {}, ...r.types.map((t) => el("tr", {}, el("th", { scope: "row" }, words(t)), ...a.forms.map((f) => cell(a.cells[t][f.id])))))),
      ...(Object.keys(a.other).length ? [el("p", { class: "error" }, "Plants with a form not on the card: "
        + Object.entries(a.other).map(([f, ids]) => `${words(f)} (${ids.length})`).join(", "))] : [])]));
}

async function plants3d(p, box, onClose) {
  const { view3d } = await import("./plant3d.js");       // three.js is loaded with the first 3D panel
  const view = el("div", { class: "view3d" });
  box.replaceChildren(view);
  if (p.library) plantNumbers(p).then((n) => box.append(n)).catch(() => {});
  view3d(p, view, onClose, { el, say, build: () => {
    say({ type: "show_plants", library: p.library, plants: p.plants, replace: p.id });
    if (p.edits?.length) say({ type: "build_edits", edits: p.edits });
  } });
}

async function field3d(p, box, onClose) {
  const { viewField } = await import("./field3d.js");
  const view = el("div", { class: "view3d" });
  box.replaceChildren(view);
  viewField(p, view, onClose, { el, say });
}

// Every crop library on this computer, grouped by crop; a row opens that library's panel.
async function libraries(p, box) {
  box.replaceChildren("Looking for libraries…");
  const r = await fetch("/api/libraries").then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
  if (!r.ok) return box.replaceChildren(el("p", { class: "error" }, r.error));
  if (!r.libraries.length) return box.replaceChildren(el("p", {}, "No crop libraries on this computer yet."));
  const filter = el("input", { type: "search", placeholder: "Filter (crop, run…)", "aria-label": "Filter libraries" });
  const list = el("div", { class: "libraries" });
  const species = (l) => l.crop.split(" ").slice(0, 2).join(" ");     // subspecies and named variants under their species
  const crops = [...new Set(r.libraries.map(species))].sort();
  const draw = () => {
    const q = filter.value.trim().toLowerCase();
    list.replaceChildren(...crops.flatMap((crop) => {
      const rows = r.libraries.filter((l) => species(l) === crop && (!q || `${l.crop} ${l.made_by} ${l.library}`.toLowerCase().includes(q)))
        .sort((a, b) => String(b.made).localeCompare(String(a.made)));
      if (!rows.length) return [];
      return [el("section", {}, el("h3", {}, `${crop} (${rows.length})`),
        el("table", {}, el("thead", {}, el("tr", {}, ...["Source", "Made by", "Plants", "Made", "Stages", ""].map((h) => el("th", {}, h)))),
          el("tbody", {}, ...rows.map((l) => el("tr", {},
            el("td", { title: l.role_label ?? "" }, el("span", { class: `role role-${l.role ?? "original"}` },
              { original: "Original", version: `Version v${(l.library.match(/\/v(\d+)$/) ?? [])[1] ?? "?"}`, copy: "Temporary copy" }[l.role ?? "original"])),
            el("td", { title: l.library }, l.made_by + (l.crop !== crop ? ` (${l.crop})` : "")),
            el("td", {}, l.plants ? String(l.plants) : "0 (growing, or empty)"), el("td", {}, String(l.made ?? "")),
            el("td", {}, l.stages ? (Array.isArray(l.stages) ? `BBCH ${l.stages.join(", ")}` : "yes") : "last stage only"),
            el("td", {}, l.plants ? el("button", { type: "button", onclick: () => say({ type: "show_library", library: l.library }) }, "Open") : ""))))))];
    }));
  };
  filter.addEventListener("input", draw);
  draw();
  box.replaceChildren(el("p", { class: "hint" }, `${r.libraries.length} libraries of ${crops.length} crop${crops.length > 1 ? "s" : ""}. A new crop shows here once a run grows its library.`), filter, list);
}

// A Helios picture of a 3D panel, shown in that panel's view shape: the picture is drawn wider than the view, with
// the same vertical view, so the middle part in the canvas's shape is what the canvas shows (it follows the canvas
// as panels open, close or are resized).
function matchView(img, panelId, onClose) {
  img.classList.add("matched");
  let seen = null;
  const fit = () => {
    const c = built.get(panelId)?.box.querySelector(".stage canvas");
    if (c && c !== seen) { seen = c; ro.disconnect(); ro.observe(c); }
    if (c && c.clientWidth && c.clientHeight) img.style.aspectRatio = `${c.clientWidth} / ${c.clientHeight}`;
  };
  const ro = new ResizeObserver(fit);
  const t = setInterval(fit, 1000);         // the 3D panel may be rebuilt (a new canvas) or open later
  fit();
  onClose(() => { ro.disconnect(); clearInterval(t); });
}

const RENDER = {
  libraries,
  markdown: (p, box) => box.append(...markdown(p.text)),
  images: (p, box, onClose) => box.append(el("div", { class: p.small || p.images.some((im) => im.match) ? (p.small ? "images small" : "images one") : "images" },
    ...p.images.map((im) => {
      const img = el("img", { src: imageUrl(im.src), alt: im.caption, loading: "lazy" });
      if (im.match) matchView(img, im.match, onClose);
      return el("figure", {}, link(imageUrl(im.src), img), el("figcaption", {}, im.caption));
    }))),
  kb_page: kbPage,
  library,
  card,
  forms,
  python,
  view: viewFrame,
  plants3d,
  field3d,
};

function panelBox(p) {
  const key = JSON.stringify(p);
  const old = built.get(p.id);
  if (old?.key === key) return old.box;
  const body = el("div", { class: `body ${p.type}` });
  old?.close.forEach((f) => f());
  const close = [];               // what to free when the panel goes (a 3D panel's graphics memory)
  const box = el("article", { class: "panel", "aria-label": p.title }, el("h2", {}, p.title), body);
  built.set(p.id, { key, box, close, draw: () => (RENDER[p.type] ?? (() => body.append(`Unknown panel type ${p.type}`)))(p, body, (f) => close.push(f)) });
  return box;
}

function setView(v) {
  view = v;
  const ids = new Set(v.panels.map((p) => p.id));
  for (const id of built.keys()) if (!ids.has(id)) { built.get(id).close.forEach((f) => f()); built.delete(id); }
  layout();
  tabs();
}

function tabs() {
  const focused = document.activeElement?.dataset.key;        // the tabs are rebuilt: keep the keyboard's place
  $("tabs").replaceChildren(...view.panels.map((p) => {
    const on = view.shown.includes(p.id), only = on && view.shown.length === 1;
    return el("span", { class: on ? "tab on" : "tab" },
      el("input", { type: "checkbox", checked: on, disabled: only, "data-key": `c${p.id}`,
        "aria-label": `Show ${p.title} side by side`, title: "Show side by side",
        onchange: () => say({ type: "arrange",
          panels: on ? view.shown.filter((id) => id !== p.id) : [...view.shown, p.id] }) }),
      el("button", { type: "button", "data-key": `t${p.id}`, title: `Show only: ${p.title}`,
        onclick: () => say({ type: "arrange", panels: [p.id] }) }, p.title),
      el("button", { type: "button", class: "close", "aria-label": `Close ${p.title}`,
        onclick: () => say({ type: "close_panel", panel: p.id }) }, "×"));
  }));
  if (focused) $("tabs").querySelector(`[data-key="${focused}"]`)?.focus();
  $("all").hidden = view.shown.length === view.panels.length;
}

// The shown panels in rows: up to three side by side, more in a near-square grid, fewer columns when space is short.
const share = new Map();          // panel id or "row N" -> its share of the space (1: equal)
const MIN = { x: 200, y: 140 };   // the smallest a pane can be dragged to, in pixels
let arranged = [];                // what is laid out now, to leave it alone when nothing changed

function layout() {
  const host = $("panels");
  const boxes = view.shown.map((id) => panelBox(view.panels.find((p) => p.id === id)));
  const n = boxes.length, fit = Math.max(1, Math.floor(host.clientWidth / 300));
  const cols = Math.min(n <= 3 ? n : Math.ceil(Math.sqrt(n)), fit);
  const now = [cols, ...boxes];
  if (n && now.length === arranged.length && now.every((x, i) => x === arranged[i])) return;
  arranged = now;
  [...built.values()].filter((b) => b.box.isConnected).forEach((b) => { b.top = b.box.scrollTop; });
  const rows = [];
  for (let i = 0; i < n; i += cols) {
    const row = el("div", { class: "row" });
    view.shown.slice(i, i + cols).forEach((id, j) => {
      const box = boxes[i + j];
      if (j) row.append(divider("x", row.lastElementChild, box, view.shown[i + j - 1], id));
      size(box, id);
      row.append(box);
    });
    const name = `row ${rows.length}`;
    size(row, name);
    rows.push({ row, name });
  }
  host.replaceChildren(...rows.flatMap(({ row, name }, i) =>
    i ? [divider("y", rows[i - 1].row, row, rows[i - 1].name, name), row] : [row]));
  if (!n) host.append(el("p", { class: "empty" }, "Nothing open yet. Ask for a dataset, a paper or a fact sheet."));
  for (const id of view.shown) {
    const b = built.get(id);
    if (b.top) b.box.scrollTop = b.top;                        // moving a panel resets its scroll position
    if (b.draw) { const draw = b.draw; b.draw = null; draw(); }  // drawn when first on screen, so it can scroll to a quote
  }
}
// times 1000: shares adding up to less than 1 would leave part of the space empty
const size = (box, key) => { box.style.flexGrow = 1000 * (share.get(key) ?? 1); };
new ResizeObserver(layout).observe($("panels"));

// A bar between two things that is dragged, or moved with the arrow keys; double-click resets it.
function drags(bar, axis, start, move, reset) {
  let from = null;
  bar.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    bar.focus();
    bar.setPointerCapture(e.pointerId);
    from = { at: e[axis], was: start() };
  });
  bar.addEventListener("pointermove", (e) => {
    if (bar.hasPointerCapture(e.pointerId)) move(from.was, e[axis] - from.at);
  });
  bar.addEventListener("dblclick", reset);
  bar.addEventListener("keydown", (e) => {
    const by = (axis === "x" ? { ArrowLeft: -24, ArrowRight: 24 } : { ArrowUp: -24, ArrowDown: 24 })[e.key];
    if (by) { e.preventDefault(); move(start(), by); }
  });
  return bar;
}

function divider(axis, a, b, keyA, keyB) {
  const length = (box) => box.getBoundingClientRect()[axis === "x" ? "width" : "height"];
  const set = (sa, sb) => { share.set(keyA, sa); share.set(keyB, sb); size(a, keyA); size(b, keyB); };
  return drags(el("div", { class: `divider ${axis}`, role: "separator", tabindex: 0, "aria-label": "Resize panes",
    "aria-orientation": axis === "x" ? "vertical" : "horizontal", title: "Drag to resize, double-click to reset" }), axis,
  () => ({ a: length(a), both: length(a) + length(b), shares: (share.get(keyA) ?? 1) + (share.get(keyB) ?? 1) }),
  (was, by) => {
    const min = Math.min(MIN[axis], was.both / 2);
    const part = Math.max(min, Math.min(was.a + by, was.both - min)) / was.both;
    set(was.shares * part, was.shares * (1 - part));
  },
  () => { const half = ((share.get(keyA) ?? 1) + (share.get(keyB) ?? 1)) / 2; set(half, half); });
}

// ------------------------------------------------------------------------------- chat | viewer divider
function chatWidth(px) {          // null: the default width
  if (px === null) {
    document.body.style.removeProperty("--chat");
    localStorage.removeItem("chatWidth");
  } else {
    const w = Math.round(Math.max(280, Math.min(px, innerWidth - 328)));       // the same limits as style.css
    document.body.style.setProperty("--chat", `${w}px`);
    localStorage.setItem("chatWidth", w);
  }
}
// Hide the chat (the viewer takes the whole window) and bring it back; remembered on this computer.
function chatHidden(hidden) {
  document.body.classList.toggle("chat-hidden", hidden);
  $("show-chat").hidden = !hidden;
  localStorage.setItem("chatHidden", hidden ? "1" : "");
  if (!hidden) $("input").focus();
}
$("hide-chat").addEventListener("click", () => chatHidden(true));
$("show-chat").addEventListener("click", () => chatHidden(false));
if (localStorage.getItem("chatHidden")) chatHidden(true);
if (localStorage.getItem("chatWidth")) document.body.style.setProperty("--chat", `${localStorage.getItem("chatWidth")}px`);
drags($("split"), "x", () => $("chat").offsetWidth, (was, by) => chatWidth(was + by), () => chatWidth(null));

// ---------------------------------------------------------------------------------------------- server
function hello(m) {
  models = m.models;
  $("model").replaceChildren(...models.map((x) => el("option", { value: x.id, disabled: Boolean(x.missing),
    title: x.missing ?? undefined }, x.missing ? `${x.label} (${x.missing})` : x.label)));
  $("model").value = m.model;
  $("log").replaceChildren();
  live = null;
  tools.clear();
  m.chat.forEach(addEvent);
  setBusy(m.busy);
  setView(m.view);
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $("status").textContent = ""; };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "hello") hello(m);
    else if (m.type === "chat") addEvent(m.event);
    else if (m.type === "busy") setBusy(m.busy);
    else if (m.type === "view") setView(m.view);
  };
  ws.onclose = () => { $("status").textContent = "Not connected, retrying…"; setTimeout(connect, 1500); };
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("input").value.trim();
  if (!text || busy || ws?.readyState !== WebSocket.OPEN) return;
  say({ type: "send", text });
  $("input").value = "";
});
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); }
});
$("stop").addEventListener("click", () => say({ type: "stop" }));
$("new").addEventListener("click", () => say({ type: "new_chat" }));
$("model").addEventListener("change", (e) => say({ type: "new_chat", model: e.target.value }));
$("all").addEventListener("click", () => say({ type: "arrange", panels: view.panels.map((p) => p.id) }));
$("libraries").addEventListener("click", () => say({ type: "show_libraries" }));
connect();
