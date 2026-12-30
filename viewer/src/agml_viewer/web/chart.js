// Interactive charts from show_chart specs (sandbox_lib.py): scatter, line, bar, histogram, drawn as SVG.
// Hover shows values (nearest point within reach; the nearest x on lines), the legend hides groups, "Table" shows
// the numbers, and a click on a plant's point asks for its pictures. Text goes in with textContent only.

const NS = "http://www.w3.org/2000/svg";
const SLOTS = 8;                      // --series-1 ... --series-8 in style.css, in this fixed order
const MARGIN = { top: 12, right: 16, bottom: 44, left: 58 };
const svg = (tag, attrs = {}) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
const fmt = (v) => typeof v !== "number" ? String(v ?? "") : Math.abs(v) >= 10000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 })
  : Number(v.toPrecision(4)).toString();

// Round ticks covering [lo, hi].
function ticks(lo, hi, n = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return { ticks: out, lo: Math.min(lo, out[0]), hi: Math.max(hi, out.at(-1)) };
}

export function chart(spec, { el, onPlant }) {
  const wrap = el("figure", { class: "chart" });
  const groups = spec.groups.length ? spec.groups : [""];
  const colour = (g) => `var(--series-${(groups.indexOf(g) % SLOTS) + 1})`;     // follows the group, not its rank
  const hidden = new Set();
  const plot = el("div", { class: "plot" });
  const tip = el("div", { class: "tip", role: "status", hidden: true });
  const legend = groups.length > 1 ? el("div", { class: "legend" }, ...groups.map((g) => {
    const key = el("span", { class: spec.kind === "line" ? "key line" : "key" });
    key.style.background = colour(g);
    return el("label", {}, el("input", { type: "checkbox", checked: true, onchange: (e) => {
      e.target.checked ? hidden.delete(g) : hidden.add(g);
      draw();
    } }), key, g);
  })) : "";
  const table = el("div", { class: "table-view", hidden: true });
  const toggle = el("button", { type: "button", onclick: () => {
    table.hidden = !table.hidden;
    toggle.textContent = table.hidden ? "Table" : "Hide table";
    if (!table.hidden && !table.firstChild) table.append(tableOf(spec, el));
  } }, "Table");
  wrap.append(el("figcaption", {}, el("strong", {}, spec.title || `${spec.y_label} by ${spec.x_label}`), toggle), legend, plot, tip, table);

  function draw() {
    tip.hidden = true;                // a redraw (resize, legend) moves the marks under it
    const W = Math.max(plot.clientWidth, 260), iw = W - MARGIN.left - MARGIN.right;
    const g = (r) => spec.color ? String(r[spec.color]) : "";
    const rows = (spec.rows ?? []).filter((r) => !hidden.has(g(r)));
    let H = Math.min(Math.max(220, W * 0.6), 420), top = MARGIN.top, pic = null;
    if (spec.kind === "pictures") {      // picture size first: it sets the chart's height (or its top room)
      const pts = rows.filter((r) => typeof r[spec.x] === "number" && (!spec.y || typeof r[spec.y] === "number"));
      const same = new Map();            // plants at one x stack upward when there is no y
      for (const r of pts) same.set(r[spec.x], (same.get(r[spec.x]) ?? 0) + 1);
      const xsU = [...same.keys()].sort((a, b) => a - b);
      const span = ((xsU.at(-1) - xsU[0]) * 1.12) || 1;
      const gap = Math.min(...xsU.slice(1).map((v, i) => ((v - xsU[i]) / span) * iw), iw / 3);
      const w = Math.max(28, Math.min(110, (spec.y ? (iw / Math.sqrt(pts.length + 1)) * 0.7 : gap) * 0.95));
      const h = w * (spec.y ? 1.4 : 1.6);
      if (spec.y) { H = 520; top += h; } else H = MARGIN.top + MARGIN.bottom + Math.max(1, ...same.values()) * h + 6;
      pic = { pts, w, h };
    }
    const M = { ...MARGIN, top };
    const s = svg("svg", { width: W, height: H, role: "img", "aria-label": spec.title || "chart" });
    const ih = H - M.top - M.bottom;
    let X, Y, xt, yt, band = null;
    if (spec.kind === "histogram") {
      const e = spec.edges, top = Math.max(1, ...groups.filter((q) => !hidden.has(q)).flatMap((q) => spec.counts[q]));
      xt = ticks(e[0], e.at(-1)); yt = ticks(0, top);
    } else if (spec.kind === "pictures" && !spec.y) {    // plants stand on the x axis; the y axis counts them
      const xs = rows.map((r) => r[spec.x]).filter((v) => typeof v === "number");
      if (!xs.length) { plot.replaceChildren(el("p", { class: "note" }, "Nothing to draw: no numbers in x.")); return; }
      const pad = (Math.max(...xs) - Math.min(...xs)) * 0.06 || 1;
      xt = ticks(Math.min(...xs) - pad, Math.max(...xs) + pad); yt = { ticks: [], lo: 0, hi: 1 };
    } else if (spec.kind === "bar") {
      band = [...new Set(rows.map((r) => String(r[spec.x])))];
      const ys = rows.map((r) => r[spec.y]).filter((v) => typeof v === "number");
      yt = ticks(Math.min(0, ...ys), Math.max(0, ...ys));
    } else {
      const xs = rows.map((r) => r[spec.x]).filter((v) => typeof v === "number");
      const ys = rows.map((r) => r[spec.y]).filter((v) => typeof v === "number");
      if (!xs.length || !ys.length) { plot.replaceChildren(el("p", { class: "note" }, "Nothing to draw: no numbers in these columns.")); return; }
      const pad = (a, b) => (b - a) * 0.04 || Math.abs(a) * 0.1 || 1;
      const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      xt = ticks(x0 - pad(x0, x1), x1 + pad(x0, x1)); yt = ticks(y0 - pad(y0, y1), y1 + pad(y0, y1));
    }
    if (xt) X = (v) => M.left + ((v - xt.lo) / (xt.hi - xt.lo)) * iw;
    Y = (v) => M.top + ih - ((v - yt.lo) / (yt.hi - yt.lo)) * ih;
    const grid = svg("g", { class: "grid" }), axes = svg("g", { class: "axis" }), marks = svg("g");
    for (const v of yt.ticks) {
      grid.append(svg("line", { x1: M.left, x2: M.left + iw, y1: Y(v), y2: Y(v) }));
      const t = svg("text", { x: M.left - 6, y: Y(v) + 4, "text-anchor": "end" }); t.textContent = fmt(v); axes.append(t);
    }
    if (xt) for (const v of xt.ticks) {
      const t = svg("text", { x: X(v), y: M.top + ih + 18, "text-anchor": "middle" }); t.textContent = fmt(v); axes.append(t);
    }
    const xl = svg("text", { x: M.left + iw / 2, y: H - 6, "text-anchor": "middle", class: "label" }); xl.textContent = spec.x_label;
    const yl = svg("text", { x: 14, y: M.top + ih / 2, "text-anchor": "middle", class: "label", transform: `rotate(-90 14 ${M.top + ih / 2})` });
    yl.textContent = spec.y_label;
    axes.append(svg("line", { x1: M.left, x2: M.left + iw, y1: M.top + ih, y2: M.top + ih }), xl, yl);
    s.append(grid, axes, marks);
    const targets = [];               // [x, y, text lines, row] for hover
    if (spec.kind === "pictures") {
      const { pts, w, h } = pic;
      const seen = new Map();
      for (const r of pts) {
        const k = seen.get(r[spec.x]) ?? 0; seen.set(r[spec.x], k + 1);
        const cx = X(r[spec.x]), base = spec.y ? Y(r[spec.y]) : M.top + ih - h * k;   // where the plant stands
        const cy = base - h / 2;
        const src = spec.pictures?.[r.plant], q = g(r);
        if (src) {
          marks.append(svg("image", { href: "/api/image?path=" + encodeURIComponent(src), x: cx - w / 2, y: cy - h / 2, width: w,
            height: h, preserveAspectRatio: "xMidYMax meet" }));
          marks.append(svg("rect", { x: cx - w * 0.3, y: base - 1.5, width: w * 0.6, height: 3, rx: 1.5, fill: colour(q) }));
        } else marks.append(svg("circle", { cx, cy: base, r: 4, fill: colour(q), class: "dot" }));
        targets.push([cx, cy, q, r]);
      }
    } else if (spec.kind === "scatter" || spec.kind === "line") {
      for (const q of groups) {
        if (hidden.has(q)) continue;
        const pts = rows.filter((r) => g(r) === q && typeof r[spec.x] === "number" && typeof r[spec.y] === "number");
        if (spec.kind === "line") {
          pts.sort((a, b) => a[spec.x] - b[spec.x]);
          marks.append(svg("polyline", { points: pts.map((r) => `${X(r[spec.x])},${Y(r[spec.y])}`).join(" "), fill: "none",
            stroke: colour(q), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
        }
        for (const r of pts) {
          if (spec.kind === "scatter" || pts.length <= 60)
            marks.append(svg("circle", { cx: X(r[spec.x]), cy: Y(r[spec.y]), r: spec.kind === "line" ? 3 : 4, fill: colour(q), class: "dot" }));
          targets.push([X(r[spec.x]), Y(r[spec.y]), q, r]);
        }
      }
    } else if (spec.kind === "bar") {
      const shown = groups.filter((q) => !hidden.has(q)), slot = iw / Math.max(band.length, 1);
      const w = Math.min(24, (slot * 0.7) / shown.length);
      band.forEach((cat, i) => {
        const t = svg("text", { x: M.left + slot * (i + 0.5), y: M.top + ih + 18, "text-anchor": "middle" });
        t.textContent = cat.length > 14 ? cat.slice(0, 13) + "…" : cat; axes.append(t);
        shown.forEach((q, j) => {
          const r = rows.find((x) => String(x[spec.x]) === cat && g(x) === q);
          if (!r || typeof r[spec.y] !== "number") return;
          const x = M.left + slot * (i + 0.5) + (j - (shown.length - 1) / 2) * (w + 2) - w / 2;
          const y0 = Y(0), y1 = Y(r[spec.y]);
          marks.append(bar(x, Math.min(y0, y1), w, Math.abs(y0 - y1), colour(q), y1 > y0));
          targets.push([x + w / 2, y1, q, r]);
        });
      });
    } else {
      const shown = groups.filter((q) => !hidden.has(q)), e = spec.edges;
      for (let i = 0; i < e.length - 1; i++) {
        const x0 = X(e[i]), bw = X(e[i + 1]) - x0, w = Math.max(1, (bw - 2) / shown.length);
        shown.forEach((q, j) => {
          const c = spec.counts[q][i];
          if (!c) return;
          marks.append(bar(x0 + 1 + j * w, Y(c), Math.max(1, w - (shown.length > 1 ? 1 : 0)), Y(0) - Y(c), colour(q), false));
          targets.push([x0 + 1 + j * w + w / 2, Y(c), q, { [spec.x]: `${fmt(e[i])} to ${fmt(e[i + 1])}`, plants: c }]);
        });
      }
    }
    const ring = svg("circle", { r: 7, class: "hover", visibility: "hidden" });
    const cross = svg("line", { y1: M.top, y2: M.top + ih, class: "cross", visibility: "hidden" });
    s.append(cross, ring);
    let near = null;
    const nearest = (px, py) => {
      let best = null, d = Infinity;
      if (spec.kind === "line") {           // the line's x the pointer is closest to, every group there
        for (const t of targets) { const dx = Math.abs(t[0] - px); if (dx < d) { d = dx; best = t; } }
        return best && d < 40 ? targets.filter((t) => t[3][spec.x] === best[3][spec.x]) : null;
      }
      for (const t of targets) { const dd = Math.hypot(t[0] - px, t[1] - py); if (dd < d) { d = dd; best = t; } }
      return best && d <= (spec.kind === "pictures" ? 60 : 24) ? [best] : null;
    };
    s.addEventListener("pointermove", (ev) => {
      const b = s.getBoundingClientRect();
      near = nearest(ev.clientX - b.left, ev.clientY - b.top);
      if (!near) { tip.hidden = true; ring.setAttribute("visibility", "hidden"); cross.setAttribute("visibility", "hidden"); s.style.cursor = ""; return; }
      const [x, y, , r] = near[0];
      if (spec.kind === "line") { cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible"); }
      else { ring.setAttribute("cx", x); ring.setAttribute("cy", y); ring.setAttribute("visibility", "visible"); }
      tip.replaceChildren(...near.flatMap(([, , q, row]) => lines(spec, q, row, colour(q), el)));
      if (spec.library && typeof r.plant === "number") tip.append(el("small", {}, "Click to see this plant"));
      tip.hidden = false;
      const w = tip.offsetWidth;                       // right of the point, or left of it where it would not fit
      tip.style.left = `${Math.max(0, x + 14 + w <= W ? x + 14 : x - 14 - w)}px`;
      tip.style.top = `${Math.max(0, y - tip.offsetHeight - 10) + plot.offsetTop}px`;
      s.style.cursor = spec.library && typeof r.plant === "number" ? "pointer" : "";
    });
    s.addEventListener("pointerleave", () => { tip.hidden = true; ring.setAttribute("visibility", "hidden"); cross.setAttribute("visibility", "hidden"); });
    s.addEventListener("click", () => {
      const ids = (near ?? []).map((t) => t[3].plant).filter((i) => typeof i === "number");
      if (spec.library && ids.length) onPlant(spec.library, [...new Set(ids)]);
    });
    plot.replaceChildren(s);
  }
  const fit = new ResizeObserver(() => draw());
  fit.observe(plot);
  return { node: wrap, close: () => fit.disconnect() };
}

// A bar with a 4px rounded data end, square at the baseline.
function bar(x, y, w, h, fill, down) {
  const r = Math.min(4, w / 2, h);
  const d = down
    ? `M${x},${y}h${w}v${h - r}a${r},${r} 0 0 1 ${-r},${r}h${-(w - 2 * r)}a${r},${r} 0 0 1 ${-r},${-r}z`
    : `M${x},${y + h}v${-(h - r)}a${r},${r} 0 0 1 ${r},${-r}h${w - 2 * r}a${r},${r} 0 0 1 ${r},${r}v${h - r}z`;
  return svg("path", { d, fill, class: "bar" });
}

// The tooltip's lines for one row: values first, names after; a short stroke keys the group.
function lines(spec, group, row, colour, el) {
  const key = el("span", { class: "key line" });
  key.style.background = colour;
  const keys = [spec.y, ...(spec.kind === "histogram" ? ["plants"] : []), spec.x, ...(spec.tooltip ?? []),
    ...(typeof row.plant === "number" && !spec.tooltip?.includes("plant") ? ["plant"] : [])].filter((k) => k && k in row);
  return [el("div", { class: "tip-row" }, ...(group ? [key, el("span", {}, group)] : [])),
    ...[...new Set(keys)].map((k) => el("div", { class: "tip-row" }, el("strong", {}, fmt(row[k])), el("span", {}, k.replaceAll("_", " "))))];
}

function tableOf(spec, el) {
  if (spec.kind === "histogram") {
    const gs = Object.keys(spec.counts);
    return el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, spec.x_label), ...gs.map((q) => el("th", {}, q || "plants")))),
      el("tbody", {}, ...spec.edges.slice(0, -1).map((e, i) => el("tr", {}, el("td", {}, `${fmt(e)} to ${fmt(spec.edges[i + 1])}`),
        ...gs.map((q) => el("td", {}, String(spec.counts[q][i])))))));
  }
  const cols = Object.keys(spec.rows[0] ?? {});
  return el("table", {}, el("thead", {}, el("tr", {}, ...cols.map((c) => el("th", {}, c.replaceAll("_", " "))))),
    el("tbody", {}, ...spec.rows.map((r) => el("tr", {}, ...cols.map((c) => el("td", {}, fmt(r[c])))))));
}
