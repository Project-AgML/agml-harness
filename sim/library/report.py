"""Figures and a coverage table for one or more built libraries, side by side (main environment).

    uv run python sim/library/report.py OUT_DIR LIBRARY_DIR [LIBRARY_DIR ...]

Each LIBRARY_DIR holds a manifest.yaml and plants.jsonl (sim/library/build.py); its renders are read from the cache
the manifest names. Measured values are keyed by card trait id. Writes to OUT_DIR:
- contact_v<N>.png   every plant of a run, shortest first
- pairs.png          the first plants of each run side by side (same trait targets), with the ear up close
- timelapse.png      the model's default plant by age (from a version 1 run)
- coverage.png       per trait: the card's range, and the values measured on each run's plants
- targets.png        target vs measured per trait and run
- coverage.md        the table behind coverage.png
"""

from __future__ import annotations

import argparse
import re
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import library_core as core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COLOURS = {1: "#257de0", 2: "#f47230"}           # validated pair (dataviz validate_palette.js, light surface)
MARKERS = {1: "o", 2: "s"}
BAND, INK, INK2 = "#e6e6e6", "#1f1f1f", "#6b6b6b"
# trait labels where the id reads badly; others are the id in words. Filled per crop by set_traits().
LABELS = {"plant_height": "Plant height", "tillers_per_plant": "Ears per plant", "inflorescence_length": "Spike length (no awns)",
          "spikelets_per_inflorescence": "Spikelets per spike", "fruit_length": "Pod length", "seeds_per_fruit": "Seeds per pod"}
FAMILY_LABELS = {"Musaceae": {"inflorescence_length": "Bunch length", "fruit_length": "Finger length",
                             "hands_per_inflorescence": "Hands per bunch", "fruits_per_inflorescence": "Fingers per bunch",
                             "fruits_per_hand": "Fingers per hand"}}   # crop words where the generic ones mislead
COUNT_WORD = {"tillers_per_plant": "ears", "pods_per_plant": "pods", "fruits_per_inflorescence": "fingers"}   # the count shown under each plant
TRAITS: dict = {}                                   # card trait: (label, scale, unit)
FIXED_V1: list = []
VARIANTS: dict = {}                                 # variant: description (from the link)                                 # traits the model fixes in v1 (shown with the v2 close-ups)


def set_traits(card: dict, link: dict) -> None:
    """The traits to report for this crop: every card trait the link does not leave to the scene, in card order;
    lengths under 60 cm shown in cm."""
    TRAITS.clear()
    FIXED_V1.clear()
    for t in dict.fromkeys(r["trait"] for r in card.get("traits") or []):
        entry = (link.get("traits") or {}).get(t, {})
        if entry.get("status") in ("scene", None):
            continue
        rows = core.trait_rows(card, t)
        unit = rows[0].get("unit", "")
        k, u = (100, "cm") if unit == "m" and max(r["max"] for r in rows) <= 0.6 else (1, unit)
        labels = {**LABELS, **FAMILY_LABELS.get((card.get("identity") or {}).get("family"), {})}
        TRAITS[t] = (labels.get(t, t.replace("_", " ").capitalize()), k, u)
        if entry.get("status") == "fixed":
            FIXED_V1.append(t)


def count_trait(m: dict) -> tuple[str, str]:
    t = next((t for t in COUNT_WORD if t in m), None)
    return (t, COUNT_WORD[t]) if t else (None, "")


def load_run(d: Path) -> dict:
    man = yaml.safe_load((d / "manifest.yaml").read_text())
    lib = [json.loads(x) for x in (d / man["plants"]["file"]).read_text().splitlines() if x.strip()]
    renders = ROOT / (man["renders"]["cache"] or "missing")
    tl = [json.loads(x) for x in (renders / "timelapse.jsonl").read_text().splitlines() if x.strip()] \
        if (renders / "timelapse.jsonl").exists() else []
    # the height trait: as the manifest records it (builds since 2026-12-10), else plant_height; its unit from the card
    ht = man.get("build", {}).get("height_trait") or "plant_height"
    card_f = ROOT / man.get("inputs", {}).get("card", {}).get("path", "missing")
    rows = (yaml.safe_load(card_f.read_text()) or {}).get("traits") or [] if card_f.is_file() else []
    unit = next((r.get("unit") for r in rows if r.get("trait") == ht and not r.get("group")), "m")
    # "v": the variant's number, for ordering (v1, v1b, v1e -> 1; v2 -> 2); main() then numbers the libraries 1, 2 in
    # that order for colours and markers. "name": the variant as built (any name, e.g. "v1e"), for every label.
    # A library grown in batches has plant types, not a variant: it is named by its folder.
    name = str(man.get("variant") or d.name)
    num = re.match(r"v?(\d+)", name)
    return {"dir": renders, "v": int(num.group(1)) if num else 0, "name": name, "manifest": man, "lib": lib, "timelapse": tl,
            "height": ht, "height_unit": unit}


def height_label(run: dict, m: dict) -> str:
    v = m.get(run["height"])
    return f"{v:.2f} {run['height_unit']}" if isinstance(v, (int, float)) else "?"


def card_range(card: dict, trait: str) -> tuple[float, float]:
    rows = core.trait_rows(card, trait)
    return min(r["min"] for r in rows), max(r["max"] for r in rows)


def measured(run: dict, trait: str) -> list[float]:
    return [p["measured"].get(trait) for p in run["lib"] if p["measured"].get(trait) is not None]


def label_tile(im: Image.Image, lines: list[str]) -> Image.Image:
    d = ImageDraw.Draw(im)
    for k, s in enumerate(lines):
        d.text((8, 8 + 14 * k), s, fill=INK if k == 0 else INK2)
    return im


def grid(tiles: list[Image.Image], cols: int) -> Image.Image:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * w, (k // cols) * h))
    return sheet


def contact(out: Path, run: dict, cols: int = 10) -> Path | None:
    tiles = []
    for p in sorted(run["lib"], key=lambda p: p["measured"].get(run["height"], 0)):
        f = run["dir"] / "plants" / f"plant_{p['i']:03d}.png"
        if f.exists():
            m = p["measured"]
            ct, word = count_trait(m)
            tiles.append(label_tile(Image.open(f).convert("RGB"), [f"#{p['i']} {p['group'].replace('_cultivar', '')}",
                                                                   f"{height_label(run, m)}, {m.get(ct, '')} {word}"]))
    if not tiles:
        return None
    path = out / f"contact_{run['name']}.png"
    grid(tiles, cols).save(path)
    return path


def pairs(out: Path, runs: list[dict], n: int = 6) -> Path | None:
    """Columns = plants (same targets); rows = per run: whole plant, then the ear up close."""
    rows = []
    for run in runs:
        plants, ears = [], []
        for p in run["lib"][:n]:
            f, e = run["dir"] / "plants" / f"plant_{p['i']:03d}.png", run["dir"] / "plants" / f"close_{p['i']:03d}.png"
            if not (f.exists() and e.exists()):
                return None
            m = p["measured"]
            ct, word = count_trait(m)
            plants.append(label_tile(Image.open(f).convert("RGB").resize((240, 427)),
                                     [f"{run['name']}  #{p['i']}", f"{height_label(run, m)}, {m.get(ct, '')} {word}"]))
            shown = [t for t in FIXED_V1 if t in m and t in TRAITS and t != "leaflets_per_leaf"]
            extra = (", ".join(f"{TRAITS[t][0].lower()} {m[t] * TRAITS[t][1]:.3g}{'' if TRAITS[t][2] == 'count' else ' ' + TRAITS[t][2]}"
                               for t in shown) if shown and run["v"] > 1 else "the model's mesh")
            ears.append(label_tile(Image.open(e).convert("RGB").resize((240, 240)), [f"{run['name']} close-up", extra]))
        rows += [grid(plants, n), grid(ears, n)]
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    path = out / "pairs.png"
    sheet.save(path)
    return path


def timelapse(out: Path, runs: list[dict]) -> Path | None:
    run = next((r for r in runs if r["timelapse"]), None)
    if not run:
        return None
    run["fruit_word"] = count_trait(run["lib"][0]["measured"])[1] or "fruits"
    tiles = []
    for r in run["timelapse"]:
        f = run["dir"] / "timelapse" / f"age_{int(r['age']):03d}.png"
        if f.exists():
            tiles.append(label_tile(Image.open(f).convert("RGB"), [f"day {int(r['age'])}",
                                                                   f"{r['height']:.2f} m, {r['fruits']} {run['fruit_word']}"]))
    path = out / "timelapse.png"
    grid(tiles, len(tiles)).save(path)
    return path


def coverage_fig(out: Path, runs: list[dict], card: dict) -> tuple[Path, list[dict]]:
    fig, axes = plt.subplots(len(TRAITS), 1, figsize=(8, 1.05 * len(TRAITS) + 0.8))
    table = []
    for ax, (trait, (label, k, unit)) in zip(axes, TRAITS.items()):
        lo, hi = card_range(card, trait)
        ax.axvspan(lo * k, hi * k, color=BAND, zorder=0, lw=0)
        parts = []
        for j, run in enumerate(runs):
            vals = measured(run, trait)
            cov = core.coverage(lo, hi, vals)
            table.append({"trait": trait, "v": run["v"], "unit": unit, "k": k, "card": (lo, hi), **cov})
            y = 0.7 - 0.4 * j
            if vals:
                ax.scatter([v * k for v in vals], [y] * len(vals), s=22, marker=MARKERS[run["v"]], color=COLOURS[run["v"]],
                           edgecolors="white", linewidths=0.6, zorder=3, label=f"{run['name']}")
                parts.append(f"{run['name']} spans {cov['spanned']:.0%}" if hi > lo else
                             f"{run['name']} " + ("matches" if all(abs(x - lo) < 1e-9 for x in vals) else "differs"))
            else:
                ax.text(lo * k, y, f"  {run['name']}: fixed in the model", va="center", fontsize=7.5, color=INK2)
                parts.append(f"{run['name']} fixed")
        ax.set_ylim(0.1, 0.95)
        ax.set_yticks([])
        ax.set_title(f"{label} ({unit}), card {lo * k:g}–{hi * k:g}: " + ", ".join(parts), loc="left", fontsize=8.5, color=INK)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7.5, colors=INK2)
    handles = [plt.Line2D([], [], marker=MARKERS[r["v"]], ls="", color=COLOURS[r["v"]], label=lab)
               for r, lab in zip(runs, [f"{r['name']}: " + re.sub(r" \([^)]*\)", "", VARIANTS.get(f"{r['name']}", "").split(";")[0].replace("as v1, plus", "+")) for r in runs])]
    fig.legend(handles=handles, loc="upper left", fontsize=8, frameon=False, ncol=1)
    fig.text(0.01, 0.003, "grey band: the reference card's range (all its rows for the trait); one marker per built plant",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.95))
    path = out / "coverage.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, table


def target_of(p: dict, trait: str):
    return p["targets"].get(trait)


def targets_fig(out: Path, runs: list[dict]) -> Path:
    keys = list(TRAITS)
    fig, axes = plt.subplots(2, (len(keys) + 1) // 2, figsize=(2.6 * ((len(keys) + 1) // 2), 5.4))
    axes = axes.ravel()
    for ax, trait in zip(axes, keys):
        label, k, unit = TRAITS[trait]
        allv = []
        for run in runs:
            xy = [(p["targets"][trait] * k, p["measured"][trait] * k) for p in run["lib"]
                  if trait in p["targets"] and p["measured"].get(trait) is not None]
            if xy:
                x, y = zip(*xy)
                allv += list(x) + list(y)
                ax.scatter(x, y, s=14, marker=MARKERS[run["v"]], color=COLOURS[run["v"]], edgecolors="white",
                           linewidths=0.4, zorder=2, label=f"{run['name']}")
        if allv:
            lim = (min(allv) * 0.9, max(allv) * 1.05)
            ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
        ax.set_title(label, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel(f"target ({unit})", fontsize=7.5, color=INK2)
        ax.set_ylabel(f"measured ({unit})", fontsize=7.5, color=INK2)
        ax.tick_params(labelsize=7, colors=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[len(keys):]:
        ax.axis("off")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = out / "targets.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def coverage_md(out: Path, table: list[dict], runs: list[dict], link: dict) -> Path:
    vs = [r["v"] for r in runs]
    name = {r["v"]: r["name"] for r in runs}
    head = "| Trait | Card range | " + " | ".join(f"{name[v]} measured | {name[v]} spans | {name[v]} inside" for v in vs) + " |"
    lines = [head, "|" + "---|" * (2 + 3 * len(vs))]
    for trait in TRAITS:
        rows = {r["v"]: r for r in table if r["trait"] == trait}
        r0 = next(iter(rows.values()))
        k, u = r0["k"], r0["unit"]
        cells = []
        for v in vs:
            r = rows[v]
            if r["n"] and r["min"] is None:      # a one-value card range (e.g. 3 leaflets): spans it if all match
                vals = measured(next(x for x in runs if x["v"] == v), trait)
                ok = all(abs(x - r0["card"][0]) < 1e-9 for x in vals)
                cells += [f"{min(vals) * k:.3g}–{max(vals) * k:.3g}", "100%" if ok else "0%", "100%" if ok else ""]
                continue
            cells += ([f"{r['min'] * k:.3g}–{r['max'] * k:.3g}", f"{r['spanned']:.0%}", f"{r['inside']:.0%}"] if r["n"]
                      else ["fixed", "", ""])
        lines.append(f"| {trait} | {r0['card'][0] * k:g}–{r0['card'][1] * k:g} {u} | " + " | ".join(cells) + " |")
    for trait, v in link["traits"].items():
        if v.get("status") == "scene":
            lines.append(f"| {trait} | scene (field layout) |" + " |" * (3 * len(vs)))
    lines.append("")
    for run in runs:
        m = run["manifest"]
        sec = (m.get("renders") or {}).get("median_seconds_per_plant")   # not recorded for libraries grown in batches
        lines.append(f"{run['name']} ({m['library']}): {len(run['lib'])} plants, "
                     + (f"{sec:.1f} s per plant (median; builds, measurement and renders); " if sec is not None else "")
                     + f"plants.jsonl sha256 {m['plants']['sha256'][:12]}.")
    path = out / "coverage.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = sorted((load_run(d) for d in a.runs), key=lambda r: (r["v"], r["name"]))
    if len(runs) > len(COLOURS):
        sys.exit(f"the report compares at most {len(COLOURS)} libraries; got {len(runs)}")
    for i, r in enumerate(runs, 1):     # colours and markers by position, so any variant names work
        r["v"] = i
    card = yaml.safe_load((ROOT / runs[0]["manifest"]["inputs"]["card"]["path"]).read_text())
    link = core.read_link(core.link_dir_of(runs[0]["manifest"]))
    set_traits(card, link)
    VARIANTS.update(link.get("variants") or {})
    _, table = coverage_fig(a.out, runs, card)
    outs = [contact(a.out, r) for r in runs] + [pairs(a.out, runs), timelapse(a.out, runs), targets_fig(a.out, runs),
                                                coverage_md(a.out, table, runs, link)]
    for p in outs:
        print(p)


if __name__ == "__main__":
    main()
