"""What the model's code gets in the sandbox (pysandbox.py copies this file in as `viewer.py` and runs `main`).

    plants(library)        the library's plants as a pandas DataFrame: plant, plant_type, then each measured trait
                           (its unit in units(library)), then target_<trait> (the value the plant was asked for)
    card(library)          the crop card the library was grown from (a dict, as in the YAML)
    card_ranges(library)   the card's trait rows as a DataFrame: trait, plant_type, min, typical, max, unit
    units(library)         {trait: unit}
    picture(library, plant, view)   the plant's stored picture as a PIL image (view: side, top, close-up)
    show_table(df, title)  a table in the panel
    show_chart(data, x, y, kind, color, ...)   an interactive chart in the panel (drawn by the viewer)
    show_markdown(title, text)   Markdown text (tables too: DataFrame.to_markdown() works)
    show_figure(fig)       a matplotlib figure as a picture (figures left open are shown too)
    print(...)             for the model: it reads it back; the panel keeps it folded away

Only the libraries the call names are there, read-only. Runs with no network and nothing of the computer but the
Python libraries.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

OUT = "result.json"
MAX = {"table": 8, "chart": 6, "figure": 6, "markdown": 8}
MAX_ROWS = 500          # per table in the panel
MAX_POINTS = 5000       # per chart
MAX_TEXT = 20000
KINDS = ("scatter", "line", "bar", "histogram", "pictures")
MAX_PICTURES = 30

_inputs: dict = {}
_outputs: list[dict] = []
_notes: list[str] = []


def _library(name: str) -> dict:
    if name not in _inputs:
        raise KeyError(f"library {name!r} was not given to this run; given: {list(_inputs) or 'none'} "
                       "(name it in run_python's `libraries`)")
    return _inputs[name]


def plants(library: str):
    """The library's plants: plant, plant_type, the measured traits, then target_<trait>."""
    import pandas as pd

    lib = _library(library)
    rows = []
    with open(lib["plants"]) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            row = {"plant": r["i"], "plant_type": r.get("group")}
            row.update({k: v for k, v in (r.get("measured") or {}).items() if isinstance(v, (int, float))})
            row.update({f"target_{k}": v for k, v in (r.get("targets") or {}).items() if isinstance(v, (int, float))})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs["library"] = library
    return df


def card(library: str) -> dict:
    import yaml

    with open(_library(library)["card"]) as f:
        return yaml.safe_load(f)


def card_ranges(library: str):
    import pandas as pd

    rows = [{"trait": t.get("trait"), "plant_type": t.get("plant_type") or t.get("group"), "min": t.get("min"),
             "typical": t.get("typical"), "max": t.get("max"), "unit": t.get("unit")}
            for t in card(library).get("traits") or [] if isinstance(t, dict)]
    return pd.DataFrame(rows)


def picture(library: str, plant: int, view: str = "side"):
    """The plant's stored picture (a PIL image, RGBA on white), for figures, layouts or measuring."""
    from PIL import Image

    names = {"side": "plant", "top": "top", "close-up": "close"}
    if view not in names:
        raise ValueError("view is side, top or close-up")
    folder = _library(library).get("pictures")
    if not folder:
        raise FileNotFoundError(f"library {library!r} has no stored pictures")
    path = f"{folder}/{names[view]}_{int(plant):03d}.png"
    if not os.path.exists(path):
        raise FileNotFoundError(f"no stored {view} picture of plant {plant}")
    return Image.open(path)


def units(library: str) -> dict:
    return dict(_library(library).get("units") or {})


def _full(kind: str) -> bool:
    if sum(o["type"] == kind for o in _outputs) >= MAX[kind]:
        _notes.append(f"only {MAX[kind]} {kind}s are shown per run")
        return True
    return False


def _value(v):
    """A JSON value: numpy numbers as numbers, NaN as null."""
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


def _records(data, columns=None) -> list[dict]:
    import pandas as pd

    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if columns:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"no column {missing}; columns are {list(df.columns)}")
        df = df[list(dict.fromkeys(columns))]
    return [{str(k): _value(v) for k, v in row.items()} for row in df.to_dict("records")]


def show_table(data, title: str = "") -> None:
    """A table in the panel (a DataFrame, or a list of dicts). Up to 500 rows are shown."""
    import pandas as pd

    if _full("table"):
        return
    df = data
    if isinstance(df, pd.DataFrame) and not isinstance(df.index, pd.RangeIndex):
        named = any(n is not None for n in df.index.names)       # a groupby's keys are kept; row numbers are not
        df = df.reset_index(drop=not named)
    rows = _records(df)
    _outputs.append({"type": "table", "title": str(title), "columns": list(rows[0]) if rows else
                     [str(c) for c in getattr(df, "columns", [])], "rows": rows[:MAX_ROWS], "total": len(rows)})


def show_chart(data, x: str, y: str | None = None, kind: str = "scatter", color: str | None = None,
               title: str = "", x_label: str = "", y_label: str = "", tooltip: list[str] | None = None,
               bins: int = 20, view: str = "side") -> None:
    """An interactive chart drawn by the viewer: hover for values, legend to hide groups, a table view, and a click
    on a plant's point shows its pictures.
    kind: scatter (x, y numbers), line (x, y; one line per color group, sorted by x), bar (x a category, y a
    number), histogram (x numbers; counts in `bins` shared bins) or pictures (each plant's stored picture placed at
    its x, and its y if given, else standing on the x axis; `view` side, top or close-up; needs plants(...) rows with
    their plant column, at most 30: pick a sample). color: a column of groups, up to 3 on scatter and
    histogram charts and 8 on line and bar charts."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if kind not in ("histogram", "pictures") and y is None:
        raise ValueError(f"a {kind} chart needs y")
    if _full("chart"):
        return
    library = getattr(data, "attrs", {}).get("library") or (next(iter(_inputs)) if len(_inputs) == 1 else None)
    keep = [x, *([y] if y else []), *([color] if color else []), *(tooltip or [])]
    if "plant" in getattr(data, "columns", []) and "plant" not in keep:
        keep.append("plant")
    rows = _records(data, keep)
    if kind == "pictures":
        if not library or "plant" not in keep:
            raise ValueError("a pictures chart needs rows from plants(library), with their plant column")
        if len(rows) > MAX_PICTURES:
            raise ValueError(f"a pictures chart shows at most {MAX_PICTURES} plants, not {len(rows)}: pick a sample")
        if view not in ("side", "top", "close-up"):
            raise ValueError("view is side, top or close-up")
    groups = list(dict.fromkeys(str(r[color]) for r in rows)) if color else []
    most = 3 if kind in ("scatter", "histogram", "pictures") else 8      # more overlapping groups can't be told apart reliably
    if len(groups) > most:
        raise ValueError(f"color has {len(groups)} groups; a {kind} chart can show {most} (filter, or one chart per "
                         "group)")
    spec = {"type": "chart", "kind": kind, "title": str(title), "x": x, "y": y, "color": color,
            "x_label": x_label or x,
            "y_label": y_label or (y or ("" if kind == "pictures" else "plants")), "tooltip": tooltip or [],
            "groups": groups, "library": library, "view": view}
    if kind == "histogram":
        vals = [r[x] for r in rows if isinstance(r[x], (int, float))]
        if not vals:
            raise ValueError(f"no numbers in {x!r}")
        lo, hi = min(vals), max(vals)
        n = max(1, min(int(bins), 100))
        w = (hi - lo) / n or 1.0
        edges = [lo + i * w for i in range(n + 1)]
        counts = {g: [0] * n for g in (groups or [""])}
        for r in rows:
            v = r[x]
            if isinstance(v, (int, float)):
                counts[str(r[color]) if color else ""][min(int((v - lo) / w), n - 1)] += 1
        spec.update(edges=edges, counts=counts, n=len(vals))
    else:
        if len(rows) > MAX_POINTS:
            _notes.append(f"chart {title or y!r}: only the first {MAX_POINTS} of {len(rows)} points are drawn")
        spec["rows"] = rows[:MAX_POINTS]
    _outputs.append(spec)


def show_markdown(title: str, text: str | None = None) -> None:
    """Markdown in the panel: headings, lists, bold, tables (DataFrame.to_markdown() makes one). Same order as the
    chat tool, show_markdown(title, text); show_markdown(text) alone has no title."""
    if text is None:
        title, text = "", title
    if _full("markdown"):
        return
    _outputs.append({"type": "markdown", "title": str(title), "text": str(text)[:MAX_TEXT]})


def show_figure(fig=None, title: str = "") -> None:
    """A matplotlib figure as a picture in the panel (default: the current one)."""
    import matplotlib.pyplot as plt

    if _full("figure"):
        return
    fig = fig or plt.gcf()
    name = f"figure_{sum(o['type'] == 'figure' for o in _outputs) + 1}.png"
    fig.savefig(name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    _outputs.append({"type": "figure", "title": str(title), "file": name})


class _Text:
    """print() goes to the panel, in order with the other outputs."""

    def write(self, s: str) -> int:
        if s:
            if _outputs and _outputs[-1]["type"] == "text":
                _outputs[-1]["text"] += s
            else:
                _outputs.append({"type": "text", "text": s})
        return len(s)

    def flush(self) -> None:
        pass


def main() -> None:
    global _inputs
    with open("inputs.json") as f:
        _inputs = json.load(f)["libraries"]
    import numpy as np
    import pandas as pd

    env = {"__name__": "__main__", "np": np, "pd": pd, "plants": plants, "card": card, "card_ranges": card_ranges,
           "units": units, "picture": picture, "show_table": show_table, "show_markdown": show_markdown, "show_chart": show_chart, "show_figure": show_figure}
    error, t0 = None, time.perf_counter()
    sys.stdout = sys.stderr = _Text()
    try:
        with open("code.py") as f:
            exec(compile(f.read(), "code.py", "exec"), env)
    except MemoryError:
        error = "MemoryError: the code used more memory than allowed"
    except BaseException as e:      # noqa: BLE001 - the model's code: report anything
        lines = traceback.format_exception(type(e), e, e.__traceback__)
        error = "".join(l for l in lines if "code.py" in l or not l.startswith("  File")).strip()
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    if "matplotlib.pyplot" in sys.modules:     # figures the code drew but did not show (MPLBACKEND is Agg)
        plt = sys.modules["matplotlib.pyplot"]
        for n in plt.get_fignums():
            show_figure(plt.figure(n))
    total = 0
    for o in _outputs:
        if o["type"] == "text":
            o["text"] = o["text"][:max(0, MAX_TEXT - total)]
            total += len(o["text"])
    result = {"outputs": [o for o in _outputs if o["type"] != "text" or o["text"]], "error": error,
              "notes": list(dict.fromkeys(_notes)), "seconds": round(time.perf_counter() - t0, 2)}
    with open(OUT + ".part", "w") as f:
        json.dump(result, f)
    os.replace(OUT + ".part", OUT)
