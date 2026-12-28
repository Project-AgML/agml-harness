"""The reviewer's anchor: Helios's own plant of the crop, built from its plant model with no change by the builder,
rendered like the plants under review (from the side, from above). The reviewer is told to treat it as an acceptable
plant of the crop and to grade the library plants against it: Helios is the standard, the builder's changes are
improvements on it (19 Dec: the reviewer graded plain Helios wheat 3 doubtful + 1 unusual, so its bar sat above
Helios itself and no Helios-based library could pass).

    sim/.venv-helios/bin/python sim/library/helios_anchor.py LINK_DIR OUT_DIR [--age DAYS] [--seed 1]

The model is the one the build file must load (build.helios_model_for: the launcher's record, else the study map);
none: no anchor (exit 0, nothing written). Build parameters: Helios's own, not the card's and not the builder's.
Every count parameter the model declares (is_integer) at its declared maximum, so the anchor shows the model at its
fullest (e.g. wheat: tiller_count 4; the default is 0, one bare culm); the rest at Helios's defaults. The declarations
are read from Helios's source (PlantLibrary.cpp, PlantArchitectureInternal.h), so nothing here names a crop.
Writes OUT_DIR/anchor_side.png, anchor_top.png, anchor.json (model, build parameters, age, seed, height).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import library_core as core  # noqa: E402

PA_SRC = core.ROOT / "sim/helios-src/helios-core/plugins/plantarchitecture"
REG = re.compile(r'registerPlantModelBuildParameters\(\s*"([^"]+)"\s*,\s*\{([^}]*)\}')
DECL = re.compile(r'BuildParameterDeclaration\s+(\w+)\s*\{\s*"([^"]+)"\s*,\s*([-+\d.eE]+)f?\s*,\s*([-+\d.eE]+)f?\s*,'
                  r'\s*(true|false)')


def declarations(model: str, src: Path = PA_SRC) -> dict:
    """{parameter name: (min, max, is_integer)} of the model's structure build parameters, from Helios's source."""
    lib = (src / "src/PlantLibrary.cpp").read_text(errors="replace")
    ids = next(([x.strip() for x in m.group(2).split(",") if x.strip()] for m in REG.finditer(lib)
                if m.group(1) == model), [])
    text = "".join(p.read_text(errors="replace") for p in sorted((src / "src").glob("*.h")) + sorted((src / "include").glob("*.h")))
    decl = {m.group(1): (m.group(2), float(m.group(3)), float(m.group(4)), m.group(5) == "true") for m in DECL.finditer(text)}
    return {decl[i][0]: decl[i][1:] for i in ids if i in decl}


def anchor_parameters(model: str, src: Path = PA_SRC) -> dict:
    """Every count parameter at its declared maximum; the rest left to Helios's defaults."""
    return {name: int(hi) for name, (lo, hi, is_int) in declarations(model, src).items() if is_int}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("link_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--age", type=float)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stages", default=None, help="also at these stages, bbch=age,...: anchor_side_s<bbch>.png "
                                                   "(28 Dec: a staged library's standard, at the same ages)")
    a = ap.parse_args()
    import batch
    import build as bld
    from pyhelios import Context, PlantArchitecture
    from pyhelios.types import vec3
    fd = core.load_foundation(a.link_dir.resolve())
    model = bld.helios_model_for(fd)
    if not model:
        print("no Helios model for this crop: no anchor")
        return
    age = a.age if a.age is not None else float(core.read_link(a.link_dir.resolve())["build_age_days"])
    params = anchor_parameters(model)
    ctx = Context()
    ctx.seedRandomGenerator(int(a.seed))
    pa = PlantArchitecture(ctx)
    pa.loadPlantModelFromLibrary(model)
    pid = int(pa.buildPlantInstanceFromLibrary(vec3(0.0, 0.0, 0.0), float(age), params or None))
    built = (ctx, pa, pid)
    a.out.mkdir(parents=True, exist_ok=True)
    top = batch.top_of(built)
    frame = batch.side_frame(fd, top)
    bld.render(built, a.out / "anchor_side.png", height_m=frame, size=batch.REVIEW_SIDE)
    batch.render_top(built, a.out / "anchor_top.png", frame, size=batch.REVIEW_TOP)
    info = {"model": model, "build_parameters": params, "age_days": age, "seed": a.seed, "height_m": round(top, 3),
            "made_by": "sim/library/helios_anchor.py: Helios's model, count parameters at their declared maximum"}
    if a.stages:      # the same model at each stage's age, each framed on itself (a seedling fills its picture)
        info["stages"] = {}
        for item in a.stages.split(","):
            b, _, d = item.partition("=")
            c = Context()
            c.seedRandomGenerator(int(a.seed))
            p = PlantArchitecture(c)
            p.loadPlantModelFromLibrary(model)
            q = int(p.buildPlantInstanceFromLibrary(vec3(0.0, 0.0, 0.0), float(d), params or None))
            t = batch.top_of((c, p, q))
            bld.render((c, p, q), a.out / f"anchor_side_s{int(b)}.png", height_m=batch.stage_frame(t),
                       size=batch.REVIEW_SIDE)
            info["stages"][str(int(b))] = {"age": float(d), "height_m": round(t, 3), "side": f"anchor_side_s{int(b)}.png"}
            del p, c
    (a.out / "anchor.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
