"""views.py: organ-coloured views and close-ups for the builder, rebuilt as recorded (no Helios needed here: fakes)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/library"))
spec = importlib.util.spec_from_file_location("views_mod", ROOT / "sim/library/views.py")
vw = importlib.util.module_from_spec(spec); spec.loader.exec_module(vw)


# ---- which primitive is which organ --------------------------------------------------------------------------------

class Ctx:
    """The Context calls organ_uuids uses: primitives with vertices and string/int data, objects of primitives."""
    def __init__(self, prims, objects):
        self.prims, self.objects = prims, objects     # uuid -> (vertices, data); obj -> [uuids]

    def getAllUUIDs(self):
        return list(self.prims)

    def doesPrimitiveDataExist(self, u, k):
        return k in self.prims[u][1]

    def getPrimitiveData(self, u, k, t):
        return self.prims[u][1][k]

    def getPrimitiveVertices(self, uuids):
        return [c for u in uuids for v in self.prims[u][0] for c in v], None

    def getObjectPrimitiveUUIDs(self, obj):
        return self.objects[obj]


class PA:
    """A Helios plant: two shoots (main 0 with more nodes, tiller 1), one tube each, leaves, peduncles and ears."""
    def __init__(self, organs):
        self.organs = organs                         # getter name -> [object ids]

    def getAllShootIDs(self, pid):
        return [0, 1]

    def getShoot(self, pid, k):
        return {"rank": 0}

    def getShootNodeCount(self, pid, k):
        return 8 if k == 0 else 5

    def getShootInternodeVertices(self, pid, k):
        x = 0.0 if k == 0 else 0.5
        return [(x, 0, z) for z in np.linspace(0, 1, 5)]

    def getPlantInternodeObjectIDs(self, pid):
        return [101, 100]                            # not in shoot order: assigned by distance

    def __getattr__(self, name):
        if name.startswith("getPlant") and name.endswith("ObjectIDs"):
            return lambda pid: self.organs.get(name, [])
        raise AttributeError(name)


def tube(x):
    return [(x, 0, 0.0), (x + 0.01, 0, 0.5), (x, 0.01, 1.0)]


def tri(z, x=0.2, **data):
    return [(x, 0, z), (x + 0.1, 0, z), (x, 0.1, z + 0.05)], data


def plant():
    prims = {1: (tube(0.0), {}), 2: (tube(0.5), {}),
             3: tri(0.6), 4: tri(0.7), 5: tri(0.9, part="flag_leaf", instance=0),     # leaf objects; one re-tagged
             6: tri(1.0), 7: tri(1.1),                                               # peduncle, ear
             8: tri(0.0, part="crown_root", instance=0), 9: tri(2.0)}                # tagged Python part; stray
    objects = {100: [1], 101: [2], 10: [3], 11: [4], 12: [5], 20: [6], 30: [7]}
    pa = PA({"getPlantLeafObjectIDs": [10, 11, 12], "getPlantPeduncleObjectIDs": [20], "getPlantFruitObjectIDs": [30]})
    return Ctx(prims, objects), pa, 1


def test_organ_uuids_names_helios_organs_as_link_maps_them_and_tags_win():
    groups, count = vw.organ_uuids(plant(), {"organs": {"fruit": "inflorescence", "branch": "tiller"}, "axis": "stem"})
    assert groups[vw.MAIN] == [1] and groups["tiller"] == [2]            # the tube nearest the main shoot's line
    assert groups["leaf"] == [3, 4] and groups["flag_leaf"] == [5]       # the tag replaces Helios's leaf
    assert groups["inflorescence"] == [7] and groups["peduncle"] == [6]  # LINK organs: fruit -> inflorescence
    assert groups["crown_root"] == [8] and groups["unnamed"] == [9]
    # a re-tagged leaf counts as a flag leaf, not also as a leaf
    assert count["leaf"] == 2 and count["flag_leaf"] == 1 and count[vw.MAIN] == 1 and count["tiller"] == 1


def test_axis_not_helios_stem_keeps_the_card_name():
    """When the card's main axis is not Helios's stem (e.g. a pseudostem drawn by the build file), the main shoot's
    tube keeps the name LINK gives Helios's stem."""
    groups, _ = vw.organ_uuids(plant(), {"organs": {"stem": "stem"}, "axis": "pseudostem"})
    assert vw.MAIN not in groups and groups["stem"] == [1]


def test_colours_fixed_main_first_unnamed_grey():
    c = vw.colours_for({"leaf": [], "unnamed": [], vw.MAIN: [], "ear": []}, "stem")
    assert list(c) == [vw.MAIN, "ear", "leaf", "unnamed"]
    assert c[vw.MAIN] == vw.PALETTE[0] and c["unnamed"] == vw.OTHER
    assert vw.colours_for({"leaf": [], "ear": []}) == vw.colours_for({"ear": [], "leaf": []})   # order-free
    many = {f"o{k:02d}": [] for k in range(len(vw.PALETTE) + 2)}
    assert len(vw.colours_for(many)) == len(many)                        # past the palette, colours repeat


def test_legend_shares_are_of_surface_area():
    groups = {"ear": [1, 2, 3, 4], "leaf": [5]}
    area = {1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1, 5: 0.6}
    rows = vw.legend_rows(groups, {"ear": 1, "leaf": 1}, vw.colours_for(groups), lambda uu: sum(area[u] for u in uu))
    assert [(n, round(s, 2)) for n, _, _, s in rows] == [("ear", 0.4), ("leaf", 0.6)]
    rows = vw.legend_rows(groups, {}, vw.colours_for(groups))                # no area: share of primitives
    assert rows[0][3] == pytest.approx(0.8)


def test_draw_legend_crops_to_the_plant_and_lists_organs(tmp_path):
    from PIL import Image, ImageDraw
    f = tmp_path / "p.png"
    im = Image.new("RGB", (720, 1280), "white"); ImageDraw.Draw(im).rectangle([300, 800, 320, 1200], fill=(0, 0, 200))
    im.save(f)
    vw.draw_legend(f, [("leaf", (0.2, 0.6, 0.2), 3, 0.5), ("unnamed", vw.OTHER, 0, 0.1)], "plant 0")
    out = Image.open(f)
    assert out.width == 460 and out.height < 1280                       # cropped to the plant, padded to a minimum


# ---- naming and rebuilding plants ---------------------------------------------------------------------------------

def batch_lib(tmp_path):
    lib = tmp_path / "library/poaceae/x"
    (lib / "batches").mkdir(parents=True)
    rows = [{"j": j, "seed": 7000 + j, "group": "tall", "targets": {"h": 1.0 + j}, "card_rows": {}, "kept": j != 1,
             "measured": {"plant_height": 1.0 + j}} for j in range(3)]
    (lib / "batches/b02.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (lib / "batches/b02.yaml").write_text(yaml.safe_dump({"id": "b02", "plant_type": "tall", "design": {"age_days": 60},
                                                          "inputs": {"foundation": {"path": "f/foundation.py",
                                                                                    "sha256": "abc"}}}))
    lib_rows = [{**rows[j], "i": k, "batch": "b02", "batch_plant": j} for k, j in enumerate((0, 2))]
    (lib / "plants.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lib_rows))
    return lib


def test_plant_row_by_library_number_or_batch(tmp_path):
    lib = batch_lib(tmp_path)
    name, row, head = vw.plant_row(lib, "1")
    assert name == "1" and row["batch_plant"] == 2 and head["plant_type"] == "tall"
    name, row, head = vw.plant_row(lib, "b02:1")                        # a rejected plant, by its batch
    assert name == "b02:1" and row["kept"] is False and row["batch"] == "b02" and row["batch_plant"] == 1
    with pytest.raises(ValueError, match="0 to 1"):
        vw.plant_row(lib, "5")
    with pytest.raises(ValueError, match="no batch b09"):
        vw.plant_row(lib, "b09:0")
    with pytest.raises(ValueError, match="plants 0 to 2"):
        vw.plant_row(lib, "b02:3")
    assert vw.file_tag("7") == "007" and vw.file_tag("b02:1") == "b02_1"


def test_build_file_found_by_hash_among_round_copies(tmp_path):
    d = tmp_path / "sim/x"; (d / "rounds").mkdir(parents=True)
    (d / "foundation.py").write_text("LINK = {}\n# now\n")
    (d / "rounds/fix1.py").write_text("LINK = {}\n# fix 1\n")
    (d / "rounds/fix2.py").write_text("LINK = {}\n# fix 2\n")
    sha = vw.core.sha256(d / "rounds/fix1.py")
    assert vw.build_file_for(d, sha) == d / "rounds/fix1.py"
    assert vw.build_file_for(d, vw.core.sha256(d / "foundation.py")) == d / "foundation.py"
    assert vw.build_file_for(d, "unknown") == d / "foundation.py"       # the record check then decides


@pytest.mark.parametrize("on", ["1", "0"])
def test_organ_view_switch_for_a_comparison_arm(on):
    """AGML_ORGAN_VIEW=0 (a run's mcp_config.json) leaves `organs` out of library_view's description and refuses it;
    the close-ups (organ=) stay in both arms."""
    import os
    import subprocess
    code = ("import asyncio, json; from agml_agent import mcp_server as m; "
            "t = {x.name: x for x in asyncio.run(m.mcp.list_tools())}['library_view']; "
            "r = m.library_view('library/x', None, True, None, True); "
            "print(json.dumps({'doc': t.description, 'refused': isinstance(r, dict) and 'not available' in r.get('error', '')}))")
    env = {**os.environ, "AGML_ORGAN_VIEW": on, "PYTHONPATH": str(ROOT / "src")}
    env.pop("AGML_RUN_DIR", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    d = json.loads(out.stdout.strip().splitlines()[-1])
    assert ("organs: true" in d["doc"]) == (on == "1")
    assert "organ: a card organ id" in d["doc"] and "{organs}" not in d["doc"] and "{which}" not in d["doc"]
    assert d["refused"] == (on == "0")
