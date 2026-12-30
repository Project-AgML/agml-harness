"""The export's grouping by organ and texture, with a stand-in for the Helios context (no Helios here)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helios"))
import export_plant as ex  # noqa: E402
import glb  # noqa: E402


class Ctx:
    """Primitives 10 (patch, leaf, outline texture), 11 (triangle, stem), 12 (tagged triangle), 13 (a lone edge)."""

    def __init__(self, png):
        self.tex = {10: f"mask:{png}", 11: "", 12: "", 13: ""}
        self.verts = {10: [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], 11: [[0, 0, 0], [0, 0, 1], [1, 0, 1]],
                      12: [[0, 0, 2], [0, 0, 3], [1, 0, 3]], 13: [[0, 0, 0], [0, 0, 1]]}

    def getAllUUIDs(self): return [10, 11, 12, 13]

    def getPrimitiveVertices(self, uu):
        n = [3 * len(self.verts[u]) for u in uu]
        return np.array(sum((sum(self.verts[u], []) for u in uu), []), np.float32), np.cumsum([0, *n]).astype(np.uint32)

    def getPrimitiveColor(self, uu): return np.full((len(uu), 3), 0.5, np.float32)

    def resolveMaterialTextures(self, uu, colors): return [self.tex[u] for u in uu]

    def getPrimitiveTextureUV(self, uu):
        return np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32), np.array([0, 8, 8, 8, 8], np.uint32)

    def doesPrimitiveDataExist(self, u, label): return u == 12 and label == "spike_part"

    def getPrimitiveData(self, u, label, kind): return "floret"

    def getObjectPrimitiveUUIDs(self, obj): return [obj]


class Plant:
    def getPlantInternodeObjectIDs(self, pid): return [11, 12]

    def __getattr__(self, name):
        if not name.startswith("getPlant"):
            raise AttributeError(name)
        return lambda pid: [10] if "Leaf" in name else []


def test_groups_by_organ_and_texture(tmp_path):
    png = tmp_path / "leaf.png"
    Image.new("RGBA", (2, 2), (0, 200, 0, 255)).save(png)
    groups, notes = ex.mesh_groups((Ctx(png), Plant(), 0), {"organs": {"leaf": "leaf_lamina"}})
    got = {g["organ"]: g for g in groups}
    assert set(got) == {"leaf_lamina", "stem", "floret"}          # the tag wins over Helios's internode
    assert got["leaf_lamina"]["mask"] and got["leaf_lamina"]["texture"] == png and len(got["leaf_lamina"]["uv"]) == 4
    assert got["floret"]["vertices"].tolist() == [[0, 0, 2], [0, 0, 3], [1, 0, 3]]
    assert notes == {"primitives": 4, "skipped": 1, "textures_not_found": []}
    glb.write(tmp_path / "p.glb", groups)


def test_a_missing_texture_is_reported_and_the_part_still_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "texture_file", lambda name: None)
    groups, notes = ex.mesh_groups((Ctx("gone.png"), Plant(), 0), {})
    assert notes["textures_not_found"] == ["gone.png"] and all(g["texture"] is None for g in groups)
