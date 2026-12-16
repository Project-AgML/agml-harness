"""Close-ups framed on one card organ (library_view organ=...): the points of the organ and the camera framing."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/library"))
spec = importlib.util.spec_from_file_location("build_mod_ov", ROOT / "sim/library/build.py")
bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)


class Ctx:
    """The few Context calls organ_cloud uses: primitives with vertices and string/int data."""
    def __init__(self, prims):
        self.prims = prims            # uuid -> (vertices, {data})

    def getAllUUIDs(self):
        return list(self.prims)

    def doesPrimitiveDataExist(self, u, k):
        return k in self.prims[u][1]

    def getPrimitiveData(self, u, k, t):
        return self.prims[u][1][k]

    def getPrimitiveVertices(self, uuids):
        return [c for u in uuids for v in self.prims[u][0] for c in v], None


def tri(z, x=0.0, tag=None):
    return ([(x, 0, z), (x + 0.1, 0, z), (x, 0.1, z + 0.05)], {"part": tag} if tag else {})


def test_organ_cloud_reads_tags_and_ignores_other_organs():
    ctx = Ctx({1: tri(1.0, tag="berry_fruit"), 2: tri(1.2, tag="berry_fruit"), 3: tri(2.0, tag="leaf"), 4: tri(0.5)})
    pts = bd.organ_cloud((ctx, None, None), {}, "berry_fruit")
    assert pts.shape == (6, 3) and pts[:, 2].min() == 1.0 and pts[:, 2].max() == pytest.approx(1.25)
    assert bd.organ_cloud((ctx, None, None), {}, "corm") is None


def test_organ_cloud_tags_win_over_a_helios_plant(monkeypatch):
    """A Helios plant with tagged geometry (banana, 11 Dec): the tagged organ is framed, not the plant's own organs."""
    ctx = Ctx({1: tri(1.4, x=0.6, tag="berry_fruit")})
    monkeypatch.setattr(bd, "organ_points", lambda built: ({"fruit": [np.zeros((3, 3))]}, bd.tagged_points(built[0]),
                                                            None, None))
    pts = bd.organ_cloud((ctx, object(), 0), {"organs": {"fruit": "berry_fruit"}}, "berry_fruit")
    assert pts[:, 0].min() == pytest.approx(0.6)                       # the tagged fingers, not the Helios fruit at 0


def test_organ_cloud_falls_back_to_mapped_helios_organs(monkeypatch):
    ctx = Ctx({})
    monkeypatch.setattr(bd, "organ_points", lambda built: ({"fruit": [np.ones((3, 3))], "leaf": [np.zeros((3, 3))]},
                                                            {}, None, None))
    pts = bd.organ_cloud((ctx, object(), 0), {"organs": {"fruit": "spike_inflorescence"}}, "spike_inflorescence")
    assert pts.shape == (3, 3) and (pts == 1).all()


def test_close_up_frames_the_organ():
    pts = np.array([[0.5, 0.0, 1.0], [0.7, 0.1, 1.6]])                 # a 0.6 m tall bunch
    look, dist = bd.organ_close_up(pts)
    assert look == pytest.approx([0.6, 0.05, 1.3]) and dist == pytest.approx(2.4 * 0.6)
    assert bd.organ_close_up(np.array([[0, 0, 0], [0.01, 0, 0]]))[1] == 0.12   # a tiny organ: not inside it


def test_structure_reads_tags_on_a_helios_plant(monkeypatch):
    """Banana, 11 Dec: real geometry tagged, plus an almost empty Helios plant. The tagged organs are recorded (not
    hidden), the tagged pseudostem is the axis, and the dummy Helios leaves are replaced by the tagged ones."""
    stem = [(0.15 * np.cos(a), 0.15 * np.sin(a), z) for z in np.linspace(0, 3, 12) for a in np.linspace(0, 6.2, 8)]
    prims = {1: (stem, {"part": "pseudostem"}),
             2: ([(0.6, 0, 2.3), (0.7, 0, 2.3), (0.65, 0.05, 1.6)], {"part": "berry_fruit"}),
             3: ([(0.1, 0, 2.8), (1.5, 0, 3.4), (1.4, 0.1, 3.4)], {"part": "leaf"})}
    dummy = {"stem": [np.array([[0, 0, 0], [0, 0, 1.9]], float)], "leaf": [np.zeros((3, 3)) + [0, 0, 1.0]]}
    monkeypatch.setattr(bd, "organ_points", lambda built: (dummy, bd.tagged_points(built[0]), dummy["stem"][0],
                                                            np.array([0.01, 0.01])))
    rec = bd.structure((Ctx(prims), object(), 0), {"organs": {"pseudostem": "pseudostem"}, "axis": "pseudostem"})
    assert rec["axis"] == "pseudostem" and {"pseudostem", "berry_fruit", "leaf", "stem"} <= set(rec["organs"])
    assert rec["organs"]["leaf"]["top_z"] == pytest.approx(3.4)          # the tagged leaf, not the dummy's at 1.0
    assert rec["tagged"] == ["berry_fruit", "leaf", "pseudostem"]
