"""Crops Helios has: the plant is built from Helios's model, Python geometry only for small parts (17 Dec evening run
drew the whole wheat plant in Python: Helios share 0%)."""
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "library"))
import build as bld  # noqa: E402


class Ctx:
    def __init__(self, areas):
        self.areas = areas            # {uuid: area}

    def getAllUUIDs(self):
        return list(self.areas)

    def sumPrimitiveSurfaceArea(self, uu):
        return sum(self.areas[u] for u in uu)


class PA:
    def __init__(self, plant):
        self.plant = plant

    def getAllPlantUUIDs(self, pid):
        return self.plant


def _fd(tmp_path, src, map_model=None, lock=None):
    run = tmp_path / "run"
    d = run / "memory" / "sim" / "triticum_aestivum"
    d.mkdir(parents=True)
    (d / "foundation.py").write_text(src)
    if map_model is not None:
        (d / "helios_map.yaml").write_text(f"helios_model: {map_model}\n")
    if lock is not None:
        (run / "traces").mkdir()
        (run / "traces" / "helios_model_triticum_aestivum.txt").write_text(lock + "\n")
    return types.SimpleNamespace(__file__=str(d / "foundation.py"))


HELIOS_SRC = 'pa.loadPlantModelFromLibrary("wheat")\n'


def test_share_is_the_helios_plants_part_of_the_surface():
    built = (Ctx({1: 3.0, 2: 1.0}), PA([1]), 0)
    assert bld.helios_share(built) == 0.75
    assert bld.helios_share((Ctx({1: 1.0}), PA([]), None)) == 0.0     # no Helios plant at all


def test_the_model_comes_from_the_launchers_record_before_the_map(tmp_path):
    fd = _fd(tmp_path, HELIOS_SRC, map_model="none", lock="wheat")
    assert bld.helios_model_for(fd) == "wheat"          # the builder editing its map to none changes nothing


def test_the_map_is_read_when_there_is_no_record(tmp_path):
    assert bld.helios_model_for(_fd(tmp_path / "a", HELIOS_SRC, map_model="wheat")) == "wheat"
    assert bld.helios_model_for(_fd(tmp_path / "b", HELIOS_SRC, map_model="none")) is None
    assert bld.helios_model_for(_fd(tmp_path / "c", HELIOS_SRC)) is None   # hand-made builds: no rule


def test_a_whole_plant_in_python_is_stopped(tmp_path):
    fd = _fd(tmp_path, "ctx.addTriangle(...)\n", lock="wheat")
    why = bld.helios_rule(fd, 0.0, "wheat")
    assert why and "does not load a Helios plant model" in why and "0%" in why


def test_helios_with_a_python_organ_passes_and_mostly_python_does_not(tmp_path):
    fd = _fd(tmp_path, HELIOS_SRC, lock="wheat")
    assert bld.helios_rule(fd, 0.76, "wheat") is None          # Helios plant, Python ear (~24%)
    assert bld.helios_rule(fd, 0.30, "wheat")                  # 16 Dec: Python sheaths and ear over Helios
    assert bld.helios_rule(fd, 0.69, "wheat")                  # 18 Dec night: Python sheaths over every stem
    assert bld.helios_rule(fd, 0.0, None) is None              # Helios has no model of the crop: any build


def test_plant_record_stops_on_the_first_plant(tmp_path, monkeypatch):
    fd = _fd(tmp_path, "python only\n", lock="wheat")
    fd.HEIGHT_KNOB = {"parameter": "k", "trials": (0.1, 0.2), "range": (0.0, 1.0)}
    fd.prepare = lambda s, *a: s
    fd.settings = lambda t, v: {}
    fd.height_target = lambda t, v: 1.0
    fd.build = lambda s, k, *a: (Ctx({1: 1.0}), PA([]), None)
    fd.height = lambda *a: 1.0
    fd.measure = lambda *a: ({}, {})
    with pytest.raises(SystemExit) as e:
        bld.plant_record(fd, {}, {"group": "g", "targets": {}, "card_rows": {}}, 0, 1, "g", 30)
    assert "Helios has a model of this crop" in str(e.value)
