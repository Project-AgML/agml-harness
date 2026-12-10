import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/library"))
spec = importlib.util.spec_from_file_location("check_mod", ROOT / "sim/library/check.py")
ck = importlib.util.module_from_spec(spec); spec.loader.exec_module(ck)


def test_spread():
    assert ck.spread(50, 3) == [0, 24, 49] or ck.spread(50, 3) == [0, 25, 49]
    assert ck.spread(50, 1) == [0] and ck.spread(2, 5) == [0, 1] and ck.spread(0, 3) == []


class FakeBuild:
    """Rebuilds plant i as {"i": i, "h": i * 1.0}: what the code really makes."""
    def __init__(self): self.built = []
    def plants_from(self, man, fd, card): return [{"group": "all", "targets": {}, "card_rows": {}}] * man["sampling"]["n"]
    def plant_record(self, fd, link, p, i, seed, variant, age):
        self.built.append((i, seed)); return {"i": i, "h": i * 1.0}, None
    @staticmethod
    def differences(a, b): return [] if a == b else [f"{a} vs {b}"]


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(ck, "ROOT", tmp_path)
    monkeypatch.setattr(ck.core, "load_foundation", lambda d: None)
    (tmp_path / "memory/sim/sp").mkdir(parents=True)
    (tmp_path / "memory/sim/sp/link.yaml").write_text("variants: {v1: x}\n")
    (tmp_path / "card.yaml").write_text("identity: {}\n")
    return {"variant": "v1", "inputs": {"link": {"path": "memory/sim/sp/link.yaml"}, "card": {"path": "card.yaml"}},
            "sampling": {"n": 5, "seed": 2}, "build": {"age_days": 60}}


def test_rebuild_passes_when_plants_rebuild_the_same(tmp_path, monkeypatch):
    man = setup(tmp_path, monkeypatch); b = FakeBuild()
    stored = [{"i": i, "h": i * 1.0} for i in range(5)]
    assert ck.rebuild_errors(man, stored, ck.spread(5, 3), b) == []
    assert b.built == [(0, 2000), (2, 2002), (4, 2004)]   # plant seed = seed * 1000 + i, as build.py


def test_rebuild_catches_a_hand_edited_plant(tmp_path, monkeypatch):
    man = setup(tmp_path, monkeypatch)
    stored = [{"i": i, "h": i * 1.0} for i in range(5)]
    stored[4]["h"] = 99.0          # edited by hand, hashes rewritten to match: only a rebuild sees it
    err = ck.rebuild_errors(man, stored, ck.spread(5, 3), FakeBuild())
    assert len(err) == 1 and err[0].startswith("plant 4 does not rebuild")
