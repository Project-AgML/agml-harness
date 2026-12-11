"""Step 2 of the simplification: LINK in foundation.py (link.yaml kept for old libraries), version names, the
latest-version check, and the frozen layers a library records (vocab, KB)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/library"))
import library_core as core  # noqa: E402

spec = importlib.util.spec_from_file_location("check_mod2", ROOT / "sim/library/check.py")
ck = importlib.util.module_from_spec(spec); spec.loader.exec_module(ck)

FOUNDATION = '''"""A crop's build file."""
import numpy as np

LINK = {
    "card": "cards/crops/x/a_b.yaml",
    "foundation": "helios:soybean",
    "build_age_days": 150,
    "traits": {"plant_height": {"status": "parameter", "parameter": "internode_length_max"}},
}

def build(s, knob, age, seed, variant=None):
    return None
'''


def test_link_is_read_from_foundation_without_importing_it(tmp_path):
    (tmp_path / "foundation.py").write_text(FOUNDATION.replace("import numpy as np", "import not_installed_module"))
    link = core.read_link(tmp_path)
    assert link["card"] == "cards/crops/x/a_b.yaml" and link["code"] == "foundation.py"
    assert link["traits"]["plant_height"]["status"] == "parameter"


def test_link_yaml_still_wins_for_old_folders(tmp_path):
    (tmp_path / "foundation.py").write_text(FOUNDATION)
    (tmp_path / "link.yaml").write_text("card: old.yaml\ncode: foundation.py\nvariants: {v1: x}\n")
    assert core.read_link(tmp_path)["card"] == "old.yaml"


@pytest.mark.parametrize("bad, msg", [
    ('LINK = {"card": "c", "variants": {"v1": "x"}}\n', "one library per crop"),
    ('LINK = dict(card="c")\n', "plain literal"),
    ('X = 1\n', "no LINK"),
])
def test_bad_links_are_refused(tmp_path, bad, msg):
    (tmp_path / "foundation.py").write_text(bad)
    with pytest.raises(ValueError, match=msg):
        core.read_link(tmp_path)


def test_link_files_without_link_yaml(tmp_path, monkeypatch):
    d = tmp_path / "cards/sim/a_b"; d.mkdir(parents=True)
    (d / "foundation.py").write_text(FOUNDATION)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "__file__", str(tmp_path / "sim/library/library_core.py"))
    files = core.link_files(d)
    assert "link" not in files and files["foundation"] == "cards/sim/a_b/foundation.py"
    assert files["card"] == "cards/crops/x/a_b.yaml"
    assert core.link_dir_of({"inputs": {"foundation": {"path": files["foundation"]}}}, tmp_path) == d
    assert core.link_dir_of({"inputs": {"link": {"path": "old/link.yaml"}, "foundation": {"path": "x/f.py"}}}, tmp_path) \
        == tmp_path / "old"


def test_version_names_and_order():
    assert all(core.VERSION.match(v) for v in ("v1", "v2", "v1b", "v10"))
    assert not any(core.VERSION.match(v) for v in ("v1_python", "final", "v1bb", "V1", "v"))
    assert sorted(["v2", "v1c", "v1", "v10", "v1b"], key=core.version_key) == ["v1", "v1b", "v1c", "v2", "v10"]


def test_check_judges_only_the_latest_version(tmp_path):
    libs = [tmp_path / "musaceae/musa_acuminata" / v for v in ("v1", "v1c", "v1b")] + [tmp_path / "fabaceae/glycine_max/v1"]
    keep, old = ck.latest_only(libs)
    assert [p.name for p in keep] == ["v1", "v1c"] and sorted(p.name for p in old) == ["v1", "v1b"]
    assert all("glycine" in str(p) or p.name == "v1c" for p in keep)


def test_provenance_inside_a_run_comes_from_run_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    run = tmp_path / "runs/r1"; (run / "cards/crops/x").mkdir(parents=True)
    (run / "run.yaml").write_text(yaml.safe_dump({"vocab": {"fixed": True, "hash": "abc"}, "kb": {"docs": {"sha256": "k"}}}))
    card = run / "cards/crops/x/a_b.yaml"; card.write_text("identity: {}\n")
    p = core.provenance(card)
    assert p == {"run": "runs/r1", "vocab": {"fixed": True, "hash": "abc"}, "kb": {"docs": {"sha256": "k"}}}


def test_provenance_outside_a_run_hashes_cards_vocab(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    v = tmp_path / "cards/vocab"; v.mkdir(parents=True)
    for n in ("organs", "traits", "forms", "stages"):
        (v / f"{n}.yaml").write_text(f"{n}: {{}}\n")
    (tmp_path / "kb").mkdir(); (tmp_path / "kb/manifest.json").write_text('{"built": "2026-12-09"}')
    p = core.provenance(tmp_path / "cards/crops/x/a_b.yaml")
    from agml_agent.cards import vocab_hash
    assert p["vocab"]["hash"] == vocab_hash(v) and p["kb"]["built"] == "2026-12-09" and p["run"] is None


def test_library_dir_needs_a_version_name():
    from agml_agent import helios_tools as ht
    assert ht._library_dir_error("library/fabaceae/glycine_max/v1b") is None
    assert "v<number>" in ht._library_dir_error("library/fabaceae/glycine_max/v1_python")


def test_build_argv_without_variant():
    from agml_agent import helios_tools as ht
    argv = ht._build_argv("L", "library/a/b/v1", None, 5, 1, None, "agent", False)
    assert "--variant" not in argv and argv[-1] == "--no-render"
