"""report.py reads libraries grown in batches (plant types, no variant; no seconds per plant)."""
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("matplotlib")
LIB = Path(__file__).resolve().parents[1] / "sim" / "library"
sys.path.insert(0, str(LIB))
import report  # noqa: E402


def test_a_library_grown_in_batches_is_named_by_its_folder(tmp_path):
    d = tmp_path / "triticum_aestivum"
    d.mkdir()
    (d / "plants.jsonl").write_text('{"i": 0, "group": "tall", "measured": {"plant_height": 1.2}}\n')
    (d / "manifest.yaml").write_text(yaml.safe_dump({
        "library": str(d), "kind": "batches", "inputs": {"card": {"path": "missing.yaml"}},
        "plants": {"file": "plants.jsonl", "count": 1, "sha256": "ab" * 32},
        "renders": {"stored": False, "cache": str(tmp_path / "renders")}}))
    run = report.load_run(d)
    assert run["name"] == "triticum_aestivum" and len(run["lib"]) == 1
    out = tmp_path / "out"
    out.mkdir()
    run["v"] = 1
    p = report.coverage_md(out, [], [run], {"traits": {}})
    assert "1 plants" in p.read_text() and "s per plant" not in p.read_text()
