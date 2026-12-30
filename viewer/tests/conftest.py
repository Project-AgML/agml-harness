import sqlite3

import pytest

PAGE = "https://ipm.example.edu/wheat-rust"
PAPER = "https://doi.org/10.1000/xyz"


@pytest.fixture
def kb_root(tmp_path):
    """A two-page knowledge base with the real table layout (agml_agent.kb)."""
    root = tmp_path / "kb"
    root.mkdir()
    con = sqlite3.connect(root / "kb.sqlite")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(title, heading, text, site UNINDEXED, url UNINDEXED, "
                "kind UNINDEXED, tokenize='porter unicode61')")
    con.executemany("INSERT INTO docs (title, heading, text, site, url, kind) VALUES (?,?,?,?,?,?)", [
        ("Wheat rust", "Symptoms", "Orange  pustules\nform on LEAVES.", "Example IPM", PAGE, "symptom"),
        ("Wheat rust", "Management", "Use resistant varieties.", "Example IPM", PAGE, "management"),
        ("Grain number", "Results", "| line | grains |\n| A | 42 |", "Papers", PAPER, "other")])
    con.commit()
    con.close()
    return root


@pytest.fixture
def repo(tmp_path):
    """A stand-in repository root with one render in sim/out/ and one image outside it."""
    (tmp_path / "sim/out").mkdir(parents=True)
    (tmp_path / "sim/out/plant.png").write_bytes(b"png")
    (tmp_path / "sim/out/notes.txt").write_text("x")
    (tmp_path / "secret.png").write_bytes(b"png")
    return tmp_path
