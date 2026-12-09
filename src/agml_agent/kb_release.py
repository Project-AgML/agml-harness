"""Knowledge-base releases: a content hash that names what is in a KB, taken when it is deployed or handed on (not at
every change). Decided 2026-12-09: the KB keeps growing during interactions (paper queries, new sources), and anyone
may grow their own; a release id says which KB a card was checked against or a library was built with.

    agml-agent-kb release [--note TEXT] [--by WHO]   hash the KB, record the release (about 1-2 min for 2 M sections)
    agml-agent-kb release --show                     the current release and whether the KB changed since

The id is "kb-" + the first 12 hex digits of the content hash: sha256 over the sorted sha256 of every section
(site, url, title, heading, kind, text as canonical JSON). It does not depend on the order sections were built, so a
KB grown with `papers add` and one rebuilt from the same downloads get the same id; two people with different KBs get
different ids. A release also records the source config (kb_sites.yaml, kb_paper_queries.yaml), the code commit and
the manifest counts, in kb/releases/<id>.json and under "release" in manifest.json.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from agml_agent import kb

CONFIG = Path(__file__).parent / "config"


def content_hash(root: Path) -> tuple[str, int]:
    """(sha256 hex, number of sections) of docs.jsonl.gz, independent of section order."""
    digests = []
    with gzip.open(kb.kb_dir(root) / "docs.jsonl.gz", "rt") as f:
        for line in f:
            x = json.loads(line)
            canon = json.dumps({k: x.get(k) for k in ("site", "url", "title", "heading", "kind", "text")},
                               ensure_ascii=False, sort_keys=True)
            digests.append(hashlib.sha256(canon.encode()).digest())
    digests.sort()
    h = hashlib.sha256()
    for d in digests:
        h.update(d)
    return h.hexdigest(), len(digests)


def config_hash() -> dict:
    """sha256 of each source config file (the paper queries file only if it exists)."""
    out = {}
    for name in ("kb_sites.yaml", "kb_paper_queries.yaml"):
        p = CONFIG / name
        if p.exists():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def git_state() -> dict:
    """The code's commit and whether the working tree has changes (None outside a git checkout)."""
    def run(*args):
        r = subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = run("rev-parse", "HEAD")
    return {"commit": commit, "dirty": bool(run("status", "--porcelain")) if commit else None}


def _docs_stamp(root: Path) -> dict:
    """Size and modification time of docs.jsonl.gz: a cheap sign the KB changed since a release."""
    st = (kb.kb_dir(root) / "docs.jsonl.gz").stat()
    return {"bytes": st.st_size, "mtime": int(st.st_mtime)}


def release(root: Path | None = None, note: str = "", by: str = "") -> dict:
    root = kb.kb_dir(root)
    digest, n = content_hash(root)
    mpath = root / "manifest.json"
    m = json.loads(mpath.read_text()) if mpath.exists() else {}
    rec = {"id": f"kb-{digest[:12]}", "content_sha256": digest, "sections": n,
           "released": datetime.now().isoformat(timespec="seconds"), "by": by, "note": note,
           "config_sha256": config_hash(), "code": git_state(), "docs": _docs_stamp(root),
           "built": m.get("built"), "updates": len(m.get("updates", [])),
           "sites": {k: v.get("sections") for k, v in m.get("sites", {}).items()}}
    (root / "releases").mkdir(exist_ok=True)
    (root / "releases" / f"{rec['id']}.json").write_text(json.dumps(rec, indent=2))
    m["release"] = {k: rec[k] for k in ("id", "content_sha256", "released", "docs")}
    mpath.write_text(json.dumps(m, indent=2))
    return rec


def current(root: Path | None = None) -> dict | None:
    """The KB's last release, with changed_since: true if docs.jsonl.gz differs from when it was released (a cheap
    check; `release` again to name the new state)."""
    root = kb.kb_dir(root)
    mpath = root / "manifest.json"
    r = (json.loads(mpath.read_text()) if mpath.exists() else {}).get("release")
    if not r:
        return None
    return {**r, "changed_since": _docs_stamp(root) != r.get("docs")}
