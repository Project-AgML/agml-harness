"""Refresh a library after its code changed in ways that should not change its plants (Helios environment).

    sim/.venv-helios/bin/python sim/library/refresh.py LIBRARY_DIR

A library's manifest records the hash of every input. When a shared input changes (e.g. foundation.py gains a v2
branch after v1 was built), the v1 library no longer checks, though its plants may be unchanged. This rebuilds
LIBRARY_DIR with its recorded link, variant, n, seed, age and builder name, from the inputs as they are now, and
keeps the result only if every plant record is the same as before (numbers to build.py's tolerance):

- same: the new manifest (current input hashes) and plants replace the old; renders are rebuilt in their cache.
- different, or the build fails: the old library and renders are put back unchanged; the differences are listed.

Exit 0 when refreshed, 1 otherwise. The manual reference libraries were refreshed this way by hand
(scripts/rebuild_after_layout_2026-12-09.sh).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

LIB = Path(__file__).resolve().parent
ROOT = LIB.parents[1]
sys.path.insert(0, str(LIB))


def records(lib: Path) -> list[dict]:
    return [json.loads(x) for x in (lib / "plants.jsonl").read_text().splitlines() if x.strip()]


def compare(old: list[dict], new: list[dict], differences) -> list[str]:
    if len(old) != len(new):
        return [f"{len(old)} plants before, {len(new)} now"]
    out = []
    for k, (a, b) in enumerate(zip(old, new)):
        d = differences(a, b)
        if d:
            out.append(f"plant {k}: {len(d)} differences, first: " + "; ".join(d[:3]))
    return out


def refresh(lib: Path, build_cmd=None, differences=None) -> tuple[bool, str]:
    """Returns (refreshed, message). build_cmd(argv) -> (returncode, output) and differences(a, b) are injectable
    for tests; by default the real builder runs."""
    lib = lib.resolve()
    man = yaml.safe_load((lib / "manifest.yaml").read_text())
    if differences is None:
        from build import differences                                   # the builder's own comparison
    if build_cmd is None:
        def build_cmd(argv):
            r = subprocess.run([sys.executable, str(LIB / "build.py"), *argv], capture_output=True, text=True, cwd=ROOT)
            return r.returncode, r.stdout + r.stderr
    import library_core as core
    link_dir = core.link_dir_of(man)
    cache = man.get("renders", {}).get("cache")
    cache = ROOT / cache if cache else None
    old_lib = lib.parent / f".{lib.name}.old"
    old_ren = cache.parent / f".{cache.name}.old" if cache else None
    if old_lib.exists() or (old_ren and old_ren.exists()):
        return False, f"{old_lib} (or the renders' .old) exists: an earlier refresh did not finish; look before removing it"
    nested = sorted(m.parent.relative_to(lib).as_posix() for m in lib.rglob("manifest.yaml") if m.parent != lib)
    if nested:
        return False, (f"{lib} holds other libraries ({', '.join(nested)}): a refresh replaces the whole folder, so it "
                       "would delete them; refresh each library in its own folder")
    before = records(lib)
    smp = man["sampling"]
    argv = ["build", str(link_dir), str(lib), "--variant", man["variant"], "--n", str(smp["n"]), "--seed", str(smp["seed"]),
            "--age", str(man["build"]["age_days"]), "--built-by", man.get("built_by") or "refresh"]
    shutil.move(lib, old_lib)
    if cache and cache.exists():
        shutil.move(cache, old_ren)
    argv += ["--renders", str(cache)] if cache else ["--no-render"]
    if old_ren and (old_ren / "timelapse.jsonl").exists():
        argv.append("--timelapse")

    def restore(why: str) -> tuple[bool, str]:
        shutil.rmtree(lib, ignore_errors=True)
        shutil.move(old_lib, lib)
        if old_ren and old_ren.exists():
            shutil.rmtree(cache, ignore_errors=True)
            shutil.move(old_ren, cache)
        return False, why + "\nThe library was left as it was."

    try:
        rc, log = build_cmd(argv)
    except BaseException as e:                                          # interrupted: put everything back
        return restore(f"build interrupted: {e!r}")
    if rc != 0 or not (lib / "manifest.yaml").exists():
        return restore(f"build failed (exit {rc}):\n{log[-3000:]}")
    diffs = compare(before, records(lib), differences)
    if diffs:
        return restore(f"the current code builds different plants ({len(diffs)} of {len(before)}), so this is not a "
                       "refresh: build a new version instead.\n" + "\n".join(diffs[:10]))
    shutil.rmtree(old_lib)
    if old_ren and old_ren.exists():
        shutil.rmtree(old_ren)
    return True, f"refreshed {lib.relative_to(ROOT)}: all {len(before)} plants the same; the manifest records the current inputs"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ok, msg = refresh(Path(sys.argv[1]))
    print(msg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
