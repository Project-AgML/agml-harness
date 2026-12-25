"""
checklist.py: the reviewer's faults as one checklist per crop, for the builder, the reader and a person (25 Dec).

The reviewer files each fault under an organ of the card (or whole_plant) and an aspect (reviewer.ASPECTS); a fault
with the same organ and aspect as an open item is that item (reviewer.same_item), not a new one. The checklist is
derived from the reviewer's own log (logs/reviewer.jsonl) and the reader's verdicts (handoff/card_questions.jsonl):
nothing here is a second record that could drift from them. Each item: its id, organ and aspect, the latest words
for it, the round it was first named in, how many round reviews named it or found it still there, whether it is
open or fixed, and the reader's verdict (card, build, crop) once given.

    python -m agml_agent.checklist write RUN CROP     # handoff/checklist_<crop>.md, after each round review
    python -m agml_agent.checklist show RUN CROP      # the builder's table, as the launcher hands it over
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from agml_agent import reviewer

SHOWN_MAX = 25        # open items shown to the builder: those the reader found the build's first, then the longest open


def _names(entries: list[dict], crop: str) -> list[str]:
    return sorted({e.get("crop") for e in entries if e.get("crop")
                   and str(e.get("crop")).lower().startswith(crop.lower())})


def items(entries: list[dict], crop: str, verdicts: dict[int, dict] | None = None) -> list[dict]:
    """Every fault the reviewer named for the crop (names starting with crop), oldest first, as checklist items."""
    verdicts = verdicts or {}
    out: dict[int, dict] = {}
    for name in _names(entries, crop):
        mine = [e for e in entries if e.get("crop") == name]
        open_ids = {f["id"] for f in reviewer.open_faults(entries, name)}
        rounds = [e for e in mine if e.get("kind") == "round"]
        for k, e in enumerate(mine):
            for f in e.get("faults") or []:
                filed = reviewer._filed(f)
                out[f["id"]] = {"id": f["id"], "crop": name, "organ": filed.get("organ", "?"),
                                "aspect": filed.get("aspect", "?"), "part": f.get("part", ""),
                                "problem": f.get("problem", ""), "plant_type": f.get("plant_type"),
                                "first": e.get("kind"), "first_ts": e.get("ts")}
            for i, text in (e.get("reworded") or {}).items():
                if int(i) in out:
                    out[int(i)]["problem"] = text
        for i, it in out.items():
            if it["crop"] != name:
                continue
            it["rounds_open"] = sum(1 for e in rounds if i in (e.get("still_there") or [])
                                    or any(x["id"] == i for x in e.get("faults") or []))
            it["status"] = "open" if i in open_ids else "fixed"
            it["fixed_in"] = next((e.get("kind") + " " + str(e.get("ts", "")) for e in mine
                                   if i in (e.get("closed") or [])), None)
            v = verdicts.get(i)
            it["verdict"] = v.get("verdict") if v else None
    return sorted(out.values(), key=lambda it: it["id"])


def fixed_last_round(entries: list[dict], crop: str) -> list[int]:
    """Items found fixed since the round review before the latest one (trial reviews included)."""
    mine = [e for e in entries if e.get("crop") in set(_names(entries, crop))]
    rounds = [k for k, e in enumerate(mine) if e.get("kind") == "round"]
    since = rounds[-2] + 1 if len(rounds) >= 2 else 0
    return sorted({i for e in mine[since:] for i in e.get("closed") or []})


def _short(t: str, n: int = 200) -> str:
    t = " ".join(str(t or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


VERDICT_WORDS = {"build": "the build's to fix (the reader found the card does not cause it)",
                 "card": "the card was changed for it", "crop": "real plants look like this (reader, sourced)"}


def table(its: list[dict], fixed_now: list[int] | None = None, shown_max: int = SHOWN_MAX) -> str:
    """The builder's checklist: open items, those the reader found the build's first, then the longest open; the
    counts; what was fixed since the previous round."""
    open_ = [it for it in its if it["status"] == "open"]
    if not its:
        return ""
    order = sorted(open_, key=lambda it: (it.get("verdict") != "build", -it.get("rounds_open", 0), it["id"]))
    lines = [f"  The reviewer's checklist: {len(open_)} open, {len(its) - len(open_)} fixed so far."]
    for it in order[:shown_max]:
        v = f" [{VERDICT_WORDS[it['verdict']]}]" if it.get("verdict") in VERDICT_WORDS else ""
        lines.append(f"  [ ] {it['id']} {it['organ']} / {it['aspect']} (open {it.get('rounds_open', 0)} round "
                     f"reviews{', ' + it['plant_type'] if it.get('plant_type') else ''}): {_short(it['problem'])}{v}")
    if len(order) > shown_max:
        lines.append(f"  ... and {len(order) - shown_max} more open (handoff/checklist file)")
    by = {it["id"]: it for it in its}
    if fixed_now:
        lines.append("  [x] fixed since the previous round: " + "; ".join(
            f"{i} {by[i]['organ']} / {by[i]['aspect']}" if i in by else str(i) for i in fixed_now))
    return "\n".join(lines)


def markdown(its: list[dict], crop: str) -> str:
    """The whole checklist as a file (handoff/checklist_<crop>.md): every item, open and fixed."""
    rows = ["| | id | organ | aspect | rounds open | reader | what |", "|---|---|---|---|---|---|---|"]
    for it in sorted(its, key=lambda it: (it["status"] != "open", it["id"])):
        rows.append(f"| {'[ ]' if it['status'] == 'open' else '[x]'} | {it['id']} | {it['organ']} | {it['aspect']} | "
                    f"{it.get('rounds_open', 0)} | {it.get('verdict') or ''} | {_short(it['problem'], 300).replace('|', '/')} |")
    n_open = sum(it["status"] == "open" for it in its)
    return (f"# The reviewer's checklist: {crop}\n\n{n_open} open, {len(its) - n_open} fixed. Written by the launcher "
            f"from the reviewer's log and the reader's verdicts after each round review.\n\n" + "\n".join(rows) + "\n")


def _run_items(run: Path, crop: str) -> tuple[list[dict], list[dict]]:
    from agml_agent import runs
    entries = reviewer.read_log(run / reviewer.LOG)
    return entries, items(entries, crop, runs.fault_verdicts(run))


def show(run: Path, crop: str) -> str:
    entries, its = _run_items(run, crop)
    return table(its, fixed_last_round(entries, crop))


def write(run: Path, crop: str) -> Path:
    _, its = _run_items(run, crop)
    out = run / "handoff" / f"checklist_{re.sub(r'[^a-z0-9]+', '_', crop.lower()).strip('_')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown(its, crop))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("write", "show"))
    p.add_argument("run", type=Path)
    p.add_argument("crop")
    a = p.parse_args(argv)
    run = a.run if a.run.is_absolute() else reviewer._root() / a.run
    if a.cmd == "write":
        print(f"checklist: {write(run, a.crop).relative_to(run)}")
    else:
        print(show(run, a.crop))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
