"""A new run that starts at the builder's grow session, from an earlier run's checked reader and study work: the plant
types, the card and the Helios map are taken as they passed, so the run tests the builder (and the reviewer) alone.

    uv run python -m agml_agent.seed_run SRC_RUN NEW_RUN_ID "Triticum aestivum"
    uv run python -m agml_agent.seed_run SRC_RUN NEW_RUN_ID "Triticum aestivum" --sessions types,read   # study again
    RESUME=1 ... scripts/mcp_run/launch_open.sh NEW_RUN_ID "Triticum aestivum"     # starts at grow (or study)

Why (19 Dec): each full rerun re-decided the plant types (two, then four) and failed somewhere new; freezing what
already passed makes each run one experiment.

Copied from SRC_RUN: the card (cards/crops/...), memory/cards/<crop>/plant_types.yaml, memory/sim/<crop>/helios_map.yaml,
the types, read and study sessions' traces and checks (so RESUME=1 skips them) and the launcher's record of the Helios
model; logs/reader.md and logs/builder.md up to the end of the study session (nothing the builder did later). The
copied sessions' costs are kept as seeded_cost_usd and set to 0, so the new run's budget counts only its own sessions.
The MCP config is rewritten for the new run. Nothing from a grow or fix session is copied: no build file, no library,
no reviewer log. run.yaml says where the run was seeded from.

--sessions types,read (24 Dec) seeds the reader's work only: the builder studies Helios again (after a change to
Helios, here the wheat ear's awn_length), so no Helios map and no Helios model record are copied, and the logs end
with the read session. Every card file of the source is copied (run 5's card is named after the subspecies, with a
pointer file under the species' name).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import yaml

from agml_agent import runs

SESSIONS = ("types", "read", "study")
HEAD = re.compile(r"^## (\d{4}-\d{2}-\d{2}T\d{2}:\d{2})", re.M)


def slug(crop: str) -> str:
    return crop.lower().replace(" ", "_")


def study_end(src: Path, s: str, session: str = "study") -> float:
    """Unix time of a session's last event (the study's, by default)."""
    last = None
    for line in (src / "traces" / f"agent_1_{s}_{session}.jsonl").read_text().splitlines():
        if line.strip():
            last = json.loads(line).get("ts", last)
    if last is None:
        raise SystemExit(f"{src}: the {session} session has no events")
    return float(last)


def log_until(text: str, cutoff: float) -> str:
    """A markdown log cut to its entries headed (## YYYY-MM-DDTHH:MM, local time) no later than cutoff's minute."""
    import datetime as dt
    limit = dt.datetime.fromtimestamp(cutoff).strftime("%Y-%m-%dT%H:%M")
    marks = list(HEAD.finditer(text))
    if not marks:
        return text
    keep = text[:marks[0].start()]
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        if m.group(1) <= limit:
            keep += text[m.start():end]
    return keep


def zero_costs(lines: list[str], src_run: str) -> list[str]:
    """Result events with their cost kept as seeded_cost_usd and cost_usd 0 (the launcher sums cost_usd)."""
    out = []
    for line in lines:
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("type") == "result" and isinstance(e.get("usage"), dict):
            e["usage"]["seeded_cost_usd"] = e["usage"].get("cost_usd", 0)
            e["usage"]["cost_usd"] = 0
            e["seeded_from"] = src_run
        out.append(json.dumps(e))
    return out


def seed(src: Path, run_id: str, crop: str, root: Path = runs.ROOT, new=runs.new, sessions=SESSIONS) -> Path:
    s = slug(crop)
    src = src if src.is_absolute() else root / src
    sessions = tuple(sessions)
    if sessions not in (SESSIONS, SESSIONS[:2]):
        raise SystemExit(f"sessions: {','.join(SESSIONS)} or {','.join(SESSIONS[:2])}")
    study = "study" in sessions
    for k in sessions:
        f = src / "traces" / f"check_1_{s}_{k}.txt"
        if not f.is_file() or "PASS" not in f.read_text():
            raise SystemExit(f"{src}: the {k} session did not pass ({f.name}); nothing to seed from")
    end = study_end(src, s, sessions[-1])
    d = new(run_id, "fixed", [crop], agent="open model via agml_agent.agent_loop; MCP tools only",
            notes=f"seeded from {src.name}: " + ("plant types, card and Helios map frozen; starts at grow" if study
                                                  else "plant types and card frozen; starts at study"))
    for card in (src / "cards" / "crops").glob("*/*.yaml"):
        (d / card.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(card, d / card.relative_to(src))
    for rel in (f"memory/cards/{s}/plant_types.yaml",) + ((f"memory/sim/{s}/helios_map.yaml",
                                                           f"traces/helios_model_{s}.txt") if study else ()):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, d / rel)
    for k in sessions:
        for ext in (".prompt.txt", ".err"):
            f = src / "traces" / f"agent_1_{s}_{k}{ext}"
            if f.exists():
                shutil.copy2(f, d / "traces" / f.name)
        j = src / "traces" / f"agent_1_{s}_{k}.jsonl"
        (d / "traces" / j.name).write_text("\n".join(zero_costs(j.read_text().splitlines(), src.name)) + "\n")
        shutil.copy2(src / "traces" / f"check_1_{s}_{k}.txt", d / "traces" / f"check_1_{s}_{k}.txt")
    (d / "logs").mkdir(exist_ok=True)        # a new run has no logs/ until an agent writes one
    for who in ("reader", "builder"):
        f = src / "logs" / f"{who}.md"
        if f.exists():
            (d / "logs" / f.name).write_text(log_until(f.read_text(), end))
    cfg = (src / "traces" / "mcp_config.json").read_text().replace(str(src.resolve()), str(d.resolve()))
    (d / "traces" / "mcp_config.json").write_text(cfg)
    meta = yaml.safe_load((d / "run.yaml").read_text())
    meta["seeded_from"] = {"run": src.name, "sessions": list(sessions), "study_end" if study else "read_end": end,
                           "files": ["card", "plant_types.yaml"]
                           + (["helios_map.yaml", "helios_model record"] if study else [])
                           + [f"reader and builder logs up to the {sessions[-1]} session's end"]}
    (d / "run.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=120))
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("run_id")
    ap.add_argument("crop")
    ap.add_argument("--sessions", default=",".join(SESSIONS), help="types,read,study (default) or types,read")
    a = ap.parse_args()
    d = seed(a.src, a.run_id, a.crop, sessions=a.sessions.split(","))
    print(d)


if __name__ == "__main__":
    sys.exit(main())
