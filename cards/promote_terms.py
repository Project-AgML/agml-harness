"""Promote a card's accepted new terms into the shared vocabulary (cards/vocab). Run by a person after review:

    uv run python cards/promote_terms.py CARD --by "name" [--only traits.leaf_length,organs.bract] [--vocab cards/vocab]

Each promoted entry is appended to its vocabulary file (comments and order kept) with `promoted_from` (the card) and
`promoted_by`/`promoted`. The card keeps its new_terms: an entry identical to the vocabulary's own is accepted by the
validator, so the card stays valid as it is. The vocabulary's hash changes; cards and libraries record which one they used.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agml_agent import cards  # noqa: E402


def promote(card_path: Path, vocab_dir: Path, by: str, only: set[str] | None = None, today: str | None = None) -> list[str]:
    card = yaml.safe_load(card_path.read_text())
    vocab = cards.load_vocab(vocab_dir)
    _, errs = cards.with_new_terms(vocab, card)
    if errs:
        raise SystemExit("the card's new_terms have problems; fix them first:\n  " + "\n  ".join(errs))
    done = []
    for kind in cards.NEW_TERM_KINDS:
        f = vocab_dir / f"{kind}.yaml"
        have = getattr(vocab, kind)
        add = {}
        for key, e in ((card.get("new_terms") or {}).get(kind) or {}).items():
            if (only is not None and f"{kind}.{key}" not in only) or key in have:
                continue
            add[key] = {**e, "promoted_from": card_path.as_posix(), "promoted_by": by,
                        "promoted": today or dt.date.today().isoformat()}
            done.append(f"{kind}.{key}")
        if add:
            text = f.read_text()
            body = yaml.safe_dump(add, sort_keys=False, allow_unicode=True, width=120)
            f.write_text(text.rstrip("\n") + "\n" + "".join("  " + ln + "\n" for ln in body.splitlines()))
    after = cards.load_vocab(vocab_dir)
    if cards.validate_vocab(after) and not cards.validate_vocab(vocab):
        raise SystemExit("the vocabulary no longer validates after promotion: " + "; ".join(cards.validate_vocab(after)))
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("card", type=Path)
    ap.add_argument("--by", required=True, help="who reviewed and promoted the terms")
    ap.add_argument("--only", help="comma-separated kind.id entries to promote (default: all new terms)")
    ap.add_argument("--vocab", type=Path, default=Path("cards/vocab"))
    a = ap.parse_args(argv)
    done = promote(a.card, a.vocab, a.by, set(a.only.split(",")) if a.only else None)
    print("promoted:", ", ".join(done) or "nothing", f"(vocab now {cards.vocab_hash(a.vocab)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
