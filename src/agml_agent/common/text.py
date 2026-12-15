"""Whole-token text matching shared by search_agml (datasets) and
search_models (external models): flatten a JSON-like record into one blob,
split it into lowercase alphanumeric tokens, AND the query's tokens over it."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> set[str]:
    """Splits on any non-alphanumeric run — critically including `_`, which
    regex \\b does NOT treat as a word boundary (underscore is a \\w char),
    so dataset names like "citrus_fruit_leaf_disease_classification" never
    matched a \\bcitrus\\b-style check even though "citrus" is clearly one
    of its real words. This is why an earlier version of this function
    matched nothing for "citrus disease" despite real matches existing."""
    return set(_TOKEN_RE.findall(text.lower()))


def flatten_to_text(value) -> str:
    """Recursively stringifies any JSON-like value into one text blob —
    covers every metadata field a dataset has (name, classes, crop_types,
    tasks, location, sensor_modality, citation/bibtex, everything), not a
    hand-picked subset that has to be extended every time a new kind of
    query reveals a field we forgot to include."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(flatten_to_text(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(flatten_to_text(v) for v in value)
    return str(value)
