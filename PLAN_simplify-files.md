# Plan: fewer files, one name for each thing (branch `simplify-files`)

Status: **proposal for review**. Nothing below is built yet. This file is deleted when the branch is merged.

## Why
For one crop an agent writes ~9 files, and the same trait names must agree in 5 of them (run vocab, card,
`link.yaml`, `foundation.py`, the measured plants). Errors seen so far came from those joins:
- vocab ↔ card: trait names drifted (Claude, 10 Dec); most failing quotes were in the run's vocab files (Qwen4 run c);
- `link.yaml` ↔ `foundation.py`: both list traits and variants (Qwen4's six soybean variants lived in both);
- three brief files to read before starting.

Goal: the agent writes **the card, one build file, (Python geometry only for crops Helios lacks), its notes**.

## Changes

### 1. One fixed vocabulary
- `cards/vocab/` is the only vocabulary. Runs stop copying it to `memory/vocab/`; agents cannot write it (the file
  tools refuse it, like `library/`).
- A card may add a **`new_terms`** section: organs / traits / forms it needs that the vocab lacks, each in the vocab's
  own entry format (ontology id, definition, sources with quotes, `measure` for a trait). The validator accepts ids
  from the vocab or the card's own `new_terms`, and checks `new_terms` with the vocab rules and quote check.
- A person promotes accepted terms into `cards/vocab/` (a small script that moves the entries and records who and
  when). The vocab's content hash goes in each card check and library manifest, so a card says which vocab it used.
- Old runs keep their `memory/vocab/`; `--vocab` still works for them.

### 2. One build file per crop
- `foundation.py` gains a `LINK` dict at the top (card, foundation, build age, each card trait's status, parameter
  and measure): what `link.yaml` holds today, in the same file as the code that uses it. No second list of traits.
- `VARIANTS` goes: one library per crop, named by its folder (`v1`, `v1b`, ...). Function signatures keep `variant`
  so old foundations still import.
- **Old libraries still rebuild**: the builder reads `link.yaml` when a foundation has no `LINK` (every existing
  manifest records `link.yaml`). The manual references are not converted until they are rebuilt anyway.

### 3. Version names
- The build tool accepts only `v<n>` or `v<n><letter>` folders (already: only `library/<family>/<species>/<version>/`).

### 4. One brief file
- `TASK.md`, `CARD_FORMAT.md` and `FOUNDATION.md` become one `BRIEF.md`, about half as long, with the card and
  foundation examples inline.

### Later, separate reviews (not on this branch)
- **Widen the vocabulary once** from the Plant Ontology and Trait Ontology in the local KB (morphology: sizes, counts,
  angles; organs), with a geometric `measure` for each trait, partly by hand. Needed before the fixed vocab works
  for crops beyond wheat, soybean and banana.
- **Helios capability map** per Helios plant model (`cards/sim/helios/<model>.yaml`): card field → Helios parameter,
  how, status; built from the source and from a parameter sweep (deterministic, no LLM). Then most of `LINK` for a
  Helios crop comes from the map.

## Files touched
- `src/agml_agent/cards.py` (`new_terms`, vocab hash), `src/agml_agent/runs.py` (no `memory/vocab`, vocab not
  writable), `src/agml_agent/mcp_server.py` (`validate_card` default vocab), `scripts/mcp_run/launch_open.sh` and
  `launch.sh` (check with `cards/vocab` plus the card's `new_terms`)
- `sim/library/library_core.py`, `build.py`, `check.py`, `refresh.py`, `report.py`, `src/agml_agent/helios_tools.py`
  (`LINK` or `link.yaml`; version-name rule)
- `scripts/mcp_run/brief/BRIEF.md` (new), the three old brief files removed
- tests: `test_cards.py`, `test_runs.py`, `test_sim_library.py`, `test_refresh.py`, `test_check_rebuild.py`,
  `test_helios_tools.py`, plus new tests for `new_terms`, `LINK`, the `link.yaml` fallback and version names

## Order and review points
1. Vocab + `new_terms` + tests → review
2. `LINK` + fallback + version names + tests → review (check: every existing library under `library/` and in the
   runs still passes `check.py --rebuild 3`, or fails only as it does today)
3. `BRIEF.md` → review
4. Merge into `crop-cards`; a run on the new setup only after that, when you say.
