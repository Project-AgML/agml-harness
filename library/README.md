# Crop libraries

Crop libraries are versioned like the crop cards, because the project needs every result to be reproducible.
A library is generated, so what gets recorded is the recipe and the per-plant data. Meshes and images are not stored.

```
library/<set>/<family>/<species>/<version>/
  manifest.yaml   inputs with sha256 (card, simulation link, foundation code, prototypes, shared code, builder),
                  software versions, git commit, sampling design and seed, growth stage, plants' hash
  plants.jsonl    per plant: seed, group, trait targets, card rows, Helios settings, height calibration,
                  measured traits (keyed by card trait id), extra measurements
```

- `reference/`: built by hand (Claude, 2026-12-08). It is used to score the Helios agent, the same way the reference
  cards score the botanist.
- Versions are append-only. If a card, link or foundation code changes, build a new version; never rewrite an old one.
- Inputs:
  - cards: `cards/<set>/crops/`
  - simulation links and foundation code: `cards/<set>/sim/<species>/`
  - shared organ code: `cards/<set>/sim/prototypes/`
  - the builder and shared code: `sim/library/`
- Renders are cached in `sim/out/library/` (not in git). They can differ by GPU and driver, so they are not part of
  the record.

```
uv run python sim/library/check.py library/                        # hashes, re-sampled targets, settable traits measured
sim/.venv-helios/bin/python sim/library/build.py rebuild <library>  # rebuild from the manifest and compare
sim/.venv-helios/bin/python sim/library/build.py build <link dir> <library> --variant v2 --timelapse
uv run python sim/library/report.py <out dir> <library> [<library> ...]
```
