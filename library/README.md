# Crop libraries

Final crop libraries, one folder per version. Agent runs keep their own libraries in `runs/<id>/library/`, which is
not in git. An approved one is copied here as a new version.

| library | plants | stages | built by |
|---|---|---|---|
| [`poaceae/triticum_aestivum/v1`](poaceae/triticum_aestivum/v1/) (bread wheat) | 128 (68 semi-dwarf, 60 tall) | BBCH 1–9 | agent run 13, DeepSeek V4 Flash, Dec 2026 |

## A version

```
library/<family>/<species>/v<N>/
  manifest.yaml    inputs with sha256 (card, build file, library code), batches used, plants' hash
  plants.jsonl     one plant per line: seed, plant type, organ forms, trait targets and their card rows,
                   Helios settings, measured traits, and the same at every growth stage
  coverage.yaml    how much of each card range the plants cover, per plant type
  batches/         the batches the plants were kept from: the design, and every plant grown in them
```

Meshes and pictures are not stored. Every plant rebuilds from its record with Helios (`pyhelios3d`, version recorded
in each batch).

- **Inputs** are in git at the paths the manifest records:
  - the card: `cards/crops/`;
  - the builder's build file, plant types and Helios map: `cards/sim/<species>/`;
  - the library code: `sim/library/`.
- **Versions are never rewritten.** A changed card, build file or plant set becomes a new version. Versions saved
  from the viewer are kept in `runs/custom-<name>/` until they are approved.

```bash
uv run python sim/library/check.py library/poaceae/triticum_aestivum/v1                          # hashes, ranges, forms
sim/.venv-helios/bin/python sim/library/check.py --rebuild 3 library/poaceae/triticum_aestivum/v1  # rebuild and compare
```

v1's check ends in FAIL on two weak correlations among the tall plants (see the main README), and then skips
`--rebuild`.
