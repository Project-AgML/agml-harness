# agml-harness

Agents that turn agricultural knowledge into 3D crop libraries for synthetic training data.

A **reader** agent writes a sourced crop card from a local knowledge base. A **builder** agent grows plants that fit
the card in [Helios](https://github.com/PlantSimulationLab/Helios). A **reviewer** agent judges whether they look like
the crop. The result is a crop library: many varied plants, each one rebuildable from its record.

## Crop library v1: bread wheat

![Wheat library v1](library/poaceae/triticum_aestivum/v1/wheat_v1.png)

[`library/poaceae/triticum_aestivum/v1/`](library/poaceae/triticum_aestivum/v1/), built by agent run 13 (DeepSeek
V4 Flash) on 28–29 Dec 2026:

- **128 plants** in two plant types: 68 semi-dwarf and 60 tall.
- **Every plant at each growth stage, BBCH 1–9.** It is the same plant at every stage.
- **Organ forms from the card:**
  - awns: awned, scurred or awnless;
  - ear colour, shape, density and wax;
  - flag leaf angle and wax.
- **12 measured traits per plant**, among them plant height, tillers, flag leaf size, ear length, spikelets and grain
  number. Each is checked against the card's sourced ranges.
- **Built from:**
  - the card: [`cards/crops/poaceae/triticum_aestivum.yaml`](cards/crops/poaceae/triticum_aestivum.yaml);
  - the builder's code: [`cards/sim/triticum_aestivum/`](cards/sim/triticum_aestivum/) (build file, plant types,
    Helios map);
  - the library code: [`sim/library/`](sim/library/).

  `manifest.yaml` records the sha256 of each of these.
- **Known gap:** among the tall plants, height correlates with ear length (r 0.20) and grain number (r 0.18). The
  card gives 0.46 and 0.52. The sign is right but the correlation is too weak, so `check.py` reports these two. The
  reviewer still ranked this round best on how the plants look.

```bash
uv run python sim/library/check.py library/poaceae/triticum_aestivum/v1                          # hashes, ranges, forms
sim/.venv-helios/bin/python sim/library/check.py --rebuild 3 library/poaceae/triticum_aestivum/v1  # rebuild 3 plants and compare
```

The check ends in FAIL because of the two correlations, and then skips `--rebuild`. Rebuilding plants from these
files was checked separately: 2 plants rebuilt at every stage, and both match their records.

More in [`library/README.md`](library/README.md) (layout, versioning) and [`cards/README.md`](cards/README.md)
(card format, vocabulary).

## Setup

```bash
uv sync                                                   # the harness
python3 -m venv sim/.venv-helios && sim/.venv-helios/bin/pip install pyhelios3d==0.1.44 numpy pyyaml   # Helios
```

The knowledge base (`kb/`) is built locally and not redistributed (`uv run agml-agent-kb --kb kb crawl`, then
`build`).

## Viewer

Look at a library in 3D, at any growth stage. You can change plants by conversation and save the changes as a new
library version. The original is never changed.

```bash
cd viewer && uv run agml-viewer          # http://127.0.0.1:8504
viewer/helios/connect.sh                 # once: lets Claude Code drive the viewer
```

See [`viewer/README.md`](viewer/README.md).

## Agent runs

```bash
OPEN_BASE_URL=https://api.deepseek.com OPEN_AGENT_KEY=... OPEN_MODEL=deepseek-flash \
  scripts/mcp_run/launch_open.sh RUN_ID "Triticum aestivum"        # any OpenAI-compatible model
```

`STAGES=1-9` grows each plant through BBCH 1–9. The settings are listed at the top of the script.

A run writes the card, the library, each agent's log and full traces to `runs/RUN_ID/`. That folder is not in git.
The brief the agents follow is in [`scripts/mcp_run/brief/`](scripts/mcp_run/brief/).

## Grounding tools (MCP)

- **`retrieve`:** text about a disease, pest or species from EPPO, GBIF, UC IPM, Bugwood and USDA.
- **`search_agml`:** search the AgML dataset catalogue.

```bash
claude mcp add agml-agent -s user -- uvx --from git+https://github.com/Project-AgML/agml-harness agml-agent-mcp
```

`EPPO_API_KEY` in `.env` turns on the EPPO source.

## Benchmarking

`uv sync --extra bench && uv run agml-agent-bench --model MODEL --data-dir DATA --judge` scores the harness with
agbench, unchanged. agbench is private and needs GitHub SSH access. Only external-database tools are allowed, so no
labels leak.

## Layout

| folder | what |
|---|---|
| `library/` | final crop libraries, versioned |
| `cards/` | crop cards, vocabularies, the builder code each library was built from |
| `sim/library/` | growing, measuring and checking plants in Helios |
| `src/agml_agent/` | MCP server, agent loop, knowledge base, tools |
| `scripts/mcp_run/` | run launchers and the agents' brief |
| `viewer/` | 3D viewer and workshop |
| `tests/` | `uv run pytest` |

## License

Apache 2.0
