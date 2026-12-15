# agml-agent

Agentic toolkit for agricultural ML grounding and dataset discovery, exposed via MCP.

- **`retrieve`** — live grounding text/images for a disease, pest, species, or quality class, from external sources (EPPO, GBIF, UC IPM/APS, Bugwood, USDA).
- **`search_agml`** — search or look up datasets in the AgML catalog, including class labels, licenses, and model benchmark results.
- **`search_models`** — find external open-weight agricultural models (the AgML website's [Models](https://project-agml.github.io/models) page) by task, crop, or dataset. **These are not benchmarked by AgML**: every result is flagged `agml_benchmarked: false` with source-reported, unverified metrics.

## Install

```bash
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-mcp
```

**Before adding this to an MCP client, warm the cache once:**

```bash
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-search "coffee rust"
```

The `agml` package pulls in a heavy dependency tree (opencv, pandas, matplotlib, scipy, etc.) with no lighter option available — first install can take several minutes. MCP clients enforce a short connection timeout (Claude Code: 30s) and will report a failed/timed-out connection on a cold cache, even though the install would succeed given more time. Running the command above once, directly in a terminal, downloads everything and prints real search results when done — a clear success signal, unlike running `agml-agent-mcp` directly (which, once started, silently waits forever for MCP protocol input that a bare terminal never sends — expected behavior for a server, but useless for confirming the pre-warm actually worked).

## Usage

### MCP clients (Claude Code, Claude Desktop, Cursor, etc.)

Claude Code (`-s user` makes it available in every project, not just the current one):

```bash
claude mcp add agml-agent -s user -- uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-mcp
```

Claude Desktop / any other MCP-compatible client:

```json
{
  "mcpServers": {
    "agml-agent": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Project-AgML/agml-agent", "agml-agent-mcp"]
    }
  }
}
```

### Ollama

Ollama has no MCP client support, so `agml-agent-chat` runs as a standalone bridge process instead of a client config: it connects to your Ollama server, translates the MCP tool schemas into Ollama's tool-calling format, and forwards tool calls back through MCP.

```bash
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-chat --host http://localhost:11434
```

### CLI

```bash
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-retrieve "Coffee leaf rust" --crop coffee --sci "Hemileia vastatrix"
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-search "citrus disease" --ml-task image_classification
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-models "weed" --ml-task object_detection
uvx --from git+https://github.com/Project-AgML/agml-agent agml-agent-models --crop cassava
```

### Python

```python
from agml_agent.retrieve import retrieve
from agml_agent.search_agml import search_agml

retrieve("Coffee leaf rust", crop="coffee", scientific_name="Hemileia vastatrix")
search_agml("citrus disease", ml_task="image_classification")

from agml_agent.search_models import search_models
search_models(crop="tomato", ag_task="disease_classification")
```

## Tools

### `retrieve(class_name, crop="", task="", scientific_name=None, aliases=None, sources=None)`

Returns `{source_name: [chunk, ...]}`. Each chunk:

| field | type |
|---|---|
| `class_name` | str |
| `tags` | list[str] |
| `excerpt_text` | str |
| `raw_response` | str (JSON) |
| `source_url` | str |
| `license` | str |
| `accessed_date` | str |
| `extra` | dict |

`task`: `disease` \| `pest` \| `species` \| `quality`.
`sources`: restrict to specific source names (default: all active sources).

**Sources**: EPPO, UC IPM/APS, Bugwood, GBIF, USDA NALT, USDA PLANTS, USDA AMS Grade Standards. Configured in `src/agml_agent/config/sources.yaml`.

### `search_agml(query="", exact_name=None, ml_task=None, ag_task=None, crop=None, limit=10)`

Returns `{"results": [...], "total_matched": N}`. Keyword search returns trimmed summaries; `exact_name` returns full metadata plus benchmark results, plus `external_models`: catalogued open-weight models trained or evaluated on that dataset (flagged as not benchmarked by AgML).

`ml_task`: `image_classification` \| `object_detection` \| `semantic_segmentation`.
`ag_task`: e.g. `disease_classification`, `weed_detection`, `quality_classification`.

### `search_models(query="", exact_id=None, ml_task=None, ag_task=None, crop=None, dataset=None, agml_data_only=False, publisher_type=None, limit=10)`

Searches the website's `data/models.json`: open-weight models hosted by their authors. They are not in the `agml` package and AgML does not download them. Returns `{"results": [...], "total_matched": N, "notice": ...}`.

Every result carries `agml_benchmarked` (always `False` for now), `verification` (`source_reported`, `metrics_not_transcribed`, or `no_metrics_reported`), and a `verification_note` to pass on to users. Metrics are copied from the model's own source and are **not comparable** to `search_agml`'s AgML-run `benchmarks`.

| field | meaning |
|---|---|
| `weights_url`, `model_page` | where to get the model / its AgML website page |
| `headline_result` | best source-reported metric, plus the dataset it was measured on and that dataset's description |
| `datasets[].agml_status` | `in_agml` / `related_in_agml` / `not_in_agml` / `not_public` / `not_applicable` |
| `datasets[].agml_names` | AgML dataset names, which you can pass to `search_agml(exact_name=...)` |

`exact_id` returns the full record: every reported result with its split, setting, and source URL; dataset descriptions; reproduction steps; use cases; and limitations.

### Pointing at a different website build

| variable | effect |
|---|---|
| `AGML_WEBSITE_URL` | fetch `/data/*.json` from another deployment (a fork, a preview, a local `npm run serve`) |
| `AGML_WEBSITE_DATA_DIR` | read the same files from a website checkout's `static/data/`, e.g. to try new `models.json` entries before they deploy |

## Updating / removing

`uvx --from git+...` resolves the latest commit on the default branch on every launch — each new session picks up the newest version automatically, no reinstall needed. To pin a stable version instead, append `@<tag>` to the URL, e.g. `git+https://github.com/Project-AgML/agml-agent@v0.1.0`.

To remove:

```bash
claude mcp remove agml-agent
```

For other MCP clients, delete the `agml-agent` entry from the client's MCP config.

## Configuration

```bash
cp .env.example .env
```

| variable | required for | notes |
|---|---|---|
| `EPPO_API_KEY` | `retrieve` (EPPO source only) | free — [register](https://data.eppo.int/ui/#/user/register) |
| `OLLAMA_HOST` | `agml-agent-chat` | defaults to `http://localhost:11434` |

## Development

```bash
git clone https://github.com/Project-AgML/agml-agent
cd agml-agent
uv sync
uv run agml-agent-mcp
uv run python -m unittest discover -s tests
```

## License

Apache 2.0
