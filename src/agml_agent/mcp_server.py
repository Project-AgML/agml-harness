"""
The MCP server — wraps retrieve(), search_agml() and search_models() as distinct tools,
reachable identically from any MCP-compatible agent (Claude Code, Claude
Desktop, Cursor, a custom agent loop), not just this project's own scripts.

Run directly (from a source checkout):
    uv run python -m agml_agent.mcp_server

Or, once installed (pip/uvx):
    agml-agent-mcp

Point an MCP client at it by running this as the client's configured
command — see README "MCP server" for a Claude Desktop config example.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer  # mcp>=2.0 — FastMCP was renamed to MCPServer

from agml_agent.retrieve import retrieve as _retrieve
from agml_agent.search_agml import search_agml as _search_agml
from agml_agent.search_models import search_models as _search_models

mcp = MCPServer("agml-agent")


@mcp.tool()
def retrieve_grounding(
    class_name: str,
    crop: str = "",
    task: str = "",
    scientific_name: str | None = None,
    aliases: list[str] | None = None,
    sources: list[str] | None = None,
) -> dict:
    """Fetch live grounding text/images for one class from external sources
    (EPPO, UC IPM/APS, Bugwood, GBIF, USDA NALT/PLANTS/AMS Grade Standards).

    Nothing is pre-built or cached across calls beyond the current process —
    every call hits each source live, right now. If results come back empty
    or thin, retry with a different `scientific_name`, broader `aliases`, a
    narrower `task`, or without a `crop` — this is expected, not an error.

    `task` restricts which sources are even tried (disease/pest sources
    differ from species-ID or quality sources) — omit it to try every
    active source. `sources` restricts to specific source names (e.g.
    ["gbif", "eppo"]) instead of every active one.

    Returns {source_name: [chunk, ...]} — only sources that found something
    appear as keys. Each chunk has class_name, tags, excerpt_text,
    raw_response, source_url, license, accessed_date, and (for GBIF) a list
    of real licensed images in extra["images"] when available.
    """
    return _retrieve(
        class_name=class_name, crop=crop, task=task,
        scientific_name=scientific_name, aliases=aliases, sources=sources,
    )


@mcp.tool()
def search_agml(
    query: str = "",
    exact_name: str | None = None,
    ml_task: str | None = None,
    ag_task: str | None = None,
    crop: str | None = None,
    limit: int = 10,
) -> dict:
    """Search AgML's own dataset catalog (the real `agml` package's ~6,000
    entries merged with the AgML website's richer, more current ~300-entry
    catalog), or look up one dataset by its exact name.

    `query` is keyword search (e.g. "citrus disease", "weed detection") —
    every word must match somewhere in a dataset's name/classes/crop/task,
    no embeddings. Narrow further with `ml_task` (e.g.
    "image_classification", "object_detection", "semantic_segmentation") or
    `ag_task` (e.g. "disease_classification", "weed_detection",
    "quality_classification"), or `crop` (e.g. "tomato"; "wheat" also
    matches "winter wheat"). Empty or irrelevant results? Retry with
    different/fewer keywords, or drop a filter — same idea as
    retrieve_grounding.

    `exact_name` looks up one specific dataset by its exact catalog name,
    bypassing keyword matching entirely — this is the ONLY way to reach a
    dataset that should be treated as a held-out/eval set for this project
    (AgML itself has no such flag; that's a policy decision on the caller's
    side, not something this tool infers).

    A keyword search returns trimmed summaries (name, task, crop, image/
    class counts, a class preview) for judging relevance without dumping
    full records. An exact_name lookup returns full detail for that one
    dataset AND its real benchmark results (zero-shot VLM scores — model,
    f1/precision/recall, the actual prompt used) when available, live-
    fetched from the AgML website, not vendored. It also lists
    `external_models` — open-weight models trained/evaluated on this
    dataset (see search_models); those are NOT AgML benchmarks.
    """
    return _search_agml(
        query=query, exact_name=exact_name,
        ml_task=ml_task, ag_task=ag_task, crop=crop, limit=limit,
    )


@mcp.tool()
def search_models(
    query: str = "",
    exact_id: str | None = None,
    ml_task: str | None = None,
    ag_task: str | None = None,
    crop: str | None = None,
    dataset: str | None = None,
    agml_data_only: bool = False,
    publisher_type: str | None = None,
    limit: int = 10,
) -> dict:
    """Search AgML's catalog of EXTERNAL open-weight agricultural models
    (the AgML website's /models page) — pretrained classifiers, detectors,
    segmenters and plant foundation models published by their authors.

    IMPORTANT: none of these are in the agml package or hosted by AgML, and
    none have been benchmarked by AgML. Every result carries
    `agml_benchmarked` (False), `verification`, and `verification_note`;
    metrics are as reported by the model's own source (unverified, not
    comparable to search_agml's AgML-run `benchmarks`). Always tell the user
    this when quoting a number, and point them to `weights_url` /
    `model_page` to get the model.

    Filters: `query` keywords (every word must match somewhere in the
    record — name, summary, architecture, datasets, descriptions), `ml_task`
    ("image_classification", "object_detection", "semantic_segmentation"),
    `ag_task` (e.g. "disease_classification", "weed_detection"), `crop`
    (e.g. "cassava"), `dataset` (an AgML dataset name like
    "DeepWeeds_classification", or a dataset id/name the model used), and
    `agml_data_only` (only models whose training/eval data AgML hosts), and
    `publisher_type` ("peer_reviewed", "institutional" or "community" —
    community uploads often have weaker evaluation; prefer the others when
    quality matters).

    Search results are summaries: task, crops, license, weights_url, one
    flagged headline metric with the dataset it was measured on, and each
    dataset's `agml_status` (in_agml / related_in_agml / not_in_agml /
    not_public / not_applicable) with AgML dataset names you can pass to
    search_agml(exact_name=...). `exact_id` returns the full record:
    every reported result with its split, setting and source URL, dataset
    descriptions, reproduction instructions, use cases and limitations.
    """
    return _search_models(
        query=query, exact_id=exact_id, ml_task=ml_task, ag_task=ag_task,
        crop=crop, dataset=dataset, agml_data_only=agml_data_only,
        publisher_type=publisher_type, limit=limit,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
