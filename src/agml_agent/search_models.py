"""
search_models() — the third tool: AgML's catalog of EXTERNAL, open-weight
agricultural models (the website's /models page, static/data/models.json).

These models are not part of the `agml` package and AgML does not host or
download them: every result points at where the authors publish the weights.
Nothing in this catalog has been benchmarked by AgML — every metric is
copied from the model's own source (model card, paper, README) — so every
result carries `agml_benchmarked: False` plus a `verification` value and a
plain-language `verification_note`, and callers should pass that caveat on to
users rather than presenting the numbers as AgML results. They are also kept
apart from search_agml's `benchmarks` (AgML-run leaderboard results): the two
are not comparable.

Each model's training/evaluation datasets are described and linked back to
the AgML catalog where possible (`agml_status`: in_agml / related_in_agml /
not_in_agml / not_public / not_applicable), so an agent can go from a
model to the AgML dataset it was trained on (and vice versa: search_agml's
exact-name lookup lists `external_models` for a dataset).

    from agml_agent.search_models import search_models
    search_models("weed detection")
    search_models(crop="cassava", ml_task="image_classification")
    search_models(dataset="PhenoBench_segmentation")
    search_models(exact_id="deepweeds-baselines")

CLI (source checkout: `uv run python -m agml_agent.search_models ...`;
installed: `agml-agent-models ...`):
    agml-agent-models "plant disease" --crop tomato
    agml-agent-models --exact-id bioclip-2
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache

from agml_agent.agml_catalog import WEBSITE_BASE_URL, fetch_website_json
from agml_agent.common.text import flatten_to_text, tokenize

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DEFAULT_LIMIT = 10
MODELS_PATH = "models.json"

NOT_BENCHMARKED_NOTE = (
    "Not benchmarked by AgML. Metrics are as reported by the model's own source and have not been "
    "verified or reproduced by AgML; they are not comparable to AgML leaderboard results. "
    "The model is not available through the agml package — get it from links.weights."
)
VERIFICATION_NOTES = {
    "source_reported": "Metrics copied from the cited source; unverified by AgML.",
    "metrics_not_transcribed": "The source reports metrics but they were not transcribed (see reproduction.notes); read them at the source.",
    "no_metrics_reported": "The source publishes no evaluation metrics for this model.",
    "agml_verified": "AgML re-ran this evaluation.",
}
# Statuses for which agml_names point at real AgML catalog entries.
_LINKED_STATUSES = ("in_agml", "related_in_agml")


def _model_url(model_id: str) -> str:
    return f"{WEBSITE_BASE_URL}/models?model={model_id}"


def _dataset_url(name: str) -> str:
    return f"{WEBSITE_BASE_URL}/datasets?dataset={name}"


@lru_cache(maxsize=1)
def model_catalog() -> dict:
    """The website's models.json, fetched once per process. An empty catalog
    (not an exception) if it can't be reached — same degrade-don't-raise
    behavior as the dataset catalog."""
    raw = fetch_website_json(MODELS_PATH)
    if isinstance(raw, list):
        raw = {"models": raw}
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        log.warning("could not fetch the AgML model catalog (%s)", MODELS_PATH)
        return {"policy": None, "last_updated": None, "models": []}
    models = []
    for model in raw["models"]:
        if not isinstance(model, dict) or not model.get("id"):
            continue
        model = dict(model)
        # Fail safe: only an explicit, consistent claim counts as AgML-verified.
        verified = model.get("agml_benchmarked") is True and model.get("verification") == "agml_verified"
        model["agml_benchmarked"] = verified
        if not verified and model.get("verification") not in VERIFICATION_NOTES:
            model["verification"] = "source_reported"
        if not verified and model.get("verification") == "agml_verified":
            model["verification"] = "source_reported"
        models.append(model)
    return {"policy": raw.get("policy"), "last_updated": raw.get("last_updated"), "models": models}


@lru_cache(maxsize=1)
def _model_tokens() -> dict[str, frozenset[str]]:
    return {m["id"]: frozenset(tokenize(flatten_to_text(m))) for m in model_catalog()["models"]}


def _verification_fields(model: dict) -> dict:
    verified = model.get("agml_benchmarked") is True
    return {
        "agml_benchmarked": verified,
        "verification": model.get("verification"),
        "verification_note": VERIFICATION_NOTES["agml_verified"] if verified
        else f"{NOT_BENCHMARKED_NOTE} {VERIFICATION_NOTES.get(model.get('verification'), '')}".strip(),
    }


def _dataset_view(ref: dict) -> dict:
    agml = ref.get("agml") or {}
    status = agml.get("status")
    names = (agml.get("names") or []) if status in _LINKED_STATUSES else []
    return {
        "id": ref.get("id"),
        "name": ref.get("name"),
        "roles": ref.get("roles") or [],
        "description": ref.get("description"),
        "link": ref.get("link"),
        "license": ref.get("license"),
        "agml_status": status,
        "agml_names": names,
        "agml_urls": [_dataset_url(n) for n in names],
        "agml_note": agml.get("note"),
    }


def _results_view(model: dict) -> list[dict]:
    """Reported results with the evaluation dataset's name and description
    inlined — a metric is only meaningful next to what it was measured on."""
    datasets = {d.get("id"): d for d in model.get("datasets") or []}
    out = []
    for r in model.get("reported_results") or []:
        ds = datasets.get(r.get("eval_dataset")) or {}
        out.append({
            **r,
            "eval_dataset_name": ds.get("name"),
            "eval_dataset_description": ds.get("description"),
            "reported_by": "source (unverified by AgML)",
        })
    return out


def _headline(model: dict) -> dict | None:
    best = None
    for r in _results_view(model):
        metrics = r.get("metrics") or {}
        key = r.get("primary_metric") if r.get("primary_metric") in metrics else next(iter(metrics), None)
        if key is None:
            continue
        if best is None or metrics[key] > best["value"]:
            best = {"metric": key, "value": metrics[key], "setting": r.get("setting"),
                    "variant": r.get("variant"), "eval_dataset": r.get("eval_dataset_name") or r.get("eval_dataset"),
                    "eval_dataset_description": r.get("eval_dataset_description"),
                    "reported_by": "source (unverified by AgML)"}
    return best


def _summarize(model: dict) -> dict:
    """Enough to judge relevance and act on it: task/crop, where to get it,
    one headline number (flagged), and how its data relates to AgML."""
    datasets = [_dataset_view(d) for d in model.get("datasets") or []]
    return {
        "id": model["id"],
        "name": model.get("name"),
        "summary": model.get("summary"),
        "ml_task": model.get("machine_learning_task"),
        "ag_tasks": model.get("agricultural_tasks") or [],
        "crop_types": model.get("crop_types") or [],
        "model_type": model.get("model_type"),
        "publisher_type": model.get("publisher_type"),
        "license": model.get("license"),
        "weights_url": (model.get("links") or {}).get("weights"),
        "model_page": _model_url(model["id"]),
        **_verification_fields(model),
        "headline_result": _headline(model),
        "datasets": [{k: d[k] for k in ("name", "roles", "agml_status", "agml_names")} for d in datasets],
    }


def _full(model: dict) -> dict:
    full = {k: v for k, v in model.items() if k not in ("reported_results", "datasets")}
    full.update(_verification_fields(model))
    full["model_page"] = _model_url(model["id"])
    full["reported_results"] = _results_view(model)
    full["datasets"] = [_dataset_view(d) for d in model.get("datasets") or []]
    return full


def _crop_matches(crop: str, model: dict) -> bool:
    """'wheat' matches 'winter wheat'; 'corn' matches 'corn' (the catalog
    lists maize/corn both where relevant)."""
    wanted = tokenize(crop)
    return any(wanted <= tokenize(c) for c in model.get("crop_types") or [])


def _uses_dataset(dataset: str, model: dict) -> bool:
    """Exact AgML dataset name (agml_names) or any dataset id/name match."""
    needle = dataset.strip().lower()
    for ref in model.get("datasets") or []:
        agml = ref.get("agml") or {}
        names = [n.lower() for n in agml.get("names") or []]
        if needle in names or needle == str(ref.get("id", "")).lower():
            return True
        if tokenize(dataset) and tokenize(dataset) <= tokenize(f"{ref.get('id', '')} {ref.get('name', '')}"):
            return True
    return False


def models_for_dataset(agml_dataset_name: str) -> list[dict]:
    """External models trained/evaluated on an AgML dataset (exact catalog
    name), for search_agml's exact lookup. Each item is flagged unverified."""
    out = []
    for model in model_catalog()["models"]:
        for ref in model.get("datasets") or []:
            agml = ref.get("agml") or {}
            if agml.get("status") in _LINKED_STATUSES and agml_dataset_name in (agml.get("names") or []):
                out.append({
                    "id": model["id"],
                    "name": model.get("name"),
                    "roles": ref.get("roles") or [],
                    "match": agml.get("status"),
                    "match_note": agml.get("note"),
                    "weights_url": (model.get("links") or {}).get("weights"),
                    "model_page": _model_url(model["id"]),
                    **_verification_fields(model),
                    "headline_result": _headline(model),
                })
                break
    return out


def search_models(
    query: str = "",
    exact_id: str | None = None,
    ml_task: str | None = None,
    ag_task: str | None = None,
    crop: str | None = None,
    dataset: str | None = None,
    agml_data_only: bool = False,
    publisher_type: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """{"results": [...], "total_matched": N, "notice": ...} for a search, or
    one full record for exact_id. Every result is flagged with
    agml_benchmarked / verification / verification_note."""
    catalog = model_catalog()
    notice = catalog.get("policy") or NOT_BENCHMARKED_NOTE

    if exact_id:
        model = next((m for m in catalog["models"] if m["id"] == exact_id), None)
        if model is None:
            log.warning("no model with id %r in the AgML model catalog", exact_id)
            return {"results": [], "total_matched": 0, "notice": notice}
        return {"results": [_full(model)], "total_matched": 1, "notice": notice}

    candidates = catalog["models"]
    if ml_task:
        candidates = [m for m in candidates if m.get("machine_learning_task") == ml_task]
    if ag_task:
        candidates = [m for m in candidates if ag_task in (m.get("agricultural_tasks") or [])]
    if crop:
        candidates = [m for m in candidates if _crop_matches(crop, m)]
    if dataset:
        candidates = [m for m in candidates if _uses_dataset(dataset, m)]
    if publisher_type:
        candidates = [m for m in candidates if m.get("publisher_type") == publisher_type]
    if agml_data_only:
        candidates = [m for m in candidates
                      if any((d.get("agml") or {}).get("status") == "in_agml" for d in m.get("datasets") or [])]
    if query:
        wanted = tokenize(query)
        tokens = _model_tokens()
        candidates = [m for m in candidates if wanted <= tokens.get(m["id"], frozenset())]

    return {
        "results": [_summarize(m) for m in candidates[:limit]],
        "total_matched": len(candidates),
        "notice": notice,
    }


def _print_result(result: dict, exact: bool) -> None:
    if exact:
        m = result["results"][0]
        print(f"=== {m['name']} ({m['id']}) ===")
        print(f"  ** {m['verification_note']}")
        print(f"  weights: {(m.get('links') or {}).get('weights')}")
        print(f"  task: {m.get('machine_learning_task')} / {', '.join(m.get('agricultural_tasks') or [])}")
        print(f"  crops: {', '.join(m.get('crop_types') or [])}")
        for r in m["reported_results"]:
            metrics = ", ".join(f"{k}={v}" for k, v in (r.get("metrics") or {}).items())
            print(f"  - [{r.get('setting')}] {r.get('variant') or ''} on {r.get('eval_dataset_name')}: {metrics}  (source-reported)")
        for d in m["datasets"]:
            print(f"  data: {d['name']} {d['roles']} -> {d['agml_status']} {d['agml_names'] or ''}")
        return
    print(f"{result['total_matched']} matched, showing {len(result['results'])}  [all NOT benchmarked by AgML]\n")
    for m in result["results"]:
        h = m.get("headline_result")
        head = f"{h['metric']}={h['value']} on {h['eval_dataset']} (source-reported)" if h else "no transcribed metrics"
        print(f"  {m['id']} — {m['ml_task']}/{','.join(m['ag_tasks'])} — crops: {', '.join(m['crop_types'][:5])}")
        print(f"    {head}")
        print(f"    weights: {m['weights_url']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search AgML's catalog of external open-weight agricultural models (not benchmarked by AgML).",
        epilog='Example: agml-agent-models "weed" --ml-task object_detection',
    )
    parser.add_argument("query", nargs="?", default=None)
    parser.add_argument("--exact-id", default=None, help="full record for one model id")
    parser.add_argument("--ml-task", default=None)
    parser.add_argument("--ag-task", default=None)
    parser.add_argument("--crop", default=None)
    parser.add_argument("--dataset", default=None, help="AgML dataset name or dataset id/name the model used")
    parser.add_argument("--agml-data-only", action="store_true", help="only models trained/evaluated on data AgML hosts")
    parser.add_argument("--publisher-type", default=None, choices=["peer_reviewed", "institutional", "community"])
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = search_models(
        query=args.query or "", exact_id=args.exact_id, ml_task=args.ml_task, ag_task=args.ag_task,
        crop=args.crop, dataset=args.dataset, agml_data_only=args.agml_data_only,
        publisher_type=args.publisher_type, limit=args.limit,
    )
    if not result["results"]:
        print("No matching models.")
    else:
        _print_result(result, exact=bool(args.exact_id))
    if args.json:
        print("\n" + json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
