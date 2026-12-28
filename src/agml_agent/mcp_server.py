"""
The MCP server — wraps retrieve() and search_agml() as two distinct tools,
reachable identically from any MCP-compatible agent (Claude Code, Claude
Desktop, Cursor, a custom agent loop), not just this project's own scripts.

Crop-card tools (added 2026-12-09), the same functions as the commands, so an
agent and a person get the same results: kb_search, kb_name, kb_release_info
(agml-agent-kb search | name | release --show), papers_count, papers_coverage,
papers_add (agml-agent-kb papers ...), validate_card (python -m
agml_agent.cards validate).

Crop-library tools (the builder agent's), the same commands as sim/library/:
plant_try, library_batch (grow, measure, compare: batch.py), library_coverage,
library_check, job_status, library_plants, library_view, plant_render,
library_report, helios_source_search and helios_source_read (helios_tools.py). Builds run as background jobs, one at a
time. The KB folder is $AGML_KB or ./kb; the Helios source is $HELIOS_SRC;
paths are relative to the repository.

Each agent's own log (added 2026-12-16): log_add, log_read on logs/<role>.md, the role ($AGML_ROLE) set per session
by the launcher; an agent cannot read another agent's log or the harness's traces.

Runs (added 2026-12-09, runs.py): every tool call is traced to traces/mcp.jsonl
(arguments, full result, error, time). With AGML_RUN_DIR=runs/<id> the server is
inside a run: path arguments must lie in the run folder (the shared cards and
libraries are the answer key), trials go to the run's try/, papers_add is refused
unless run.yaml allows KB writes, and run_info, file_list, file_read, file_write,
file_edit let the agent read and write its own cards, vocabularies and
foundations. Outside a run traces go to sim/out/traces/.

Run directly (from a source checkout):
    uv run python -m agml_agent.mcp_server

Or, once installed (pip/uvx):
    agml-agent-mcp

Point an MCP client at it by running this as the client's configured
command — see README "MCP server" for a Claude Desktop config example.
"""

from __future__ import annotations

import functools
import os
import inspect
import time

from mcp.server.mcpserver import MCPServer  # mcp>=2.0 — FastMCP was renamed to MCPServer

from agml_agent import runs
from agml_agent.retrieve import retrieve as _retrieve
from agml_agent.search_agml import search_agml as _search_agml

mcp = MCPServer("agml-agent")


def tool(fn=None, *, confine: bool = True):
    """Register an MCP tool whose every call is traced (runs.trace: arguments, full result, error, time).

    Inside a run ($AGML_RUN_DIR), path arguments (runs.PATH_ARGS) must lie in the run folder: they may be given
    relative to the run or to the repository, and are passed on repository-relative. confine=False for tools whose
    `path` is not a repository path (the Helios source)."""
    if fn is None:
        return lambda f: tool(f, confine=confine)
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapped(*a, **k):
        t0 = time.perf_counter()
        bound = sig.bind(*a, **k)
        bound.apply_defaults()
        args, result, error = dict(bound.arguments), None, None
        try:
            run = runs.active()
            if confine and run is not None:
                if err := runs.check_paths(args, run):
                    result = {"ok": False, "error": err}
                    return result
                for key in runs.PATH_ARGS:
                    v = args.get(key)
                    if isinstance(v, str) and v:
                        args[key] = runs.repo_path(v, run)
                    elif isinstance(v, list):
                        args[key] = [runs.repo_path(x, run) if isinstance(x, str) else x for x in v]
            result = fn(**args)
            return result
        except Exception as e:
            # returned, not raised: the MCP client would only show "Error executing tool" and the agent would
            # take the tool for broken (Qwen4 did, on a YAML error in its card, and declared the card done)
            error = f"{type(e).__name__}: {e}"
            result = {"ok": False, "error": error}
            return result
        finally:
            try:
                runs.trace(fn.__name__, dict(bound.arguments), result, error, (time.perf_counter() - t0) * 1000)
            except Exception:
                pass   # a trace failure must never break the tool

    return mcp.tool()(wrapped)


@tool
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
    if runs.active() is not None:   # cards cite only the local knowledge base: no live fetches inside a run
        return {"ok": False, "error": "live retrieval is off inside a run; use kb_search (the local knowledge base)"}
    return _retrieve(
        class_name=class_name, crop=crop, task=task,
        scientific_name=scientific_name, aliases=aliases, sources=sources,
    )


@tool
def search_agml(
    query: str = "",
    exact_name: str | None = None,
    ml_task: str | None = None,
    ag_task: str | None = None,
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
    "quality_classification"). Empty or irrelevant results? Retry with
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
    fetched from the AgML website, not vendored.
    """
    return _search_agml(
        query=query, exact_name=exact_name,
        ml_task=ml_task, ag_task=ag_task, limit=limit,
    )


# ---------------------------------------------------------------- crop cards: local KB, papers, cards, libraries

def _root():
    from agml_agent import kb
    return kb.kb_dir()


def _yaml(path: str | None):
    import yaml
    from pathlib import Path
    return yaml.safe_load(Path(path).read_text()) if path else None


@tool
def kb_search(query: str, crop: str = "", limit: int = 4, full: bool = False) -> list[dict]:
    """Search the local knowledge base (extension sites, Wikipedia subset, GBIF, EPPO, ontologies, open-access
    papers): sections whose title or heading names `query` first, then those mentioning the crop, then BM25.
    A query of several words that finds nothing as an exact phrase is searched again for sections containing all
    its words, or if none has all, the most of them (those results carry `match` saying which); short queries are
    the most precise.
    Each result: title, heading, text (the first 700 characters unless full=True; text_chars is the full length),
    site, url (cite it as the card source ref), kind. Tables are not returned by search: open a page with
    kb_read (its sections, tables included, or those containing a word). Same as `agml-agent-kb search`."""
    from agml_agent import kb
    out = kb.KB(_root()).search([query], crop, limit, words=True)
    for r in out:
        r["text_chars"] = len(r["text"])
        if not full and len(r["text"]) > 700:
            r["text"] = r["text"][:700] + " …"
    return out


@tool
def kb_read(url: str, section: int | None = None, start: int = 0, chars: int = 6000, contains: str = "") -> dict:
    """Read one page of the knowledge base (a paper, fact sheet or article) by the url a search gave (or doi:X),
    tables included. Without section: the list of its sections (number, heading, length, table or not); with
    contains, only the sections whose text has that word, each with a snippet (e.g. contains="leaflet" finds the
    table rows). With section: that section's text from `start`, at most `chars` characters, and next_start.
    Same as `agml-agent-kb read`."""
    from agml_agent import kb
    return kb.KB(_root()).read(url, section, start, chars, contains)


@tool
def kb_name(name: str) -> dict | None:
    """Look a plant or organism name up in the names table (EPPO, GBIF, USDA, Wikipedia): accepted name,
    synonyms, common names, family, codes. Same as `agml-agent-kb name`."""
    from agml_agent import kb
    return kb.Names(_root()).lookup(name)


@tool
def kb_release_info() -> dict | None:
    """The knowledge base's current release id (a content hash) and whether it changed since. Same as
    `agml-agent-kb release --show`."""
    from agml_agent import kb_release
    return kb_release.current(_root())


@tool
def papers_count(crop: list[str], about: list[str], exclude: list[str] | None = None, keep_ml: bool = False,
                 titles: int = 10) -> dict:
    """How many open-access full-text papers in Europe PMC a query finds (crop name in title or abstract, one of
    `about` in the abstract), with the first titles, each marked if already in the knowledge base. Nothing is
    downloaded. keep_ml keeps machine-learning papers. Same as `agml-agent-kb papers count`."""
    from agml_agent import kb, kb_paper_tools as pt
    cr = kb.Crawler(pt.SITE, kb.sites()[pt.SITE], _root())
    return pt.count(cr.get, crop, about, exclude or [], _root(), titles, keep_ml=keep_ml)


@tool
def papers_coverage(card_path: str, terms_path: str | None = None) -> dict:
    """For each trait on a crop card (and traits named only in the terms file): the crop's papers in the
    knowledge base that mention it, and those that give it next to a number (candidates to read, not sources).
    Same as `agml-agent-kb papers coverage`."""
    from agml_agent import kb_paper_tools as pt
    return pt.coverage(_yaml(card_path), _root(), _yaml(terms_path))


@tool
def papers_add(name: str, crop: list[str], about: list[str], reason: str, exclude: list[str] | None = None,
               keep_ml: bool = False, card_path: str | None = None, terms_path: str | None = None,
               by: str = "agent", confirm: bool = False) -> dict:
    """Grow the knowledge base: record a named paper query (never edited later), download its papers and index the
    new ones; with a card, coverage before and after. Without confirm=True only the count is returned and nothing
    is written. Same as `agml-agent-kb papers add`."""
    from agml_agent import kb_paper_tools as pt
    run = runs.active()
    if run is not None and confirm and not (runs.info(run) or {}).get("kb_writes"):
        return {"ok": False, "error": "this run may not grow the knowledge base (run.yaml kb_writes: false); "
                                      "papers_add without confirm still returns the count"}
    return pt.add(name, crop, about, exclude or [], reason, by, _root(), _yaml(card_path), _yaml(terms_path),
                  confirm, keep_ml=keep_ml)


@tool
def vocab_search(query: str, kind: str | None = None, limit: int = 15) -> list[dict]:
    """Find terms in the vocabulary (the run's memory/vocab, else cards/vocab): entries whose id, synonyms or
    definition contain every word of the query, e.g. "fruit length", "corm", "inflorescence axis". kind: organs,
    traits, forms or stages. Use the ids it returns in the card; a term it does not have goes in new_terms."""
    from pathlib import Path
    from agml_agent import cards
    run = runs.active()
    return cards.search_vocab(cards.load_vocab(run / "memory/vocab" if run else Path(runs.ROOT) / "cards/vocab"),
                              query, kind, limit)


@tool
def validate_card(card_path: str, vocab_dir: str | None = None, check_quotes: bool = True) -> dict:
    """Check a crop card against the vocabularies (organs, traits, units, ranges, sources, relations), that it gives
    the build sizes of its growth form (or says in build_gaps why the KB has none) and, with check_quotes, that
    every quote is found at its source in the knowledge base. Returns the errors and the KB
    release the quotes were checked against. vocab_dir defaults to the shared cards/vocab, or inside a run to the
    run's memory/vocab. Same as `python -m agml_agent.cards validate`."""
    from pathlib import Path
    from agml_agent import cards
    run = runs.active()
    if vocab_dir is None:
        vocab_dir = str(run / "memory/vocab") if run else "cards/vocab"
    vocab = cards.load_vocab(Path(vocab_dir) if Path(vocab_dir).is_absolute() else runs.ROOT / vocab_dir)
    import yaml
    try:
        card = _yaml(card_path)
    except yaml.YAMLError as e:
        return {"ok": False, "errors": [f"the card is not valid YAML (quote strings that contain ': '): {e}"],
                "kb_release": None}
    kbp = _root() / "kb.sqlite"
    errs = cards.validate_card(card, vocab, Path(card_path), build=True) + \
        (cards.check_quotes(card, kbp) if check_quotes else [])
    if run is not None:   # the card uses exactly the plant types chosen in the reader's types session
        from agml_agent import plant_types as pt
        name = str(((card or {}).get("identity") or {}).get("accepted_name") or "")
        errs += pt.card_mismatch(card, pt.load(run, name)) if name else []
    return {"ok": not errs, "errors": errs, "warnings": cards.build_problems(card)[1],
            "kb_release": cards.kb_release_of(kbp) if check_quotes else None}


# ---------------------------------------------------------------- crop libraries: the builder agent's tools

@tool
def library_check(library_dir: str, rebuild: int = 0) -> dict:
    """Check a crop library (sim/library/check.py): its recorded inputs still match the files, every batch's targets
    regenerate from its seed, every kept plant is inside its real ranges and breaks no architecture row, enough
    plants of each plant type are kept, the build sizes hit; warnings for real ranges the kept plants barely cover.
    rebuild=K also rebuilds K kept plants and compares them with their records (minutes). Returns the report."""
    from agml_agent import helios_tools as ht
    return ht.check(library_dir, rebuild)


@tool
def library_batch(link_dir: str, library_dir: str, plant_type: str | None = None, n: int = 150,
                  seed: int | None = None, wide: bool = False, render: bool = True) -> dict:
    """Grow, measure, compare: one batch of n plants of one plant type (one of the card's identity.plant_types)
    into the crop's library library/<family>/<genus_species> (sim/library/batch.py grow). Each plant's targets are
    drawn from the card (a first batch widely, past both ends of each real range; later batches aimed at the parts
    of each range no kept plant reaches yet, unless wide=True); each plant is built with the build file, measured,
    and kept only if every measured trait is inside its real range and it breaks no architecture row. The library
    is the kept plants of every batch grown from the current build file and card: change either and the library
    restarts from the next batch. Background job (minutes); job_status returns the batch's verdicts, why plants
    were rejected, and the coverage with its gaps. One job at a time."""
    if err := _study_only():
        return err
    from agml_agent import helios_tools as ht
    return ht.grow(link_dir, library_dir, plant_type, n, seed, wide, render=render)


@tool
def library_coverage(library_dir: str) -> dict:
    """A batch library now: the last batch (kept of grown, why plants were rejected, the plants farthest out of
    range), the batches so far, and per plant type and trait the real range, how much of it the kept plants span,
    and the gaps the next batch can aim at."""
    from agml_agent import helios_tools as ht
    return ht.coverage(library_dir)


@tool
def plant_try(link_dir: str, n: int = 1, seed: int = 1, age: float | None = None, render: bool = True,
              variant: str | None = None) -> dict:
    """Build a few trial plants with the same builder into sim/out/try/ (never into library/), to compare one
    plant with its targets before growing a batch (a library_batch of a few plants shows how each plant type
    builds). Background job; job_status returns targets against measured
    values when done, and plant_render shows the images."""
    if err := _study_only():
        return err
    from agml_agent import helios_tools as ht
    return ht.try_plants(link_dir, variant, n, seed, age, render)


@tool
def job_status(job_id: str, tail: int = 15, wait: int = 120, per_plant: bool = False) -> dict:
    """A batch, trial or check job: running | done | failed | lost, and the end of its log. For a finished batch,
    its summary (as library_coverage). For a finished trial, per trait: measured range, median and largest miss against the targets, plants missing by > 10 %
    (per_plant=True for every plant; or library_plants for chosen plants). Waits up to `wait` seconds (max 600)
    for the job to end before answering, so there is no need to call it again right away; wait=0 answers at once."""
    from agml_agent import helios_tools as ht
    return ht.status(job_id, tail, wait=wait, per_plant=per_plant)


@tool
def job_stop(job_id: str) -> dict:
    """Stop a running batch, trial or check job of yours (a stopped batch is not recorded). Use it when you have
    found a fault in the build file that the running batch would only repeat."""
    from agml_agent import helios_tools as ht
    return ht.stop(job_id)


@tool
def library_plants(library_dir: str, plants: list[int] | None = None, traits: list[str] | None = None) -> list[dict]:
    """Plants of a library or a trial (plants.jsonl): per plant and trait, the target from the card, the value
    measured on the built mesh, and the miss (measured / target - 1)."""
    from agml_agent import helios_tools as ht
    return ht.plants(library_dir, plants, traits)


# the organ-coloured view can be switched off for a comparison arm: AGML_ORGAN_VIEW=0 in the run's mcp_config.json
# (the launcher then also leaves its sentence out of the brief)
ORGAN_VIEW = os.environ.get("AGML_ORGAN_VIEW", "1") != "0"
ORGANS_DOC = """    organs: true: instead, side views of up to 4 plants with every organ in its own flat colour and a legend (organ,
    how many, share of the surface), rebuilt as recorded: which surface is which organ, Helios's own and yours. Use
    it when a review names a part (a bare stalk, a stub leaf) to see which organ it is and where it sits.
"""


def library_view(library_dir: str, plants: list[int | str] | None = None, close: bool = True, organ: str | None = None,
                 organs: bool = False, standard: bool = False, stages: bool = False):
    """One image of up to 6 plants of a library or a trial, side views (labelled: plant id, plant type, measured height)
    with their close-ups below: look at it after every trial and before calling a library final, and compare what you
    see with the card's architecture rows (where each organ sits, which way it points, what hangs). Default plants:
    spread over the library.
    organ: a card organ id (e.g. berry_fruit): instead, close-ups framed on that organ for up to 4 plants (default
    0, 1, 2), rebuilt as recorded (about a minute). Use it on each organ the card gives a `shape` and compare what
    you see with that sentence, word by word.
    standard: true: instead, Helios's own plant of the crop (its model unchanged: the reviewer's standard) beside up
    to 5 of these plants, from the side and from above: see what your changes did to the plant Helios draws.
    stages: true (a library grown through growth stages): instead, the first of these plants at every stage, left
    to right, at one scale, with close-ups below: see how the plant grows.
{organs}    With {which}, plants may also be `b24:3` (plant 3 of batch b24, kept or rejected, in the library or not)."""
    from mcp.server.mcpserver import Image
    from agml_agent import helios_tools as ht
    if stages:
        i = int((plants or [0])[0])
        p = ht.stages_sheet(library_dir, i)
        return Image(path=p) if p else {"ok": False, "error": f"plant {i} has no pictures of its stages (a library "
                                                              "grown at one age, or not rendered)"}
    if standard:
        r = ht.standard_sheet(library_dir, [int(x) for x in plants] if plants else None)
        return Image(path=r["sheet"]) if r["ok"] else {"ok": False, "error": r["error"]}
    if organs and not ORGAN_VIEW:
        return {"ok": False, "error": "the organ view is not available in this run"}
    if organs:
        r = ht.organs_view(library_dir, plants)
        return Image(path=r["sheet"]) if r["ok"] else {"ok": False, "error": r["error"]}
    if organ:
        r = ht.organ_view(library_dir, organ, plants)
        return Image(path=r["sheet"]) if r["ok"] else {"ok": False, "error": r["error"]}
    if any(isinstance(x, str) and not x.isdigit() for x in plants or []):
        return {"ok": False, "error": "batch plants (b24:3) need organ or organs: true; the plain view shows library "
                                      "plants by number"}
    p = ht.view_sheet(library_dir, [int(x) for x in plants] if plants else None, close)
    return Image(path=p) if p else {"ok": False, "error": "no renders for those plants (built with render=False?)"}


library_view.__doc__ = library_view.__doc__.format(organs=ORGANS_DOC if ORGAN_VIEW else "",
                                                   which="organ or organs" if ORGAN_VIEW else "organ")
library_view = tool(library_view)


@tool
def plant_render(library_dir: str, plant: int, close: bool = False):
    """The render of one plant (side view, or with close=True the close-up of its main organ) from a library or a
    trial, as an image to look at."""
    from mcp.server.mcpserver import Image
    from agml_agent import helios_tools as ht
    p = ht.render_path(library_dir, plant, close)
    return Image(path=p) if p else {"ok": False, "error": "no render for that plant (built with render=False?)"}


@tool
def library_report(out_dir: str, library_dirs: list[str]) -> dict:
    """Figures and the coverage table for one or more libraries side by side (sim/library/report.py): contact
    sheet, targets against measured, the card's range against measured values. out_dir under sim/out/ or runs/.
    Returns coverage.md and the figure paths."""
    from agml_agent import helios_tools as ht
    return ht.report(out_dir, library_dirs)


@tool
def helios_source_search(pattern: str, glob: str = "*.cpp", limit: int = 20) -> dict:
    """Search the Helios C++ source (read-only; $HELIOS_SRC) with a regex, e.g. 'buildWheatPlant|initializeWheat'
    in PlantLibrary.cpp: the rules the parameters cannot change are in the code."""
    from agml_agent import helios_tools as ht
    return ht.source_search(pattern, glob, limit)


@tool(confine=False)
def helios_source_read(path: str, start: int = 1, lines: int = 120) -> dict:
    """Read lines of one Helios source file (path relative to $HELIOS_SRC, as helios_source_search gives it)."""
    from agml_agent import helios_tools as ht
    return ht.source_read(path, start, lines)


def _study_only() -> dict | None:
    """The study session ($AGML_SESSION=study) reads Helios and writes the map; it builds nothing."""
    if os.environ.get("AGML_SESSION") == "study":
        return {"ok": False, "error": "this is the study session: read the Helios source and write the Helios map "
                                      "(helios_map_check); plants are tried and grown in the next session"}
    return None


@tool
def plant_types_check(crop: str) -> dict:
    """(Reader) Check the plant types of a crop, memory/cards/<genus_species>/plant_types.yaml, written in the
    types session before the card: each type (a form the crop is grown in that changes the plant's structure) with
    what sets it apart and a quote from the knowledge base; every other split you found in `considered` with why it
    is not a type. The card must then use exactly these types."""
    from agml_agent import plant_types as pt
    run = runs.active()
    if run is None:
        return {"ok": False, "error": "not in a run (AGML_RUN_DIR is not set)"}
    return pt.check(run, crop, _root() / "kb.sqlite")


@tool
def helios_map_check(crop: str) -> dict:
    """(Builder) Check the Helios map of a crop, memory/sim/<genus_species>/helios_map.yaml: every organ and trait
    on the card is there, each with what Helios does about it, and every source cites a real line of the Helios
    source (a parameter's name must be near the line it cites). The map is given in full to your later sessions."""
    from agml_agent import helios_map as hm
    from agml_agent import helios_tools as ht
    run = runs.active()
    if run is None:
        return {"ok": False, "error": "not in a run (AGML_RUN_DIR is not set)"}
    p = hm.map_path(run, crop)
    return {"map": p.relative_to(run).as_posix(), **hm.check(p, run, ht.helios_src(), ht.build_parameter_names)}


@tool(confine=False)
def helios_build_parameters(model: str) -> dict:
    """(Builder) The build parameters a Helios plant model accepts: per-plant values given when the plant is built
    (buildPlantInstanceFromLibrary(..., build_parameters={...})), structure ones first (tiller_count, trunk_height),
    then organ ones (berry_diameter, panicle_compactness). They are how Helios varies one organ between plants: the
    Helios map lists every one (build_parameters), and organ forms use them where they can."""
    from agml_agent import helios_tools as ht
    names = ht.build_parameter_names(model)
    if names is None:
        return {"ok": False, "error": f"Helios could not list the build parameters of {model!r} (is it a model "
                                      f"in Helios's library?)"}
    return {"ok": True, "model": model, "build_parameters": names}


# ---------------------------------------------------------------- the run: its record and its files

@tool
def run_info() -> dict:
    """The run this server is in ($AGML_RUN_DIR): run.yaml (start memory, crops, agent, KB state) and its folders.
    Inside a run every path is relative to the run folder: memory/vocab (vocabularies), memory/sim (simulation
    links, foundations, prototypes), cards/crops/<family>/<genus_species>.yaml, library/, try/."""
    run = runs.active()
    if run is None:
        return {"ok": False, "error": "not in a run (AGML_RUN_DIR is not set)"}
    return {"ok": True, "run_dir": run.relative_to(runs.ROOT).as_posix(), "run": runs.info(run),
            "files": runs.file_list("", run)["files"]}


@tool
def file_list(path: str = "") -> dict:
    """List the files under a folder of the run (default: the whole run)."""
    return runs.file_list(path)


@tool
def file_read(path: str, start: int = 1, lines: int = 400) -> dict:
    """Read lines of a file in the run (cards, vocabularies, link.yaml, foundation.py, logs)."""
    return runs.file_read(path, start, lines)


@tool
def file_write(path: str, content: str) -> dict:
    """Write (create or replace) a file in the run: a card, a vocabulary file, a terms file, link.yaml,
    foundation.py. run.yaml, traces/, compare/ and jobs/ are the harness's and refused."""
    if err := _growing(path):
        return {"ok": False, "error": err}
    return runs.file_write(path, content)


@tool
def file_edit(path: str, old: str, new: str) -> dict:
    """Replace one exact occurrence of `old` with `new` in a file of the run (refused if `old` is not unique)."""
    if err := _growing(path):
        return {"ok": False, "error": err}
    return runs.file_edit(path, old, new)


def _growing(path: str, jobs=None) -> str | None:
    """A batch job growing from the folder this file is in (the build file and what it reads): a change now would
    make the batch's inputs differ from its plants, so the batch would not be recorded (21 Dec: 1 h 40 min lost)."""
    import shlex
    from agml_agent import helios_tools as ht
    run = runs.active()
    if run is None:
        return None
    p = runs.resolve(path, run)
    rel = p.parent.resolve().relative_to(ht.ROOT).as_posix() if p.parent.resolve().is_relative_to(ht.ROOT) else None
    for j in ht.running(jobs):
        if j.get("kind") == "batch" and rel and rel in shlex.split(j.get("command", "")):
            return (f"batch job {j['job_id']} is growing from {rel} (started {j['started']}); a change to {p.name} now "
                    "would leave the batch unrecorded. Wait for it (job_status with wait) or stop it (job_stop), "
                    "then change the file")
    return None


@tool
def log_add(entry: str) -> dict:
    """Add a dated entry to your own log (logs/<you>.md: reader, builder or reviewer). Only you read it, in this
    session and your later ones; no other agent does. Write after each step that taught you something: what you
    changed and why, what a trial or batch showed, what the reviewer said and what you will do about it, what is
    still open. Short, concrete; it is what you will know next session."""
    return runs.log_add(entry)


@tool
def log_read(chars: int = 20000) -> dict:
    """The end of your own log (logs/<you>.md), written by you in this and earlier sessions."""
    return runs.log_read(chars)


@tool
def card_question(about: str, problem: str) -> dict:
    """(Builder) Ask the reader agent about the card when you believe a row is wrong: no real plant fits it, two
    rows cannot both hold, or a range seems to come from a different kind of plant. about: the trait or row and
    plant type; problem: what you measured or saw and what it conflicts with. The reader checks its sources and
    answers before your next session (it may change the card, which restarts the library). Keep working on the rest
    meanwhile; do not bend the plant out of shape to fit a row you have asked about."""
    return runs.card_question(about, problem)


@tool
def card_answer(question_id: int, answer: str, changed: bool, verdict: str = "") -> dict:
    """(Reader) Answer one of the builder's questions about the card: what the sources say, and whether you changed
    the card (changed=true) or why the row stands. A question about a reviewer fault that stays open also needs a
    verdict: card (the card caused it; you changed it), build (the card does not cause it; the builder must fix
    it) or crop (real plants of this crop look like this; name the source). The reviewer and the builder see it."""
    return runs.card_answer(question_id, answer, changed, verdict=verdict or None)


@tool
def card_questions() -> dict:
    """The builder's questions about the card and the reader's answers so far."""
    return {"questions": runs.card_questions()}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
