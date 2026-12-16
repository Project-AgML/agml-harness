"""
reviewer_server.py: the reviewer agent as an MCP server of its own, so the builder can ask it at any time whether its
plants look like the crop (plant_review), not only once a library is done.

It is a separate server from agml_agent.mcp_server because it holds the reviewer's API key (REVIEWER_API_KEY), which
the builder's server and the builder's code never see: agent_loop gives this server the REVIEWER_* variables and
nothing else secret; the plants it reviews are rebuilt by batch.py review-set in an environment without keys. The
reviewer keeps its own log (logs/reviewer.jsonl, reviewer.py); the builder gets the review as the tool's answer.

    AGML_RUN_DIR=runs/<id> REVIEWER_API_KEY=... uv run python -m agml_agent.reviewer_server

PLANT_REVIEW_MAX (default 12): calls allowed per server, i.e. per session (each review costs a few cents of the
reviewer model).
"""

from __future__ import annotations

import os
import time

from mcp.server.mcpserver import MCPServer

from agml_agent import runs

mcp = MCPServer("agml-reviewer")
CALLS = {"n": 0}


def plant_review_impl(library_dir: str, plants: list[int] | None = None, review=None) -> dict:
    """The tool's body (tests pass `review`, a fake of reviewer.review_plants)."""
    run = runs.active()
    if run is not None:
        if err := runs.check_paths({"library_dir": library_dir}, run):
            return {"ok": False, "error": err}
        library_dir = runs.repo_path(library_dir, run)
    cap = int(os.environ.get("PLANT_REVIEW_MAX", "12"))
    if CALLS["n"] >= cap:
        return {"ok": False, "error": f"plant_review allows {cap} calls per session; this session has used them"}
    CALLS["n"] += 1
    if review is None:
        from agml_agent import reviewer
        review = reviewer.review_plants
    out = review(library_dir, plants)
    return {"ok": True, "calls_left": cap - CALLS["n"], **out}


@mcp.tool()
def plant_review(library_dir: str, plants: list[int] | None = None) -> dict:
    """Ask the reviewer agent (an independent vision model, not you) to look at up to 4 plants of a trial (try/...)
    or a library, each alone at every scale: from the side, from above, beside its neighbours, a close-up of the main
    organ and its main shoot alone. It grades each view and plant possible / unusual / doubtful / wrong, says why,
    names faults, and says whether the faults it named before are fixed or still there. Use it on a trial before you
    grow batches and after each change meant to fix a fault: whether the plants look like the crop is what decides
    the library, not the numbers alone. The plants are rebuilt from the current build file (about a minute each)."""
    t0 = time.perf_counter()
    args = {"library_dir": library_dir, "plants": plants}
    result, error = None, None
    try:
        result = plant_review_impl(library_dir, plants)
        return result
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        result = {"ok": False, "error": error}
        return result
    finally:
        try:
            runs.trace("plant_review", args, result, error, (time.perf_counter() - t0) * 1000)
        except Exception:
            pass


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
