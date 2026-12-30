"""The agml MCP server for an agent working with the viewer: the same server and tools an agent run uses, with its
Helios jobs in the viewer's own folder (sim/out/viewer/jobs). Jobs there never refuse, or are refused by, a run's
jobs (sim/out/jobs), so the viewer can be used while a run goes on (user, 28 Dec); one job at a time among them.

    AGML_RUN_DIR=runs/viewer-<name> viewer/.venv/bin/python viewer/helios/agml_server.py

AGML_RUN_DIR is a workspace (made by workspace.sh), never an agent run of the loop. It follows the session's current
workspace (current.py: the viewer's open_workspace), so the server needs no restart when one is opened. Nothing in src/ is changed:
helios_tools reads its JOBS at every call, so setting it here is enough."""

import sys
from pathlib import Path

from agml_agent import helios_tools as ht

ht.JOBS = ht.ROOT / "sim/out/viewer/jobs"

from agml_agent import mcp_server, runs  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # current.py beside this file, however it is loaded
import current  # noqa: E402  (viewer/helios/current.py: the session's workspace, opened by the viewer)

_active = runs.active


def active():
    """The run folder of every call: the session's current workspace (current.follow), read anew each time."""
    current.follow()
    return _active()


runs.active = active        # mcp_server and runs call runs.active() at every call

if __name__ == "__main__":
    mcp_server.main()
