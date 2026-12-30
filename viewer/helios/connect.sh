#!/usr/bin/env bash
# Register the viewer's three MCP servers with Claude Code for this project, once (user, 30 Dec: Claude Code on the
# subscription is the agent, no API key). No workspace is given: the workshop servers follow the one the viewer's
# open_workspace opens (current.py). Start the viewer (cd viewer && uv run agml-viewer) before using them.
#   viewer/helios/connect.sh        then start a new Claude Code session in this repository
set -euo pipefail
cd "$(dirname "$0")/../.."
py=$PWD/viewer/.venv/bin/python
for s in agml-work agml-workshop agml-viewer; do claude mcp remove "$s" >/dev/null 2>&1 || true; done
claude mcp add agml-work -- "$py" "$PWD/viewer/helios/agml_server.py" >/dev/null
claude mcp add agml-workshop -- "$py" "$PWD/viewer/helios/workshop.py" >/dev/null
claude mcp add --transport http agml-viewer http://127.0.0.1:8504/mcp >/dev/null
echo "agml-work, agml-workshop and agml-viewer registered. Start the viewer, then a new Claude Code session:"
echo "  cd viewer && uv run agml-viewer          (in one terminal)"
echo "  claude                                   (in another, in this repository)"
