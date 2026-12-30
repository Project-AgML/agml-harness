#!/usr/bin/env bash
# Point Claude Code's agml-work and agml-workshop servers (this project) at another workspace runs/viewer-<name>/.
#   viewer/helios/use_workspace.sh run12-b       then start a new Claude Code session
set -euo pipefail
cd "$(dirname "$0")/../.."
ws=$PWD/runs/viewer-${1:?name}
[ -d "$ws" ] || { echo "no workspace $ws (make it with workspace.sh)"; exit 1; }
py=$PWD/viewer/.venv/bin/python
for s in agml-work agml-workshop; do claude mcp remove "$s" >/dev/null 2>&1 || true; done
claude mcp add agml-work -e AGML_RUN_DIR="$ws" -- "$py" "$PWD/viewer/helios/agml_server.py" >/dev/null
claude mcp add agml-workshop -e AGML_RUN_DIR="$ws" -- "$py" "$PWD/viewer/helios/workshop.py" >/dev/null
echo "agml-work and agml-workshop now use $ws; start a new Claude Code session:"
echo "  env -u ANTHROPIC_API_KEY claude --disallowedTools Bash Edit Write"
