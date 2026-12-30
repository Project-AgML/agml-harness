#!/usr/bin/env bash
# Make a workspace for an agent working with the viewer: runs/viewer-<name>/ with a temporary copy of a library (an
# agent run's, or a saved custom version), its card, plant types and build folder (the source is only read), and print
# the commands that connect Claude Code to the three MCP servers (agml with the viewer's own job folder, workshop,
# viewer). The copy is temporary (user, 29 Dec): edits saved from it become a version of a custom library
# (runs/custom-<name>/, listed among the libraries); the workspace itself is deleted at the end of the session (the
# viewer stopping, or `workspace.sh end <name>`), saved or not. workspace.yaml marks it so.
#   viewer/helios/workspace.sh <name> <run id>        e.g. workspace.sh run13 open-deepseek-flash-2026-12-28-wheat-stages13
#   viewer/helios/workspace.sh <name> custom-<name>   a copy of a custom library's versions
#   viewer/helios/workspace.sh end <name>             delete the workspace now
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ "${1:-}" = end ]; then
  ws=runs/viewer-${2:?name}
  grep -qx "temporary: true" "$ws/workspace.yaml" 2>/dev/null || { echo "$ws is not a temporary workspace"; exit 1; }
  rm -rf -- "$ws" "sim/out/$ws" "sim/out/viewer/meshes/$ws"
  echo "deleted $ws (saved versions stay in runs/custom-*)"; exit 0
fi
name=${1:?name}; run=${2:?run id}
src=runs/$run; ws=runs/viewer-$name
[ -d "$src/library" ] || { echo "no library in $src"; exit 1; }
[ ! -e "$ws" ] || { echo "$ws exists"; exit 1; }
if [ -f "$src/run.yaml" ]; then
  mapfile -t crops < <(python3 -c "import sys, yaml; [print(c if isinstance(c, str) else c.get('name')) for c in yaml.safe_load(open(sys.argv[1]))['crops']]" "$src/run.yaml")
else      # a custom library: its species folders
  mapfile -t crops < <(find "$src/library" -mindepth 2 -maxdepth 2 -type d -printf '%f\n' | sed 's/_/ /; s/^./\U&/' | sort -u)
fi
uv run agml-agent-run new "viewer-$name" --start fixed --crops "${crops[@]}" \
  --notes "viewer workspace: a copy of $run's library, card and build folder; not an agent run of the loop"
for d in library cards memory/cards memory/sim; do
  [ -e "$src/$d" ] && { mkdir -p "$ws/$d"; cp -a "$src/$d/." "$ws/$d/"; }     # its contents: "new" made the folder
done
mkdir -p "$ws/code" "$ws/out"
printf 'temporary: true\nsource: %s\nmade: %s\nnote: deleted at the end of the session; saved edits become versions in runs/custom-*\n' \
  "$src" "$(date -Iseconds)" > "$ws/workspace.yaml"
[ -d "sim/out/$src/library" ] && { mkdir -p "sim/out/$ws/library"; cp -al "sim/out/$src/library/." "sim/out/$ws/library/"; }   # pictures, linked
cp viewer/helios/WORKSHOP.md "$ws/WORKSHOP.md"          # the agent's guide, where its file_read can reach it
( cd "$src" && find library cards memory/cards memory/sim -type f -exec sha256sum {} + ) > "$ws/copied_from_$run.sha256"
echo "copied from $src (sha256 of each file: $ws/copied_from_$run.sha256)"
py=$PWD/viewer/.venv/bin/python
cat <<EOM

Connect Claude Code (run in this repository):
  claude mcp add agml-work -e AGML_RUN_DIR=$ws -- $py $PWD/viewer/helios/agml_server.py
  claude mcp add agml-workshop -e AGML_RUN_DIR=$ws -- $py $PWD/viewer/helios/workshop.py
  claude mcp add --transport http agml-viewer http://127.0.0.1:8504/mcp
The workshop server tells the agent to work through these tools and to read WORKSHOP.md first.
EOM
