#!/usr/bin/env bash
# The MCP-only run of the reference set (task #20): Claude Code headless, with no built-in tools (no shell, files,
# web or subagents) and only the agml-agent MCP server, inside a run folder (AGML_RUN_DIR) so it cannot read the
# shared cards and libraries it is scored against. One session per crop, in the manual order, in the same run, so
# the run's memory (vocab, sim prototypes) grows from crop to crop as the shared memory did.
#
#   scripts/mcp_run/launch.sh RUN_ID [MODEL]          e.g. scripts/mcp_run/launch.sh mcp-2026-12-10
#   then: uv run agml-agent-run compare runs/RUN_ID
#   resume after a stop (e.g. a usage limit): START_AT=<crop number> [RESUME=<that crop's session id>] launch.sh RUN_ID
#     the run folder is reused; with RESUME the crop's own session continues (claude --resume), else it starts anew
#
# Auth: ANTHROPIC_API_KEY is unset for the sessions, so they run on the claude.ai login (user's choice, 2026-12-09).
#
# Each crop runs as two sessions (card, then library), each with its context capped at AUTOCOMPACT tokens
# (default 100k; the 1M default window let every turn re-read 100-150k tokens). A usage limit stops the launcher.
#
# Records: runs/RUN_ID/traces/mcp.jsonl (every tool call, from the server), traces/agent_<n>_<crop>.jsonl (the
# session's stream: messages, tool calls, results, usage), run.yaml (start memory, KB hash, git, Helios source).
set -uo pipefail
cd /home/earl/Documents/agml-harness
RUN_ID=${1:?run id}; MODEL=${2:-claude-opus-5-5}; AUTOCOMPACT=${AUTOCOMPACT:-100000}   # context cap per session
CROPS=("Triticum aestivum" "Glycine max" "Musa acuminata")
export HELIOS_SRC=$PWD/sim/helios-src
RUN=runs/$RUN_ID

START_AT=${START_AT:-1}; RESUME=${RESUME:-}
if [ -d "$RUN" ]; then
  [ "$START_AT" -gt 1 ] || [ -n "$RESUME" ] || { echo "$RUN exists; set START_AT/RESUME to continue it"; exit 1; }
  echo "continuing $RUN at crop $START_AT${RESUME:+ (resuming session $RESUME)} ($(date -Is))" | tee -a "$RUN/traces/resumes.log"
else
  uv run agml-agent-run new "$RUN_ID" --start "${START:-fixed}" --crops "${CROPS[@]}" \
    --agent "$MODEL via claude -p; MCP tools only (no built-in tools)" \
    --notes "MCP-only rerun of the reference set; answer key: tag reference-manual-v1" || exit 1
fi

CFG=$RUN/traces/mcp_config.json
cat > "$CFG" <<JSON
{"mcpServers": {"agml": {"command": "uv", "args": ["run", "--directory", "$PWD", "python", "-m", "agml_agent.mcp_server"],
  "env": {"AGML_RUN_DIR": "$PWD/$RUN", "HELIOS_SRC": "$HELIOS_SRC"}}}}
JSON

n=0
for crop in "${CROPS[@]}"; do
  n=$((n + 1)); slug=$(echo "$crop" | tr 'A-Z ' 'a-z_')
  [ "$n" -lt "$START_AT" ] && continue
  out="$RUN/traces/agent_${n}_${slug}"; [ -e "$out.jsonl" ] && out="${out}_$(date +%H%M%S)"   # keep earlier attempts
  if [ "$n" -eq "$START_AT" ] && [ -n "$RESUME" ]; then
    echo "== $crop, resuming $RESUME ($(date -Is))"
    env -u ANTHROPIC_API_KEY claude -p "The session stopped (a usage limit). Continue the task where you left off: check what is already in the run first." \
      --resume "$RESUME" --model "$MODEL" --tools "" --strict-mcp-config --mcp-config "$CFG" \
      --allowedTools "mcp__agml" --autocompact "$AUTOCOMPACT" --output-format stream-json --verbose < /dev/null > "$out.jsonl" 2> "$out.err"
    echo "   exit $? ($(date -Is))"
    continue
  fi
  base=$(sed -e "s/{run_id}/$RUN_ID/g" -e "s/{crops}/$crop/g" scripts/mcp_run/brief/BRIEF.md)
  for phase in card library; do
    if [ "$phase" = card ]; then
      say="This session: $crop, step 1 only (the card; terms the vocabulary lacks go in its new_terms). Stop when the card validates."
    else
      say="This session: $crop, steps 2 and 3 (the build file, trial plants, the 50-plant library, its checks, library_view of the final version, the report and notes). The card is done: read it and memory/ first."
    fi
    prompt="$base"$'\n\n'"$say (crop $n of ${#CROPS[@]}; earlier crops' cards, memory and notes are in the run.)"
    o="${out}_$phase"
    echo "== $crop: $phase ($(date -Is))"
    env -u ANTHROPIC_API_KEY claude -p "$prompt" --model "$MODEL" --tools "" --strict-mcp-config --mcp-config "$CFG" \
      --allowedTools "mcp__agml" --autocompact "$AUTOCOMPACT" --output-format stream-json --verbose \
      < /dev/null > "$o.jsonl" 2> "$o.err"
    rc=$?; echo "   exit $rc ($(date -Is))"
    grep -q '"api_error":"usage_limit_reached"' "$o.jsonl" && { echo "USAGE LIMIT: stop; resume with START_AT=$n RESUME=<session>"; exit 2; }
  done
  continue
done
uv run agml-agent-run compare "$RUN" > /dev/null && echo "compare: $RUN/compare/compare.md"
