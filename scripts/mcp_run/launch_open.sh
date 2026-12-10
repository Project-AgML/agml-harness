#!/usr/bin/env bash
# The MCP-only run with an open model: agml_agent.agent_loop drives a model served by an OpenAI-compatible server
# (vLLM on a RunPod GPU) against the same agml-agent MCP server, run folder, brief and card/library phases as
# launch.sh (Claude). The MCP server, KB and Helios run here; only the model runs remotely.
#
#   OPEN_BASE_URL=https://<pod>-8000.proxy.runpod.net/v1 OPEN_AGENT_KEY=... OPEN_MODEL=Qwen/Qwen3.6-35B-A3B \
#   HOURS=7 scripts/mcp_run/launch_open.sh RUN_ID "Musa acuminata" ["Glycine max" ...]
#
# HOURS sets a deadline for the whole launcher (default 7, the $10 ceiling on an A100 at $1.39/h); sessions stop
# cleanly before it. MAX_TURNS (default 300) and CONTEXT_CAP (default 100000 tokens) are per session.
# The pod itself is stopped separately (its own timer); this script never creates or stops pods.
set -uo pipefail
cd /home/earl/Documents/agml-harness
RUN_ID=${1:?run id}; shift; CROPS=("$@"); [ ${#CROPS[@]} -gt 0 ] || { echo "name at least one crop"; exit 1; }
: "${OPEN_BASE_URL:?}" "${OPEN_MODEL:?}"
HOURS=${HOURS:-7}; MAX_TURNS=${MAX_TURNS:-300}; CONTEXT_CAP=${CONTEXT_CAP:-100000}
DEADLINE=$(python3 -c "import time; print(time.time() + $HOURS * 3600)")
export HELIOS_SRC=$PWD/sim/helios-src
RUN=runs/$RUN_ID
[ -d "$RUN" ] && { echo "$RUN exists"; exit 1; }
uv run agml-agent-run new "$RUN_ID" --start seed --crops "${CROPS[@]}" \
  --agent "$OPEN_MODEL via agml_agent.agent_loop ($OPEN_BASE_URL); MCP tools only" \
  --notes "open-model MCP-only run; compare with runs/mcp-2026-12-10 (Claude) and tag reference-manual-v1" || exit 1
CFG=$RUN/traces/mcp_config.json
cat > "$CFG" <<JSON
{"mcpServers": {"agml": {"command": "uv", "args": ["run", "--directory", "$PWD", "python", "-m", "agml_agent.mcp_server"],
  "env": {"AGML_RUN_DIR": "$PWD/$RUN", "HELIOS_SRC": "$HELIOS_SRC"}}}}
JSON
echo "$OPEN_MODEL at $OPEN_BASE_URL; deadline $(date -d @${DEADLINE%.*} -Is); max turns $MAX_TURNS; context cap $CONTEXT_CAP" \
  | tee "$RUN/traces/open_model.txt"

n=0
for crop in "${CROPS[@]}"; do
  n=$((n + 1)); slug=$(echo "$crop" | tr 'A-Z ' 'a-z_')
  base=$(sed -e "s/{run_id}/$RUN_ID/g" -e "s/{crops}/$crop/g" scripts/mcp_run/brief/TASK.md)
  for phase in card library; do
    if [ "$phase" = card ]; then
      say="This session: $crop, step 1 only (the card and the vocabulary it needs). Stop when the card validates."
    else
      say="This session: $crop, steps 2 and 3 (link, foundation, trial plants, the 50-plant library, its checks, the report and notes). The card is done: read it and memory/ first."
    fi
    o="$RUN/traces/agent_${n}_${slug}_$phase"
    printf '%s\n\n%s (crop %s of %s; earlier crops'"'"' cards, memory and notes are in the run.)\n' "$base" "$say" "$n" "${#CROPS[@]}" > "$o.prompt.txt"
    echo "== $crop: $phase ($(date -Is))"
    uv run python -m agml_agent.agent_loop --base-url "$OPEN_BASE_URL" --model "$OPEN_MODEL" --mcp-config "$CFG" \
      --prompt-file "$o.prompt.txt" --out "$o.jsonl" --max-turns "$MAX_TURNS" --context-cap "$CONTEXT_CAP" \
      --deadline "$DEADLINE" 2> "$o.err"
    echo "   exit $? ($(date -Is)): $(tail -1 "$o.err")"
    python3 -c "import time,sys; sys.exit(time.time() > $DEADLINE)" || { echo "DEADLINE reached"; break 2; }
  done
done
uv run agml-agent-run compare "$RUN" > /dev/null && echo "compare: $RUN/compare/compare.md"
