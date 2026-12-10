#!/usr/bin/env bash
# The MCP-only run of the reference set (task #20): Claude Code headless, with no built-in tools (no shell, files,
# web or subagents) and only the agml-agent MCP server, inside a run folder (AGML_RUN_DIR) so it cannot read the
# shared cards and libraries it is scored against. One session per crop, in the manual order, in the same run, so
# the run's memory (vocab, sim prototypes) grows from crop to crop as the shared memory did.
#
#   scripts/mcp_run/launch.sh RUN_ID [MODEL]          e.g. scripts/mcp_run/launch.sh mcp-2026-12-10
#   then: uv run agml-agent-run compare runs/RUN_ID
#
# Auth: ANTHROPIC_API_KEY is unset for the sessions, so they run on the claude.ai login (user's choice, 2026-12-09).
#
# Records: runs/RUN_ID/traces/mcp.jsonl (every tool call, from the server), traces/agent_<n>_<crop>.jsonl (the
# session's stream: messages, tool calls, results, usage), run.yaml (start memory, KB hash, git, Helios source).
set -uo pipefail
cd /home/earl/Documents/agml-harness
RUN_ID=${1:?run id}; MODEL=${2:-claude-opus-5-5}
CROPS=("Triticum aestivum" "Glycine max" "Musa acuminata")
export HELIOS_SRC=$PWD/sim/helios-src
RUN=runs/$RUN_ID

uv run agml-agent-run new "$RUN_ID" --start seed --crops "${CROPS[@]}" \
  --agent "$MODEL via claude -p; MCP tools only (no built-in tools)" \
  --notes "MCP-only rerun of the reference set; answer key: tag reference-manual-v1" || exit 1

CFG=$RUN/traces/mcp_config.json
cat > "$CFG" <<JSON
{"mcpServers": {"agml": {"command": "uv", "args": ["run", "--directory", "$PWD", "python", "-m", "agml_agent.mcp_server"],
  "env": {"AGML_RUN_DIR": "$PWD/$RUN", "HELIOS_SRC": "$HELIOS_SRC"}}}}
JSON

n=0
for crop in "${CROPS[@]}"; do
  n=$((n + 1)); slug=$(echo "$crop" | tr 'A-Z ' 'a-z_')
  prompt=$(sed -e "s/{run_id}/$RUN_ID/g" -e "s/{crops}/$crop/g" scripts/mcp_run/brief/TASK.md)
  prompt+=$'\n\n'"This session: $crop only (crop $n of ${#CROPS[@]}). Earlier crops' cards, memory and notes are in the run."
  echo "== $crop ($(date -Is))"
  env -u ANTHROPIC_API_KEY claude -p "$prompt" --model "$MODEL" --tools "" --strict-mcp-config --mcp-config "$CFG" \
    --allowedTools "mcp__agml" --output-format stream-json --verbose \
    < /dev/null > "$RUN/traces/agent_${n}_${slug}.jsonl" 2> "$RUN/traces/agent_${n}_${slug}.err"
  echo "   exit $? ($(date -Is))"
done
uv run agml-agent-run compare "$RUN" > /dev/null && echo "compare: $RUN/compare/compare.md"
