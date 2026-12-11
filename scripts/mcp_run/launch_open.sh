#!/usr/bin/env bash
# The MCP-only run with an open model: agml_agent.agent_loop drives a model served by an OpenAI-compatible server
# (vLLM on a RunPod GPU) against the same agml-agent MCP server, run folder, brief and card/library phases as
# launch.sh (Claude). The MCP server, KB and Helios run here; only the model runs remotely.
#
#   OPEN_BASE_URL=https://<pod>-8000.proxy.runpod.net/v1 OPEN_AGENT_KEY=... OPEN_MODEL=Qwen/Qwen3.6-35B-A3B \
#   HOURS=7 scripts/mcp_run/launch_open.sh RUN_ID "Musa acuminata" ["Glycine max" ...]
#
# Sessions per crop: card, then library and notes (one library: Helios as it is, or Python if Helios has no model
# of the crop). After the card and the library
# session the launcher runs check.py itself on the crop's latest library version (the agent's own summary is not
# trusted; earlier versions are listed as superseded);
# on a failure it gives the agent one repair session (REPAIR_TURNS, default 150) and checks again; the card too. Verdicts: traces/check_*.txt.
# HOURS sets a deadline for the whole launcher (default 7, the $10 ceiling on an A100 at $1.39/h); sessions stop
# cleanly before it. MAX_TURNS (default 300) and CONTEXT_CAP (default 100000 tokens) are per session.
# The pod itself is stopped separately (its own timer); this script never creates or stops pods.
set -uo pipefail
cd /home/earl/Documents/agml-harness
RUN_ID=${1:?run id}; shift; CROPS=("$@"); [ ${#CROPS[@]} -gt 0 ] || { echo "name at least one crop"; exit 1; }
: "${OPEN_BASE_URL:?}" "${OPEN_MODEL:?}"
HOURS=${HOURS:-7}; MAX_TURNS=${MAX_TURNS:-300}; REPAIR_TURNS=${REPAIR_TURNS:-150}; CONTEXT_CAP=${CONTEXT_CAP:-100000}
DEADLINE=$(python3 -c "import time; print(time.time() + $HOURS * 3600)")
export HELIOS_SRC=$PWD/sim/helios-src
RUN=runs/$RUN_ID
[ -d "$RUN" ] && { echo "$RUN exists"; exit 1; }
uv run agml-agent-run new "$RUN_ID" --start "${START:-fixed}" --crops "${CROPS[@]}" \
  --agent "$OPEN_MODEL via agml_agent.agent_loop ($OPEN_BASE_URL); MCP tools only" \
  --notes "open-model MCP-only run; compare with runs/mcp-2026-12-10 (Claude) and tag reference-manual-v1" || exit 1
CFG=$RUN/traces/mcp_config.json
cat > "$CFG" <<JSON
{"mcpServers": {"agml": {"command": "uv", "args": ["run", "--directory", "$PWD", "python", "-m", "agml_agent.mcp_server"],
  "env": {"AGML_RUN_DIR": "$PWD/$RUN", "HELIOS_SRC": "$HELIOS_SRC"}}}}
JSON
echo "$OPEN_MODEL at $OPEN_BASE_URL; deadline $(date -d @${DEADLINE%.*} -Is); max turns $MAX_TURNS; context cap $CONTEXT_CAP" \
  | tee "$RUN/traces/open_model.txt"

run_session() {   # phase, the session's own instruction, max turns
  local o="$RUN/traces/agent_${n}_${slug}_$1"
  printf '%s\n\n%s (crop %s of %s; earlier crops'"'"' cards, memory and notes are in the run.)\n' "$base" "$2" "$n" "${#CROPS[@]}" > "$o.prompt.txt"
  echo "== $crop: $1 ($(date -Is))"
  uv run python -m agml_agent.agent_loop --base-url "$OPEN_BASE_URL" --model "$OPEN_MODEL" --mcp-config "$CFG" \
    --prompt-file "$o.prompt.txt" --out "$o.jsonl" --max-turns "$3" --context-cap "$CONTEXT_CAP" \
    --deadline "$DEADLINE" 2> "$o.err"
  echo "   exit $? ($(date -Is)): $(tail -1 "$o.err")"
}
check_card() {   # writes traces/check_<n>_<crop>_<label>.txt: the crop's card must exist and validate
  local f="$RUN/traces/check_${n}_${slug}_$1.txt" cards rc=0
  cards=$(grep -rlE "accepted_name: *[\"']?$crop" "$RUN/cards/crops" --include='*.yaml' 2>/dev/null | sort)
  { echo "independent check after $1 ($(date -Is))"
    if [ -z "$cards" ]; then echo "no card of $crop in cards/crops"; rc=1; fi
    for c in $cards; do
      uv run python -m agml_agent.cards validate "$c" --vocab "$RUN/memory/vocab" --kb kb/kb.sqlite 2>&1 | tail -15
      uv run python -m agml_agent.cards validate "$c" --vocab "$RUN/memory/vocab" --kb kb/kb.sqlite > /dev/null 2>&1 || rc=1
    done
    echo "verdict: $([ $rc = 0 ] && echo PASS || echo FAIL)"; } > "$f"
  echo "   check $1: $(tail -1 "$f")"
  return $rc
}
check_crop() {   # writes traces/check_<n>_<crop>_<label>.txt; judges the crop's latest version; fails if it fails or is missing
  local f="$RUN/traces/check_${n}_${slug}_$1.txt" dirs rc=0
  dirs=$(find -L "$RUN/library" -mindepth 2 -maxdepth 2 -type d -name "$slug" 2>/dev/null | sort)
  { echo "independent check after $1 ($(date -Is))"
    if [ -z "$dirs" ] || ! find -L $dirs -name manifest.yaml -not -path "*/.*.old/*" | grep -q .; then
      echo "no library of $crop yet"; rc=1
    else   # rebuilds 3 plants: hashes alone can be rewritten
      out=$(sim/.venv-helios/bin/python sim/library/check.py --latest --rebuild 3 $dirs 2>&1) || rc=1
      echo "$out" | tr '\r' '\n' | grep -v "^plant \|^writing\|^note:\|Advancing time\|^ *$"
    fi
    echo "verdict: $([ $rc = 0 ] && echo PASS || echo FAIL)"; } > "$f"
  echo "   check $1: $(tail -1 "$f")"
  return $rc
}

n=0
for crop in "${CROPS[@]}"; do
  n=$((n + 1)); slug=$(echo "$crop" | tr 'A-Z ' 'a-z_')
  base=$(sed -e "s/{run_id}/$RUN_ID/g" -e "s/{crops}/$crop/g" scripts/mcp_run/brief/BRIEF.md)
  for phase in card library; do
    case $phase in
      card) say="This session: $crop, step 1 only (the card; terms the vocabulary lacks go in its new_terms). Stop when the card validates." ;;
      library) say="This session: $crop, step 2 (the build file and the library: Helios as it is if Helios has a model of the crop, else the crop's shoots defined with Helios's shoot model) and step 3 (notes). The card is done: read it and memory/ first. Stop when the final library is checked, you have looked at it with library_view, and the notes are written." ;;
    esac
    run_session "$phase" "$say" "$MAX_TURNS"
    if [ "$phase" = card ]; then
      if ! check_card card; then
        run_session card_repair "This session: repair only. The run's independent check of the card found:
$(cat "$RUN/traces/check_${n}_${slug}_card.txt")
Make $crop's card in cards/crops/<family>/ validate (validate_card), and delete any test or placeholder files you made under cards/. Do not start other work." $REPAIR_TURNS
        check_card card_after_repair
      fi
      continue
    fi
    # independent check of every library of this crop, after the agent's last edit
    if ! check_crop "$phase"; then
      run_session "${phase}_repair" "This session: repair only. The run's independent check after the $phase session found:
$(cat "$RUN/traces/check_${n}_${slug}_$phase.txt")
Make $crop's latest library version pass library_check (library_refresh when the plants did not change, else build the next version, e.g. v1b), look at its renders, and say in notes/ which version is final. Do not start other work." $REPAIR_TURNS
      check_crop "${phase}_after_repair"
    fi
    python3 -c "import time,sys; sys.exit(time.time() > $DEADLINE)" || { echo "DEADLINE reached"; break 2; }
  done
done
uv run agml-agent-run compare "$RUN" > /dev/null && echo "compare: $RUN/compare/compare.md"
