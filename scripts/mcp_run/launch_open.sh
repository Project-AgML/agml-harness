#!/usr/bin/env bash
# The MCP-only run with an open model: agml_agent.agent_loop drives a model served by an OpenAI-compatible server
# (vLLM on a RunPod GPU) against the same agml-agent MCP server, run folder, brief and card/library phases as
# launch.sh (Claude). The MCP server, KB and Helios run here; only the model runs remotely.
#
#   OPEN_BASE_URL=https://<pod>-8000.proxy.runpod.net/v1 OPEN_AGENT_KEY=... OPEN_MODEL=Qwen/Qwen3.6-35B-A3B \
#   HOURS=7 scripts/mcp_run/launch_open.sh RUN_ID "Musa acuminata" ["Glycine max" ...]
#
# The loop per crop, with the PI's names (Earles & Bailey, grapevines, Dec 2026): the reader agent writes the crop
# card (session "read"; checked, one "read_fix" session if it fails); the builder agent writes the build file and grows
# the library in batches: grow, measure, compare (session "grow": library_batch, library_coverage); then the launcher
# checks it (check.py: kept plants inside their ranges, rebuilds 3) and the reviewer agent reviews it (views at every
# scale, hidden test plants, blind naming, what is missing); a failed check or review goes back to the builder as a
# "fix" session, up to FIX_ROUNDS (default 2) times, each checked and reviewed again. Verdicts: traces/check_*.txt,
# reviews: traces/review_*.json. Before each check, a library whose build file or card changed after its last
# batch (the session ended on an edit) gets one batch per plant type grown by the launcher (batch.py finish,
# FINISH_N plants each, default 100; no agent turns). The reviewer reviews every round whether or not the check passed (how the plants
# look decides the library, not the numbers alone); the builder can also ask it any time (plant_review, the
# `reviewer` MCP server, which alone holds the reviewer's key).
# Each agent keeps its own log (logs/reader.md, logs/builder.md, logs/reviewer.jsonl), never merged: a session is told
# which agent it is (agent_loop --role) and starts with the end of that agent's log; an agent cannot read another's.
# What passes between agents is the hand-off: the card, and the reviewer's review and still-open faults to the builder.
# The builder may question the card (card_question: a row no real plant fits); before each fix session the reader
# answers open questions in a session of its own ("read_answer<k>": card_answer, changing the card with sources if a
# row is wrong), the card is checked again, and the answers go to the builder.
# Types (added 2026-12-17, after the 17 Dec run merged tall and semi-dwarf wheat): the reader first has a session of
# its own ("types") to choose the crop's plant types, memory/cards/<genus_species>/plant_types.yaml, each with a quote
# from the knowledge base, and every other split it found under considered with why it is not a type (the MCP server
# refuses card writes in it). Checked (traces/check_<n>_<crop>_types.txt; one types_fix session if it fails); the card
# session is given the list and the card must use exactly these types (validate_card and check_card enforce it).
# Study (added 2026-12-17): between read and grow the builder has a session of its own ("study") to read the Helios
# source and write the Helios map, memory/sim/<genus_species>/helios_map.yaml (agml_agent.helios_map: every organ and
# trait on the card with what Helios does about it, each claim citing a line of Helios source); it builds nothing
# (the MCP server refuses plant_try and library_batch in it). The map is checked (traces/check_<n>_<crop>_study.txt;
# one study_fix session if it fails) and given in full to every later builder session.
# Best round (added 2026-12-17): after each check and review the launcher records the round's build file and result
# (memory/sim/<genus_species>/rounds/, agml_agent.rounds). When a round is worse than the best so far (the reviewer
# passed fewer library plants), the best build file is put back, its library re-assembled from its batches, and the
# next session told; at the end the crop's library is the best round's (traces/best_<n>_<crop>.txt).
# HOURS sets a deadline for the whole launcher (default 7, the $10 ceiling on an A100 at $1.39/h); sessions stop
# cleanly before it. MAX_TURNS (default 400), FIX_TURNS (default 150) and CONTEXT_CAP (default 500000 tokens) are
# per session.
# Reminders: every REMIND_EVERY turns (default 50; 0 turns them off) a grow session that has not yet called
# plant_try, library_batch, library_coverage and library_view (a fix: library_batch, library_check, library_view) is
# told which are missing and how many turns are left (agent_loop --milestones).
# The pod itself is stopped separately (its own timer); this script never creates or stops pods.
#
# A per-token API instead of a pod (DeepSeek):
#   OPEN_BASE_URL=https://api.deepseek.com OPEN_MODEL=deepseek-flash OPEN_AGENT_KEY=... \
#   PRICES=0.006,0.3,1.2 BUDGET=8 OPEN_ARGS="--reasoning-back --max-tokens 32768" scripts/mcp_run/launch_open.sh ...
# PRICES (USD per million tokens: cached input, uncached input, output) and BUDGET (USD for the whole run): each
# session gets what is left of the budget (from the earlier sessions' traces) and stops cleanly when it is spent.
# OPEN_ARGS go to agent_loop as they are (--reasoning-back, --no-images for a text-only model, --max-tokens).
# The reviewer (agml_agent.reviewer): a vision model that is not the builder. REVIEWER_API_KEY (and REVIEWER_BASE_URL,
# REVIEWER_MODEL; default DeepSeek Flash; the older JUDGE_* names work too); REVIEW=0 skips it. The key stays in this
# script: the agent's MCP server and its builds get an environment without keys. Its cost counts in BUDGET (28 Dec):
# every reviewer call goes in logs/reviewer_cost.jsonl (priced at REVIEWER_PRICES, default PRICES), and each session's
# budget holds back REVIEW_HOLD (default $0.6, about one round's review) so the review after it fits.
# BALANCE_FLOOR (DeepSeek only): the account balance (api.deepseek.com/user/balance) must stay above it: each session's
# budget is cut to what the balance allows, the reviewer is skipped when less than REVIEW_RESERVE ($0.2) is left, and a
# crop is not started when the balance is less than one crop's cost (CROP_EST, default: the dearest crop done so far)
# above the floor. RESUME=1 continues an existing run: sessions with a result and checks already written are kept.
# ORGAN_VIEW=0 (a new run): the builder's organ-coloured view (library_view organs) is off; written into the run's
# traces/mcp_config.json, which a resumed run keeps, and the brief's sentence about it is left out.
# STOP_AFTER=read: stop after the reader's types and card sessions and their checks, so a person can review the
# card before the builder starts; the same run goes on with RESUME=1 (the reader's sessions are kept).
# RECHECK=1 (with RESUME=1 and more FIX_ROUNDS): the first fix round not yet run starts from a new check and review of
# the library as it is now (after a card fix or a regrow outside the rounds), not from the last round's check.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN_ID=${1:?run id}; shift; CROPS=("$@"); [ ${#CROPS[@]} -gt 0 ] || { echo "name at least one crop"; exit 1; }
: "${OPEN_BASE_URL:?}" "${OPEN_MODEL:?}"
HOURS=${HOURS:-7}; PRICES=${PRICES:-}; BUDGET=${BUDGET:-}; OPEN_ARGS=${OPEN_ARGS:-}; MAX_TURNS=${MAX_TURNS:-400}; REMIND_EVERY=${REMIND_EVERY:-50}; FIX_TURNS=${FIX_TURNS:-150}; FIX_ROUNDS=${FIX_ROUNDS:-2}; CONTEXT_CAP=${CONTEXT_CAP:-500000}; CARRY=${CARRY:-1}; FIX_AFTER_PASS=${FIX_AFTER_PASS:-0}; FINISH_N=${FINISH_N:-100}
DEADLINE=$(python3 -c "import time; print(time.time() + $HOURS * 3600)")
[ -n "$BUDGET" ] && [ -z "$PRICES" ] && { echo "BUDGET needs PRICES"; exit 1; }
REVIEW=${REVIEW:-${JUDGE:-1}}; export REVIEWER_API_KEY=${REVIEWER_API_KEY:-${JUDGE_API_KEY:-}}
export LIBRARY_STAGE=${STAGE:-}   # the growth stage the library shows (e.g. ripening): told to the builder (brief) and the reviewer
# STAGES (28 Dec, e.g. 1-9): each library plant grown through these BBCH stages, the same plant at every stage; the
# card check, the batches, the check and the reviewer (stage strips, blind stage test) all read LIBRARY_STAGES
export LIBRARY_STAGES=${STAGES:-}
[ -n "$LIBRARY_STAGE" ] && [ -n "$LIBRARY_STAGES" ] && { echo "STAGE (one stage) or STAGES (several), not both"; exit 1; }
export REVIEW_ANCHOR=${REVIEW_ANCHOR:-1}   # Helios's own plant as the reviewer's standard (on unless set to 0; recorded below)
[ "$REVIEW" = 1 ] && : "${REVIEWER_API_KEY:?REVIEWER_API_KEY (or REVIEW=0)}"
spent() {   # USD spent so far in this run: the sessions' result events, and the reviewer's calls (its cost ledger)
  python3 -c "
import json, glob, os, sys
t = 0.0
for f in glob.glob(sys.argv[1] + '/traces/agent_*.jsonl'):
    for l in open(f):
        e = json.loads(l)
        if e.get('type') == 'result': t += (e.get('usage') or {}).get('cost_usd', 0)
led = sys.argv[1] + '/logs/reviewer_cost.jsonl'
if os.path.exists(led):
    for l in open(led):
        if l.strip(): t += json.loads(l).get('cost_usd') or 0
print(round(t, 4))" "$RUN"
}
export HELIOS_SRC=$PWD/sim/helios-src
RUN=runs/$RUN_ID
RESUME=${RESUME:-0}; RECHECK=${RECHECK:-0}; ORGAN_VIEW=${ORGAN_VIEW:-1}; BALANCE_FLOOR=${BALANCE_FLOOR:-}; REVIEW_RESERVE=${REVIEW_RESERVE:-0.2}; CROP_EST=${CROP_EST:-}
REVIEW_HOLD=${REVIEW_HOLD:-0.6}; [ "$REVIEW" = 1 ] || REVIEW_HOLD=0
export REVIEWER_COST_LOG=$PWD/$RUN/logs/reviewer_cost.jsonl REVIEWER_PRICES=${REVIEWER_PRICES:-$PRICES}   # dir: below
balance() {   # the DeepSeek account balance in USD (the key is read from the environment, never printed)
  OPEN_AGENT_KEY="${OPEN_AGENT_KEY:-}" python3 -c "
import json, os, urllib.request
r = urllib.request.Request('https://api.deepseek.com/user/balance', headers={'Authorization': 'Bearer ' + os.environ['OPEN_AGENT_KEY']})
d = json.load(urllib.request.urlopen(r, timeout=30))
print(sum(float(b['total_balance']) for b in d['balance_infos'] if b['currency'] == 'USD'))"
}
above_floor() {   # USD the balance is above BALANCE_FLOOR (a large number when there is no floor)
  if [ -z "$BALANCE_FLOOR" ]; then echo 1000000; return; fi
  local b; b=$(balance) || { echo 0; return; }   # no balance read: spend nothing
  python3 -c "print(round($b - $BALANCE_FLOOR, 4))"
}
done_session() { [ "$RESUME" = 1 ] && grep -q '"type": "result"' "$1.jsonl" 2>/dev/null; }
if [ "$RESUME" = 1 ]; then
  [ -d "$RUN" ] || { echo "$RUN does not exist (RESUME=1)"; exit 1; }
else
  [ -d "$RUN" ] && { echo "$RUN exists"; exit 1; }
  uv run agml-agent-run new "$RUN_ID" --start "${START:-fixed}" --crops "${CROPS[@]}" \
    --agent "$OPEN_MODEL via agml_agent.agent_loop ($OPEN_BASE_URL); MCP tools only" \
    --notes "open-model MCP-only run" || exit 1
fi
mkdir -p "$RUN/logs"   # the reviewer's cost ledger (REVIEWER_COST_LOG) is written here
CFG=$RUN/traces/mcp_config.json
# no keys in this file: agent_loop gives the reviewer server its REVIEWER_* variables from this script's environment
[ "$RESUME" = 1 ] || cat > "$CFG" <<JSON
{"mcpServers": {"agml": {"command": "uv", "args": ["run", "--directory", "$PWD", "python", "-m", "agml_agent.mcp_server"],
  "env": {"AGML_RUN_DIR": "$PWD/$RUN", "HELIOS_SRC": "$HELIOS_SRC", "AGML_ORGAN_VIEW": "$ORGAN_VIEW"}},
 "reviewer": {"command": "uv", "args": ["run", "--directory", "$PWD", "python", "-m", "agml_agent.reviewer_server"],
  "env": {"AGML_RUN_DIR": "$PWD/$RUN", "HELIOS_SRC": "$HELIOS_SRC"}}}}
JSON
echo "$OPEN_MODEL at $OPEN_BASE_URL; ${PRICES:+prices $PRICES per M (cached,uncached,output); budget \$${BUDGET:-none}; }${OPEN_ARGS:+args $OPEN_ARGS; }deadline $(date -d @${DEADLINE%.*} -Is); reviewer standard (REVIEW_ANCHOR) $REVIEW_ANCHOR; conversations carried (CARRY) $CARRY; stage ${LIBRARY_STAGE:-not set}; fix after a pass (FIX_AFTER_PASS) $FIX_AFTER_PASS; max turns $MAX_TURNS; reminders every $REMIND_EVERY; context cap $CONTEXT_CAP" \
  | tee -a "$RUN/traces/open_model.txt"
[ -n "$BALANCE_FLOOR" ] && echo "balance floor \$$BALANCE_FLOOR; balance now \$$(balance)${RESUME:+; resume=$RESUME}" | tee -a "$RUN/traces/open_model.txt"

own_log() {   # the end of one agent's own log, for the start of its next session (only that agent's)
  local f="$RUN/logs/$1.md"
  [ -s "$f" ] || { echo "(your log, logs/$1.md, is empty: this is your first session)"; return; }
  echo "Your own log (logs/$1.md; only you read it), most recent at the end:"
  tail -c "${LOG_CHARS:-8000}" "$f"
}
run_session() {   # phase, the session's own instruction, max turns, [milestones: tool calls the session must reach]
  local o="$RUN/traces/agent_${n}_${slug}_$1" role=builder servers=agml
  case "$1" in read*|types*) role=reader ;; esac
  case "$1" in study*) ;; *) [ "$role" = builder ] && [ "$REVIEW" = 1 ] && servers=agml,reviewer ;; esac
  if done_session "$o"; then echo "== $crop: $1 done earlier: $(grep '"type": "result"' "$o.jsonl" | tail -1 | cut -c1-160)"; return 0; fi
  # CARRY=1 (25 Dec): each agent's conversation goes on from its previous session (agent_loop --carry-in/out);
  # only the context cap clears it. The first session of an agent gets the brief and its log; later ones only
  # their own instruction, added to the conversation.
  local conv="$RUN/traces/conversation_${n}_${slug}_${role}.json" carry=()
  if [ "$CARRY" = 1 ] && [ -s "$conv" ]; then
    printf '%s (crop %s of %s)\n' "$2" "$n" "${#CROPS[@]}" > "$o.prompt.txt"
    carry=(--carry-in "$conv")
  else
    printf '%s\n\nYou are the %s agent.\n%s\n\n%s (crop %s of %s; earlier crops'"'"' cards, memory and notes are in the run.)\n' \
      "$base" "$role" "$(own_log "$role")" "$2" "$n" "${#CROPS[@]}" > "$o.prompt.txt"
  fi
  [ "$CARRY" = 1 ] && carry+=(--carry-out "$conv")
  local money=()
  if [ -n "$PRICES" ]; then
    money=(--prices "$PRICES")
    if [ -n "$BUDGET" ]; then
      local left; left=$(python3 -c "print(round($BUDGET - $(spent) - $REVIEW_HOLD, 4))")   # the next review fits
      python3 -c "import sys; sys.exit(not $left > 0)" || { echo "== BUDGET spent (\$$(spent) of \$$BUDGET): $1 skipped"; return "$SKIPPED"; }
      local room; room=$(python3 -c "print(round($(above_floor) - $REVIEW_RESERVE, 4))")
      python3 -c "import sys; sys.exit(not $room > 0)" || { echo "== BALANCE at the floor (\$$BALANCE_FLOOR): $1 skipped"; return "$SKIPPED"; }
      left=$(python3 -c "print(min($left, $room))")
      money+=(--budget "$left")
    fi
  fi
  echo "== $crop: $1 ($(date -Is))${BUDGET:+; \$$(spent) of \$$BUDGET spent}"
  # shellcheck disable=SC2086
  uv run python -m agml_agent.agent_loop --base-url "$OPEN_BASE_URL" --model "$OPEN_MODEL" --mcp-config "$CFG" \
    --prompt-file "$o.prompt.txt" --out "$o.jsonl" --max-turns "$3" --context-cap "$CONTEXT_CAP" \
    --deadline "$DEADLINE" "${money[@]}" ${4:+--milestones "$4" --remind-every "$REMIND_EVERY"} \
    --role "$role" --servers "$servers" --session "${1%%_*}" "${carry[@]}" $OPEN_ARGS 2> "$o.err"
  echo "   exit $? ($(date -Is)): $(tail -1 "$o.err")"
}
check_card() {   # writes traces/check_<n>_<crop>_<label>.txt: the crop's card must exist and validate
  local f="$RUN/traces/check_${n}_${slug}_$1.txt" cards rc=0
  if [ "$RESUME" = 1 ] && [ -f "$f" ]; then echo "   check $1 (earlier): $(tail -1 "$f")"; tail -1 "$f" | grep -q PASS; return; fi
  cards=$(grep -rlE "accepted_name: *[\"']?$crop" "$RUN/cards/crops" --include='*.yaml' 2>/dev/null | sort)
  { echo "independent check after $1 ($(date -Is))"
    if [ -z "$cards" ]; then echo "no card of $crop in cards/crops"; rc=1; fi
    for c in $cards; do
      uv run python -m agml_agent.cards validate "$c" --vocab "$RUN/memory/vocab" --kb kb/kb.sqlite --build 2>&1 | tail -15
      uv run python -m agml_agent.cards validate "$c" --vocab "$RUN/memory/vocab" --kb kb/kb.sqlite --build > /dev/null 2>&1 || rc=1
      .venv/bin/python -c "import sys, yaml; from pathlib import Path; from agml_agent import plant_types as pt
e = pt.card_mismatch(yaml.safe_load(open(sys.argv[1])), pt.load(Path(sys.argv[2]), sys.argv[3]))
print('\n'.join(e)); sys.exit(bool(e))" "$c" "$RUN" "$crop" || rc=1
    done
    echo "verdict: $([ $rc = 0 ] && echo PASS || echo FAIL)"; } > "$f"
  echo "   check $1: $(tail -1 "$f")"
  return $rc
}
SKIPPED=3   # run_session's status when the budget or the balance floor skips a session (it otherwise returns 0)
crop_lib() {   # the crop's library: library/<family>/<slug>, or a name below the species (24 Dec: run 6's builder linked
  # the accepted card triticum_aestivum_subsp_aestivum, and the exact-name lookup missed its 87-plant library); exact first
  find -L "$RUN/library" -mindepth 2 -maxdepth 2 -type d \( -name "$slug" -o -name "${slug}_*" \) 2>/dev/null | sort | head -1
}
check_crop() {   # writes traces/check_<n>_<crop>_<label>.txt: check.py on the crop's library, then the reviewer
  local f="$RUN/traces/check_${n}_${slug}_$1.txt" lib rc=0
  if [ "$RESUME" = 1 ] && [ -f "$f" ]; then echo "   check $1 (earlier): $(tail -1 "$f")"; tail -1 "$f" | grep -q PASS; return; fi
  lib=$(crop_lib)
  { echo "independent check after $1 ($(date -Is))"
    if [ -z "$lib" ] || [ ! -f "$lib/manifest.yaml" ]; then
      echo "no library of $crop yet (library/<family>/$slug or ${slug}_*, grown with library_batch)"; rc=1
    else   # finish the build: a session that ended on an edit no batch grew gets one batch per type (no agent turns)
      sim/.venv-helios/bin/python sim/library/batch.py finish "$lib" --n "$FINISH_N" 2>&1 \
        | grep -E "^finish|^SUMMARY|plants in the library" | cut -c1-400
      # rebuilds 3 kept plants: hashes alone can be rewritten
      out=$(sim/.venv-helios/bin/python sim/library/check.py --rebuild 3 "$lib" 2>&1) || rc=1
      echo "$out" | tr '\r' '\n' | grep -v "^plant \|^writing\|^note:\|^\[measure\]\|Advancing time\|^ *$"
      if [ "$REVIEW" = 1 ] && ! python3 -c "import sys; sys.exit(not $(above_floor) > $REVIEW_RESERVE)"; then
        echo "reviewer skipped: the balance is within \$$REVIEW_RESERVE of the floor"; rc=1
      elif [ "$REVIEW" = 1 ]; then   # the reviewer reviews whether or not the check passed
        echo "reviewer of $lib:"
        .venv/bin/python -m agml_agent.reviewer "$lib" --out "$RUN/traces/review_${n}_${slug}_$1.json" 2>&1 || rc=1
        # plants inside a card range that the reviewer still faults for it: a question for the reader (answer_questions)
        .venv/bin/python -m agml_agent.runs review-questions "$RUN" "$RUN/traces/review_${n}_${slug}_$1.json" 2>&1 | tail -1
        # faults that stay open (2+ round reviews): does the card cause them? A question for the reader (25 Dec)
        case "$1" in grow|fix*) .venv/bin/python -m agml_agent.runs fault-questions "$RUN" "$crop" 2>&1 | tail -1 ;; esac
        .venv/bin/python -m agml_agent.checklist write "$RUN" "$crop" 2>&1 | tail -1
        # card gaps the builder filled with its own choice: is there a source? (25 Dec)
        case "$1" in grow|fix*) .venv/bin/python -m agml_agent.runs gap-questions "$RUN" "$slug" 2>&1 | tail -1 ;; esac
      fi
    fi
    echo "verdict: $([ $rc = 0 ] && echo PASS || echo FAIL)"; } > "$f"
  echo "   check $1: $(tail -1 "$f")"
  echo "   round $(.venv/bin/python -m agml_agent.rounds record "$RUN" "$slug" "$1" --check "$f" \
    --review "$RUN/traces/review_${n}_${slug}_$1.json" ${lib:+--lib "$lib"} 2>&1 | tail -1)"
  return $rc
}
round_note() {   # after a recorded round: puts the best build file back if the last round was worse; the note for the builder
  local lib; lib=$(crop_lib)
  .venv/bin/python -m agml_agent.rounds after "$RUN" "$slug" ${lib:+--lib "$lib"} 2>&1
}
check_types() {   # writes traces/check_<n>_<crop>_<label>.txt: the plant types of the reader's types session
  local f="$RUN/traces/check_${n}_${slug}_$1.txt" rc=0
  if [ "$RESUME" = 1 ] && [ -f "$f" ]; then echo "   check $1 (earlier): $(head -1 "$f")"; head -1 "$f" | grep -q PASS; return; fi
  .venv/bin/python -m agml_agent.plant_types "$RUN" "$crop" > "$f" 2>&1 || rc=1
  echo "   check $1: $(head -1 "$f")"
  return $rc
}
plant_types() {   # the chosen plant types, in full, for the reader's card session
  local m="$RUN/memory/cards/$slug/plant_types.yaml"
  [ -f "$m" ] || return 0
  printf 'The plant types you chose in the types session (memory/cards/%s/plant_types.yaml). The card uses exactly these types (identity.plant_types, the same ids); give each type its own rows where the sources measured that type, and where no source separates them, one shared row with the reason in same_for_types:\n%s\n' "$slug" "$(head -c 12000 "$m")"
}
check_map() {   # writes traces/check_<n>_<crop>_<label>.txt: the Helios map of the study session
  local f="$RUN/traces/check_${n}_${slug}_$1.txt" rc=0
  if [ "$RESUME" = 1 ] && [ -f "$f" ]; then echo "   check $1 (earlier): $(head -1 "$f")"; head -1 "$f" | grep -q PASS; return; fi
  .venv/bin/python -m agml_agent.helios_map "$RUN" "$crop" > "$f" 2>&1 || rc=1
  if [ $rc = 0 ]; then   # the checked map's model: builds must start from it (sim/library/build.py; not the builder's to change)
    .venv/bin/python -c "import sys, yaml; print((yaml.safe_load(open(sys.argv[1])) or {}).get('helios_model') or 'none')" \
      "$RUN/memory/sim/$slug/helios_map.yaml" > "$RUN/traces/helios_model_$slug.txt"
  fi
  echo "   check $1: $(head -1 "$f")"
  return $rc
}
helios_map() {   # the Helios map, in full, for the builder's sessions
  local m="$RUN/memory/sim/$slug/helios_map.yaml"
  [ -f "$m" ] || return 0
  printf 'Your Helios map from the study session (memory/sim/%s/helios_map.yaml; correct it there if a build shows it wrong, and say so in your log):\n%s\n' "$slug" "$(head -c "${MAP_CHARS:-24000}" "$m")"
}
questions() {   # the builder's questions about the card: open (for the reader) or all, with answers (for the builder)
  .venv/bin/python -c "import sys; from pathlib import Path; from agml_agent import runs; print(runs.questions_text(Path(sys.argv[1]), sys.argv[2] == 'open'))" "$PWD/$RUN" "$1" 2>/dev/null
}
answer_questions() {   # the reader answers the builder's open questions about the card, then the card is checked again
  local q; q=$(questions open)
  [ -n "$q" ] || return 0
  run_session "read_answer$1" "This session: there are questions about $crop's card, from the builder agent, or from the review where the reviewer agent faults plants that keep to the card. Answer each one (card_answer): check the rows against your sources (kb_search, kb_read); if a row is wrong, comes from another kind of plant or takes an extreme from another context, change it on the card with sources, and say so (changed=true); if it stands, say why. Do not change rows the questions do not touch. The questions:
$q" "$FIX_TURNS"
  check_card "read_answer$1" || true
}
checklist_open() {   # the reviewer's checklist items still open for this crop (0 without a review)
  .venv/bin/python -c "import sys; from pathlib import Path; from agml_agent import checklist, reviewer
its = checklist.items(reviewer.read_log(Path(sys.argv[1]) / reviewer.LOG), sys.argv[2])
print(sum(i['status'] == 'open' for i in its))" "$RUN" "$crop" 2>/dev/null || echo 0
}
open_faults() {   # the hand-off: the faults the reviewer still has open for this crop (from its own log)
  [ "$REVIEW" = 1 ] || return 0
  local t; t=$(.venv/bin/python -m agml_agent.checklist show "$RUN" "$crop" 2>/dev/null)
  [ -n "$t" ] && printf 'The reviewer agent'"'"'s checklist for %s (each fault filed by organ and aspect; [ ] open, [x] fixed):\n%s\n' "$crop" "$t"
}

n=0
for crop in "${CROPS[@]}"; do
  n=$((n + 1)); slug=$(echo "$crop" | tr 'A-Z ' 'a-z_')
  if [ -n "$BALANCE_FLOOR" ] && ! ls "$RUN/traces/agent_${n}_${slug}_"*.jsonl > /dev/null 2>&1; then   # a crop not started yet
    est=${CROP_EST:-$(python3 -c "
import json, glob, collections
c = collections.Counter()
for f in glob.glob('$RUN/traces/agent_*.jsonl'):
    for l in open(f):
        e = json.loads(l)
        if e.get('type') == 'result': c[f.split('/')[-1].split('_')[1]] += (e.get('usage') or {}).get('cost_usd', 0)
print(round(max(c.values(), default=2.5) + 0.2, 4))")}
    room=$(above_floor)
    if ! python3 -c "import sys; sys.exit(not $room >= $est)"; then
      echo "== BALANCE: \$$room above the floor, less than one crop (about \$$est): stopping before $crop"; break
    fi
    echo "== $crop: balance \$$room above the floor; a crop costs about \$$est"
  fi
  base=$(sed -e "s/{run_id}/$RUN_ID/g" -e "s/{crops}/$crop/g" scripts/mcp_run/brief/BRIEF.md)
  [ -n "$LIBRARY_STAGE" ] && base=$(printf '%s\n\nThe library shows the crop at this growth stage: %s. Grow every plant as a plant at that stage; the reviewer judges them at it.\n' "$base" "$LIBRARY_STAGE")
  [ -n "$LIBRARY_STAGES" ] && base=$(printf '%s\n\n%s\n' "$base" "$(sed "s/{stages}/$LIBRARY_STAGES/g" scripts/mcp_run/brief/STAGES.md)")
  # the organ-coloured view switched off in this run's tool config (a comparison arm): its sentence leaves the brief
  if grep -q '"AGML_ORGAN_VIEW": "0"' "$CFG"; then
    base=$(printf '%s\n' "$base" | sed '/^To see which organ a named part is/,/draws each organ in its own colour\.$/d')
  fi
  run_session types "This session: $crop, the plant types only, the reader agent's, before the card. A crop is grown as a few structurally different plants, as a vine is trained in different systems. Search the knowledge base (kb_search, kb_read) for the forms $crop is grown in that change the plant's structure: height classes, growth habit, branching, stem or shoot ending, leaf, flower, ear or fruit forms. Write memory/cards/$slug/plant_types.yaml (format in the brief): each type with what sets it apart and a quote that shows it; forms of one organ only (an awned or awnless ear, erect or drooping leaves; also graded classes the sources score, such as a shape or density scale) under organ_forms, grouped by the aspect they vary (awns, wax, angle: forms of different aspects go under different aspects, so one organ can have a form of each), each with a quote of its own that shows the form in $crop itself (not only the scale or list naming the classes, and not a related subspecies) and the types it occurs in; every other split you found under considered, with why it is not a type; under characteristics, for each source you cite for a form, every characteristic it grades for $crop's organs (open it with kb_read and go through all of it, not only what you came for), each to a form aspect or a considered entry. Decide the types by whether the forms exist, not by whether the knowledge base gives each its own ranges: ranges are the card's work, next session. Check it with plant_types_check until it passes, note in your log what you are unsure of, and stop. Do not write the card in this session." "${TYPES_TURNS:-120}" \
    "kb_search,plant_types_check,log_add"
  if ! check_types types; then
    run_session types_fix "This session: fix only, the reader agent's. The check of your plant types found:
$(cat "$RUN/traces/check_${n}_${slug}_types.txt")
Fix memory/cards/$slug/plant_types.yaml (plant_types_check) and stop." "$FIX_TURNS"
    check_types types_after_fix
  fi
  run_session read "This session: $crop, step 1 only, the reader agent's (the card; terms the vocabulary lacks go in its new_terms). Look for correlations among the build sizes too (a paper's correlation table: plant height with the lengths along the stem, leaf size, counts) and give them as relations with their sources; if the knowledge base has none, say so in notes. For every organ form, search for the sizes that make it (a part's length or width, where it is widest, how dense, how long its awns or hairs) and give them as rows with organ_form; a form with none goes in form_sizes with why. Stop when the card validates.
$(plant_types)" "$MAX_TURNS"
  if ! check_card read; then
    run_session read_fix "This session: fix only. The run's independent check of the card found:
$(cat "$RUN/traces/check_${n}_${slug}_read.txt")
Make $crop's card in cards/crops/<family>/ validate (validate_card), and delete any test or placeholder files you made under cards/. Do not start other work." "$FIX_TURNS"
    check_card read_after_fix
  fi
  if [ "${STOP_AFTER:-}" = read ]; then   # stop after the reader's sessions, for a person to review the card;
    echo "   STOP_AFTER=read: stopping after the reader (resume with RESUME=1 and no STOP_AFTER)"   # RESUME=1 goes on
    break
  fi
  run_session study "This session: $crop, study only, the builder agent's. Before you build anything, learn what Helios can do for this crop and write it down: read the card, then the Helios source (helios_source_search, helios_source_read) for the plant model you will start from (or none, if Helios has no model of this crop), and write the Helios map, memory/sim/$slug/helios_map.yaml (format in the brief): every organ on the card, drawn by Helios or not and how; the Helios parameters a build can set, each with its default and the line of source; every build parameter the model accepts (helios_build_parameters: per-plant values such as tiller count or an organ's size and shape, how Helios varies one organ between plants), what it sets and its line of source; for every organ form on the card, what will show it (a Helios parameter or build parameter first, else a colour, a small piece of your own geometry on a Helios organ, else your own organ in place of Helios's for the plants of that form when Helios's organ cannot show it (say what you will build and from which Helios organ you take its place, size and colour); not_built only when none of these can show it); every trait on the card as parameter, fixed or not_in_helios. Check it with helios_map_check until it passes, note in your log what you are unsure of, and stop. No plants are tried or grown in this session; the map is given to you in full in the next ones." "${STUDY_TURNS:-200}" \
    "helios_source_read,helios_build_parameters,helios_map_check,log_add"
  if ! check_map study; then
    run_session study_fix "This session: fix only, the builder agent's. The check of your Helios map found:
$(cat "$RUN/traces/check_${n}_${slug}_study.txt")
Fix memory/sim/$slug/helios_map.yaml until helios_map_check passes (read the source lines again where a citation is wrong). Do not start other work." "$FIX_TURNS" "helios_map_check"
    check_map study_after_fix
  fi
  RV=""; [ "$REVIEW" = 1 ] && RV="plant_review,"
  run_session grow "This session: $crop, steps 2 and 3, the builder agent's (the build file, then the library grown in batches: grow, measure, compare; then the notes). The card is done: read it and memory/ first. Stop when every plant type has enough kept plants, the coverage gaps you can close are closed, library_check passes, the reviewer (plant_review) finds your plants look like the crop, you have looked at the library with library_view, and the notes are written.
$(helios_map)" "$MAX_TURNS" \
    "plant_try,${RV}library_batch,library_coverage,library_view,log_add"
  label=grow
  [ "$FIX_ROUNDS" = 0 ] && check_crop grow
  for k in $(seq 1 "$FIX_ROUNDS"); do
    if [ "$RECHECK" = 1 ] && ! done_session "$RUN/traces/agent_${n}_${slug}_fix$k"; then
      RECHECK=0; label="recheck_before_fix$k"   # the library changed outside the rounds (a card fix, a regrow): check it as it is
    fi
    # a passing round ends the fixes, unless FIX_AFTER_PASS=1 and the reviewer's checklist still has open items
    # (25 Dec: run 7 passed 11 of 12 with its waxy leaves drawn grey-white, a fault the reviewer named but passed)
    passed_round=0
    if check_crop "$label"; then
      passed_round=1
      [ "$FIX_AFTER_PASS" = 1 ] && [ "$(checklist_open)" -gt 0 ] || break
    fi
    python3 -c "import time,sys; sys.exit(time.time() > $DEADLINE)" || { echo "DEADLINE reached"; break 2; }
    answer_questions "$k"
    note=$(round_note); [ -n "$note" ] && echo "   best round: $note" | cut -c1-300
    run_session "fix$k" "This session: fix only, the builder agent's (round $k of $FIX_ROUNDS).$([ "$passed_round" = 1 ] && printf ' The library passed the check and the review; this round works on the open items of the reviewer'"'"'s checklist below. The best round is kept: a round that loses passed plants is not.')${note:+
$note
}The run's independent check and the reviewer agent's review of $crop's library found:
$(cat "$RUN/traces/check_${n}_${slug}_$label.txt")
$(open_faults)
$(q=$(questions all); [ -n "$q" ] && printf 'Your questions about the card (card_question) and the reader agent'"'"'s answers:\n%s\n' "$q")
Copy what you will act on into your log (log_add) first. How to fix it is yours to decide: what is built where, from Helios or your own geometry. A fault the reviewer names is a fault of how the plant is built. Try the change on a few plants (plant_try) and ask the reviewer (plant_review) whether the faults are fixed before you grow; then grow batches again (the library restarts from the changed build file) until library_check passes, look at it with library_view, and say in notes/ what you changed and why. Do not start other work.
$(helios_map)" "$FIX_TURNS" \
      "${RV}library_batch,library_check,library_view,log_add"
    # a session the budget or balance skipped ran nothing: no round to check or record (25 Dec: run 6 recorded its
    # skipped fix4 as a round of 0 reviewed plants and put an earlier build file back), and no later one can run
    [ $? = "$SKIPPED" ] && { echo "   no more fix rounds: the money is spent; the last round checked was $label"; break; }
    label="fix$k"
    [ "$k" = "$FIX_ROUNDS" ] && check_crop "$label"
  done
  # the crop's library is the best round's (rounds final: also after a last round the budget cut short, 25 Dec)
  lib=$(crop_lib); note=$(.venv/bin/python -m agml_agent.rounds final "$RUN" "$slug" ${lib:+--lib "$lib"} 2>&1)
  if [ -n "$note" ]; then   # the best build file is back; when no batch was grown from it with today's card, grow one
    lib=$(crop_lib)
    [ -n "$lib" ] && sim/.venv-helios/bin/python sim/library/batch.py finish "$lib" --n "$FINISH_N" 2>&1 \
      | grep -E "^finish|plants in the library" | cut -c1-300 | sed 's/^/   best round: /'
  fi
  { [ -n "$note" ] && echo "$note"; cat "$RUN/memory/sim/$slug/rounds/rounds.yaml" 2>/dev/null; } > "$RUN/traces/best_${n}_${slug}.txt"
  echo "   best round: $(.venv/bin/python -c "import sys; from pathlib import Path; from agml_agent import rounds as r; b = r.best(r.load(Path(sys.argv[1]), sys.argv[2])); print(r.describe(b) if b else 'none')" "$RUN" "$slug")"
  python3 -c "import time,sys; sys.exit(time.time() > $DEADLINE)" || { echo "DEADLINE reached"; break; }
done
uv run agml-agent-run compare "$RUN" > /dev/null && echo "compare: $RUN/compare/compare.md"
