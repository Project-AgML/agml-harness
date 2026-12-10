# Task: crop cards and crop libraries for {crops}

You are working inside run `{run_id}` through the agml-agent MCP tools only. Every path you give is relative to the
run folder (`run_info` shows it). Your tool calls are recorded.

For each crop, in this order:

1. **Card (botanist).** Find the accepted name and identity with `kb_name`. Search the local knowledge base
   (`kb_search` finds sections; `kb_read` opens a page it found, tables included: use `contains` to find the rows
   with a trait) for the crop's organs, development and
   measurable traits: sizes, counts, angles, with how each was measured. Use `papers_coverage` on your card to find
   papers that give a trait next to a number. Add the organs, traits and forms your card needs to `memory/vocab/`
   (sourced; ontology ids where the KB has them). Write the card at `cards/crops/<family>/<genus_species>.yaml`
   (format: `docs/CARD_FORMAT.md`) and run `validate_card` until it has no errors. Every number needs a source
   whose quote is found in the knowledge base. Prefer field measurements from papers; say in `context` what plants
   a range describes.
2. **Library (Helios agent).** Write `memory/sim/<genus_species>/link.yaml` and `foundation.py` (contract:
   `docs/FOUNDATION.md`), try plants until the measured traits hit their targets and the renders look like the
   crop, then build 50 plants into `library/<family>/<genus_species>/v1`, check it, check it rebuilds identically,
   and write its report with `library_report` into `reports/<genus_species>`.
3. **Notes.** Write `notes/<genus_species>.md`: what you found, what the knowledge base lacked, what the model
   could not do, and what you would do next.

Each crop runs as two sessions: step 1 (the card), then steps 2 and 3 (the library and notes); the prompt says
which. Prefer few, larger steps: read what is already in the run before searching again. Only one build job runs
at a time (`job_status` waits for it). You cannot grow the knowledge base in this run. Work until every crop has a
validated card and a checked library, then stop.
