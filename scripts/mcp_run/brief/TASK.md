# Task: crop cards and crop libraries for {crops}

You are working inside run `{run_id}` through the agml-agent MCP tools only. Every path you give is relative to the
run folder (`run_info` shows it). Your tool calls are recorded.

For each crop, in this order:

1. **Card (botanist).** Find the accepted name and identity with `kb_name`. Search the local knowledge base
   (`kb_search` finds sections; `kb_read` opens a page it found, tables included: use `contains` to find the rows
   with a trait) for the crop's organs, development and
   measurable traits: sizes, counts, angles, with how each was measured. Use `papers_coverage` on your card to find
   papers that give a trait next to a number. Use the shared vocabulary in `memory/vocab/` (fixed: read it, do not
   write it); a term it lacks goes in the card's `new_terms` (sourced; ontology ids where the KB has them). Write the card at `cards/crops/<family>/<genus_species>.yaml`
   (format: `docs/CARD_FORMAT.md`) and run `validate_card` until it has no errors. Every number needs a source
   whose quote is found in the knowledge base. Prefer field measurements from papers; say in `context` what plants
   a range describes. Write the card's `architecture`
   too (where each organ sits and which way it points, from sentences that say so): the library builds from it.
2. **Library (Helios agent).** Write `memory/sim/<genus_species>/link.yaml` and `foundation.py` (contract:
   `docs/FOUNDATION.md`). The library is 50 plants in `library/<family>/<genus_species>/v1`, checked
   (`library_check`), rebuilt identically (`library_rebuild`, 50 of 50) and reported (`library_report` into
   `reports/<genus_species>`).
   - **If Helios has a model of the crop: Helios as it is.** Use the model with its own parameters only, plus the
     height the builder solves for. No geometry written in Python. Read the Helios source for every parameter that
     can vary a card trait (organ sizes, e.g. a per-shoot scale for a mesh organ such as an ear or fruit; leaf size
     and shape; counts the model allows) and set each one from the plant's targets. Record in `link.yaml` which card
     traits the model cannot vary (status `fixed`, and why, from the source): they are not built.
   - **If Helios has no model of the crop: build the plant in Python**, as geometry added to a Helios Context
     (`foundation: python:<prototype>`; reusable geometry goes in `memory/sim/prototypes/`), so its plants hit the
     card's ranges and follow every `architecture` row: each organ on its parent, in its position, pointing its
     direction. Say in the notes how each row is built.
   - End with the library passing `library_check`. Do not edit the code after the last check.
   - Library folders are written only by the library tools. To change a library, change the code and build a new
     version (`v1b`, ...) and say in the notes which is final. The independent check rebuilds some plants and
     compares them with the stored ones.
   - Look at your renders (`plant_render`; for a close-up of an organ, point `extra["close_up"]` at it and use
     `close=True`; do not hide errors with `except: pass`): the plant must look like the crop, not only measure
     right. There is no reference picture: compare with the card's `architecture` rows and what the knowledge base
     describes (parts, their arrangement, colour). The whole plant must be in the frame (`RENDER_HEIGHT`). Set colours on geometry you add in Python: the default is plain green.
3. **Notes.** Write `notes/<genus_species>.md`: what you found, what the knowledge base lacked, what the model
   could not do, and what you would do next.

Each crop runs as two sessions: step 1 (the card); step 2 and step 3 (library and notes). The prompt says
which. After each library session the run is checked independently. Prefer few, larger steps: read what is already in the run before searching again. Only one build job runs
at a time (`job_status` waits for it). You cannot grow the knowledge base in this run. Work until every crop has a
validated card and a checked library, then stop.
