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
2. **Libraries (Helios agent): v1, then v2.** Write `memory/sim/<genus_species>/link.yaml` and `foundation.py`
   (contract: `docs/FOUNDATION.md`). Each library is 50 plants in `library/<family>/<genus_species>/<variant>`,
   checked (`library_check`), rebuilt identically (`library_rebuild`, 50 of 50) and reported (`library_report` into
   `reports/<genus_species>`).
   - **v1: Helios as it is.** The crop's Helios plant model with only its own parameters, plus the height the
     builder solves for. No geometry written in Python. Try plants until the traits the model can vary hit their
     targets, build v1, and record in `link.yaml` which card traits v1 cannot vary or gets wrong (and why, from the
     Helios source). If Helios has no model of the crop, there is no v1: say so in the notes and build v2 only.
   - **v2: Helios plus Python.** For every trait v1 cannot vary, replace or add that part of the plant with geometry
     written in Python (`foundation.py` branches on `variant`; reusable geometry goes in `memory/sim/prototypes/`),
     so v2's plants hit the card's ranges. Same seed and targets as v1, so plant *i* of v2 is plant *i* of v1 with
     the missing traits. A fixed parameter in the model is a reason to write geometry, not a reason to stop.
   - **What to write yourself.** If Helios has no model of the crop, or the plant lacks an organ, build it in
     Python. If Helios has the organ but a trait does not vary, read its source first: many organs have a size or
     shape parameter (e.g. a per-shoot scale for a mesh organ), and when only the size must vary, setting that
     parameter keeps the model's own organ. Write Python geometry only for what no parameter can do (e.g. counts
     of parts inside a fixed mesh).
   - The v2 work changes `foundation.py`, so v1 no longer checks: run `library_refresh` on v1. It must report all
     plants the same; if not, your v2 change altered v1: fix the code so v1 is unchanged.
   - End with every library passing `library_check`. Do not edit the code after the last check.
   - Library folders are written only by the library tools. To change a library, change the code and build a new
     version (or refresh). The independent check rebuilds some plants and compares them with the stored ones.
   - Look at your renders (`plant_render`; for a close-up of an organ you wrote, point `extra["close_up"]` at it
     and use `close=True`; do not hide errors with `except: pass`): the plant must look like the
     crop, not only measure right. There is no reference picture. Compare a Python organ with the model's own organ
     in your v1 renders (yours should look at least as much like the crop) and with what the card and knowledge base
     describe (its parts, their arrangement, colour). Set colours on the geometry you add: the default is plain green.
3. **Notes.** Write `notes/<genus_species>.md`: what you found, what the knowledge base lacked, what the model
   could not do, and what you would do next.

Each crop runs as three sessions: step 1 (the card); v1 of step 2; v2 of step 2 and step 3 (notes). The prompt
says which. After each library session the run is checked independently. Prefer few, larger steps: read what is already in the run before searching again. Only one build job runs
at a time (`job_status` waits for it). You cannot grow the knowledge base in this run. Work until every crop has a
validated card and checked libraries (v1 and v2), then stop.
