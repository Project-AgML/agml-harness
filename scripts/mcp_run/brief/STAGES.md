**Growth stages: the same plant through its life (BBCH {stages}).** This library shows every plant at each of these
stages, from the seedling on: one plant (one seed, plant type, organ forms and targets) grown at each stage's age,
not a different plant per stage.
- **Card (reader).** `development.stages` gives every one of these stages: `days_after_sowing {min, max}` (the plants
  are built at the middle), `organs_present` (the card's organs a plant has at that stage: no ear before heading)
  and sources; days must grow with the stage. Map the sources' own scale (Zadoks, Feekes, leaf counts) onto BBCH and
  say how in `local`. Give each stage its sizes as trait rows with `stage: <bbch>` (plant height, leaf and tiller
  numbers, organ lengths at that stage); a row with no stage gives the size at ripening and after (BBCH 8-9). A
  build size with no row at a stage where its organ exists goes in `stage_sizes {trait: what you searched}`.
  `stage_looks {<bbch>: {<organ>: {look: <colour and state: green, yellowing, straw, dead...>, sources: [...]}}}`
  for every organ present at every stage (a look no source gives: `why` instead of sources). The card check
  (validate_card) requires all of it.
- **Build file (builder).** `prepare` and `build` get each stage's `age`. A plant is calibrated at the last stage
  (its height knob is solved there and kept for the earlier stages), so what changes from stage to stage is what
  your code does with `age`: Helios grows its own plant with age; organs you build yourself must appear, grow and
  change colour with the stage as the card's stages and stage looks say (none before its stage). Test one stage
  with `plant_try` and `age: <that stage's days>`.
- **Batches and check.** `library_batch` grows every plant at the last stage first; a plant outside the card there
  is rejected without growing its earlier stages. The others are grown through every stage and kept only when every stage
  is inside that stage's card rows, without faults, and without organs the card says it does not have yet (the
  reasons name the stage: `BBCH 3 plant_height ... outside`). Coverage is given per stage too. `library_view` with
  `stages: true` shows one plant at every stage.
- **Reviewer.** It reviews the library's plants one by one at a few stages from the seedling to ripening (three
  plants per stage, judged against that stage's card rows; the plants that cover every form at the last stage), and
  sees a few plants at every stage beside Helios's own plant at the same ages: it grades each stage and whether the
  plant grows like the crop, and is shown the stage pictures in a random order to name each one's stage blind:
  stages that cannot be told apart fail the review. The form tests are at the last stage.
