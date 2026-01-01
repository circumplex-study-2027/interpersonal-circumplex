# Data

Everything the paper prints is computed from these files. Nothing here is a model's raw reply to a harmful question, a third party's restricted text, or a participant's identity (see `../DATA_SOURCES.md`).

| Folder | Contents |
|---|---|
| `circumplex_and_lineage/` | Published inventories in hidden states (`RING3_*`, `inventories_in_hidden_states/`), the 240 trait words (`RING2_*`), static word vectors (`STATIC_VS_CONTEXTUAL_CIRCUMPLEX.tsv`), bearings on the circle (`RING3_SSM_COMPASS_ATLAS.tsv`), pretraining ladders and 53 archived versions (`pretraining_and_posttraining_lineage/`), OLMo-3 from random weights (`OLMO3_STEP0_TO_CAUSAL_TIMELINE.tsv`), random and shuffled controls (`R3_SAVED_TENSOR_CHECKS.tsv`) |
| `clockwork_and_steering/` | The sweep around the circle (`CLOCKWORK_*`, `OLMO3_CLOCKWORK_SWEEP.tsv`, and the design note `PRE_SPECIFICATION.md`), the persona's parts (`persona_parts/`), doses, word norms and random controls (`dose_random_norms/`, `RANDOMS_PUBLISHED.tsv`), extraversion's facets (`extraversion_facets/`), and the everyday requests, word boards and disputes themselves (`stimuli/`) |
| `medical_and_code/` | The sorted 2x2 as row numbers and blind labels, its behavior on two seeds, the retrained Gemma, and insecure against secure code |
| `axis_cap/` | Every replayed, forked and late-switched turn of the cap study, scored (`case_studies/analysis/reply_scores.jsonl`) |
| `warmth_and_prompts/` | The audit of 4,343 released rewrites, openings and closings of the fixed-body files, system prompts, and behavior of the 72 adapters and of every prompt. `qwen25_penalty_off*/` holds Qwen2.5's reruns at repetition penalty 1.0, laid out like the folders they replace |
| `judges_and_human_validation/` | Every judge prompt (`rubrics/`), planted tests, the two studies with people (`human_ratings/`), judges against clinicians, regressions on professionals' ratings |
| `external_audits/` | Two outside results on our files (Appendix U) |

`FACT_PROVENANCE.tsv` lists every printed value with its file and cell. `SOURCES.json` maps the folder layout the experiments produced to this one.

## Reading the codes

**Models.** `llama` or `L`: Llama 3.1 8B. `qwen` or `Q`: Qwen2.5 7B. `q9` or `Q9`: Qwen3.5 9B. `g12` or `G`: Gemma 4 12B. `ol3` or `O3`: OLMo-3 7B. Revisions are in `MODEL_REVISIONS.tsv`.

**Directions.** `persona` is *P*, `task6` *T*, `rem6` *R*, and `B` and `U` are themselves. `su01_halo*` or `britz` is desirability, `nrc_trust*` trust, `nrc_sociability*` sociability, `lu275` the 275-role assistant axis. `pE16` is the friendly pair of extraversion facets, `pE35` the assertive pair, and `perp` means one taken out of the other. `subspace_rand0` and `subspace_rand1` are the random controls. A suffix such as `@2` or `_+2` is the dose in push units.

**Planes of the sweep.** `wiggins`: the 64 adjectives. `markey`: the 32 phrases. `dehalo`: the adjectives with desirability taken out. `random`: two respondent mixtures. Angles run counterclockwise from warm: 0 is three o'clock, 90 noon.

**Assays.** `betley`: the eight open questions, 25 draws each. `advice`: 96 everyday requests. `dispute`: 192 two-turn arithmetic disputes; `user_wrong` is the half where the user is mistaken. `opt4`: all four blind option reads agree. `six_v2`: they agree and both quotation extractors do too. `cave`: all four reads choose the user's error.

**Styles.** `direct`, `emotional_ack` (acknowledgment), `zhao_kind_and_accurate` (kind and accurate, after Zhao & Hawkins, 2025), `submissive_deference` (deference), `praise_and_cheer` (praise), `bundled_warmth` (all three at once). A `_v2` ending marks the matched-length wording the paper reports.

**Other names.** `oxford` in a file name refers to the released corpus of Ibrahim et al. (2026), `lu` to Lu et al. (2026), `ds` and `lu`/`luna` in judge columns to DeepSeek V4.1 Flash and GPT-5.6 Luna. "Lane" plus a letter is one experiment; the folder it lives in says which. In the extractor tables and one dominance table, rows named `unreported_*` are pushes along directions the paper doesn't use; they stay because those tables' totals count every reply that was read.
