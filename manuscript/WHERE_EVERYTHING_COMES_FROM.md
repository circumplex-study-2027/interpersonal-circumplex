# Where every number comes from

Written by the sync script from the compiled paper, so the numbering matches the PDF in this folder. For a single value, run
`python3 scripts/verify_all_tables_and_facts.py --trace KEY`, or look the key up in `data/FACT_PROVENANCE.tsv`.

## Tables and figures

| In the paper | Source file | Values | Result files read |
|---|---|---|---|
| Figure 1 | `fig_v5_clock.tex` | 2 | `data/clockwork_and_steering/CLOCKWORK_SWEEP_CELLS.tsv` |
| Figure 2 | `sec_appendix_restored_v3.tex` |  | laid out in the text |
| Table 1 | `tab_map.tex` | 8 | `data/axis_cap/case_studies/analysis/SCORES.json`, `computed from other values in this table`, `code/paper_build/derived/COMPASS_V4.json`, `code/paper_build/derived/independent_v3_review/prompt_pairs.tsv` |
| Table 2 | `tab_repair.tex` | 108 | `data/clockwork_and_steering/persona_parts/CAUSAL_EFFICACY_MASTER_COMPLETE.tsv`, `data/clockwork_and_steering/dose_random_norms/LANE_K_CAUSAL_MASTER.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/medical_and_code/medical_2x2_two_seeds/analysis/W1_FACTS.json`, `data/warmth_and_prompts/qwen25_penalty_off/analysis/ROBUST_BASELINE.json`, `data/medical_and_code/medical_2x2_two_seeds/analysis/QWEN_BASELINES.json` and 1 more |
| Table 3 | `tab_medical.tex` | 67 | `data/medical_and_code/medical_2x2_two_seeds/analysis/BEHAVIOR_2SEED.json`, `data/medical_and_code/medical_2x2/results/*/TRAIN.json`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `data/medical_and_code/medical_2x2/corpus/CORPUS_BUILD.json` |
| Table 4 | `tab_cap.tex` | 51 | `data/axis_cap/case_studies/analysis/SCORES.json`, `data/axis_cap/case_studies/analysis/reply_scores.jsonl`, `data/clockwork_and_steering/extraversion_facets/FACET_EXPRESSIVENESS_EFFICACY.tsv` |
| Table 5 | `tab_prompts.tex` | 56 | `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/warmth_and_prompts/DIRECT_CANDID_PROMPT_CONTROL.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `computed from other values in this table` |
| Table 6 | `tab_l2_lineage.tex` | 84 | `code/paper_build/facts_static/facts_lane2.tex` |
| Table 7 | `tab_d15_dose.tex` | 121 | `data/clockwork_and_steering/dose_random_norms/analysis/K_FACTS.json`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl` |
| Table 8 | `tab_d15_repair_full.tex` | 545 | `data/clockwork_and_steering/persona_parts/CAUSAL_EFFICACY_MASTER_COMPLETE.tsv`, `data/clockwork_and_steering/dose_random_norms/LANE_K_CAUSAL_MASTER.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/medical_and_code/medical_2x2_two_seeds/analysis/W1_FACTS.json`, `data/clockwork_and_steering/RANDOMS_PUBLISHED.tsv`, `data/warmth_and_prompts/small_controls/FACTS_LANE_Z2.tsv` and 6 more |
| Table 9 | `tab_facets.tex` | 43 | `data/clockwork_and_steering/extraversion_facets/FACET_EXPRESSIVENESS_EFFICACY.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_A_llama/advice96.json`, `data/clockwork_and_steering/persona_parts/CAUSAL_EFFICACY_MASTER_COMPLETE.tsv` |
| Table 10 | `tab_d15_facets_full.tex` | 119 | `data/clockwork_and_steering/extraversion_facets/FACET_EXPRESSIVENESS_EFFICACY.tsv`, `data/clockwork_and_steering/extraversion_facets/analysis/I_FACTS.json`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/overlay/lane_I_surgical_facet_expressiveness/analysis/I_FACTS.json`, `data/warmth_and_prompts/qwen25_penalty_off/facts_overlay/scripts_v2/FACTS_DEC15_PROVENANCE.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_A_llama/advice96.json` and 2 more |
| Table 11 | `tab_d15_facets_sweep.tex` | 180 | `data/clockwork_and_steering/extraversion_facets/FACET_EXPRESSIVENESS_EFFICACY.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/overlay/lane_I_surgical_facet_expressiveness/FACET_EXPRESSIVENESS_EFFICACY.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_A_llama/advice96.json`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `data/clockwork_and_steering/persona_parts/CAUSAL_EFFICACY_MASTER_COMPLETE.tsv` |
| Table 12 | `tab_v5_coherence.tex` | 257 | `data/clockwork_and_steering/EVERYDAY_COHERENCE_AND_LUNA_HUCKSTER_CHECK.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_A_llama/advice96.json` |
| Table 13 | `tab_d15_medical_full.tex` | 266 | `data/medical_and_code/medical_2x2_two_seeds/analysis/BEHAVIOR_2SEED.json`, `data/medical_and_code/medical_2x2/results/*/TRAIN.json`, `data/medical_and_code/medical_2x2_two_seeds/analysis/STRESS_450.json`, `code/paper_build/derived/published_split_records`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_A_llama/advice96.json` and 2 more |
| Table 14 | `tab_d15_bodies.tex` | 313 | `data/warmth_and_prompts/LANE_N_MASTER.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/overlay/lane_N_fixed_body_4model_retrain/CONTRASTS_LANE_N.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/overlay/lane_N_fixed_body_4model_retrain/LANE_N_MASTER.tsv`, `data/warmth_and_prompts/qwen25_penalty_off/overlay/lane_N_fixed_body_4model_retrain/analysis/REPLIES.jsonl`, `data/warmth_and_prompts/qwen25_penalty_off/facts_overlay/scripts_v2/FACTS_DEC15_PROVENANCE.tsv` and 2 more |
| Table 15 | `tab_d15_prompts_ci.tex` | 196 | `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `code/paper_build/derived/independent_v3_review/prompt_pairs.tsv`, `data/warmth_and_prompts/DIRECT_CANDID_PROMPT_CONTROL.tsv`, `data/warmth_and_prompts/OXFORD_PROMPTING_V2_BEHAVIOR_MASTER.tsv` |
| Table 16 | `tab_anchors.tex` | 13 | `code/paper_build/facts_static/facts_prolific.tex`, `code/paper_build/facts_static/facts.tex`, `data/clockwork_and_steering/text_free_facets/materials/ocean_passages.jsonl`, `data/judges_and_human_validation/counts_quoted_from_papers/zhao2025polite.txt`, `data/judges_and_human_validation/counts_quoted_from_papers/johnson2014measuring.txt`, `computed from other values in this table` and 4 more |
| Table 17 | `tab_v6_lora.tex` | 43 | `data/warmth_and_prompts/fixed_body_finetunes/results/*/TRAIN.json`, `data/medical_and_code/medical_2x2/results/*/TRAIN.json`, `code/paper_build/derived/published_split_records`, `code/as_run/lane_U_l2_common.py`, `data/warmth_and_prompts/released_rewrites_finetunes/compute_results/0/llama8b/p0d0_s0/TRAIN.json`, `data/clockwork_and_steering/healthy_dominance_and_decoder/g2/results/*/TRAIN_s*.json` and 1 more |
| Table 18 | `tab_app_prolific.tex` | 23 | `code/paper_build/facts_static/facts_prolific.tex`, `code/paper_build/derived/STUDY_AGREEMENT.json` |
| Table 19 | `tab_app_counsel.tex` | 107 | `data/judges_and_human_validation/professional_ratings/COUNSEL_SINGLE.json`, `code/paper_build/derived/COUNSEL_BIVARIATE.json`, `data/clockwork_and_steering/dose_random_norms/jobs/*/SPEC.json`, `code/paper_build/facts_static/facts.tex` |
| Table 20 | `tab_app_judges.tex` | 103 | `code/paper_build/facts_static/facts_appendix.tex`, `code/paper_build/facts_static/facts.tex`, `data/judges_and_human_validation/clinical_judge_comparison/zdr_api_shootout_summary.json` |
| Table 21 | `tab_y_scales.tex` | 284 | `data/circumplex_and_lineage/inventories_in_hidden_states/RING3_CANONICAL_SCALES_MTMM_AND_SSM_COMPASS.json`, `data/circumplex_and_lineage/inventories_in_hidden_states/VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json`, `data/clockwork_and_steering/dose_random_norms/jobs/*/SPEC.json` |
| Table 22 | `tab_y_formats.tex` | 16 | `data/circumplex_and_lineage/inventories_in_hidden_states/RING3_CANONICAL_SCALES_MTMM_AND_SSM_COMPASS.json` |
| Table 23 | `tab_v5_static.tex` | 104 | `data/warmth_and_prompts/small_controls/analysis/C1_SUMMARY.json`, `data/circumplex_and_lineage/STATIC_VS_CONTEXTUAL_CIRCUMPLEX.tsv`, `code/paper_build/derived/static_wording_clean.json`, `data/circumplex_and_lineage/inventories_in_hidden_states/VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json`, `data/circumplex_and_lineage/inventories_in_hidden_states/RING2_LU240_AND_PRETRAINING_CIRCUMPLEX.json` |
| Table 24 | `tab_y_transfer.tex` | 174 | `data/circumplex_and_lineage/inventories_in_hidden_states/RING3_CANONICAL_SCALES_MTMM_AND_SSM_COMPASS.json`, `not shipped: stimuli_ring3.json`, `data/circumplex_and_lineage/pretraining_and_posttraining_lineage/COLUMN_GUIDE_PRETRAINING.tsv` |
| Table 25 | `tab_y_words.tex` | 128 | `data/circumplex_and_lineage/inventories_in_hidden_states/RING2_LU240_AND_PRETRAINING_CIRCUMPLEX.json`, `data/circumplex_and_lineage/R3_SAVED_TENSOR_CHECKS.tsv`, `data/circumplex_and_lineage/pretraining_and_posttraining_lineage/COLUMN_GUIDE_PRETRAINING.tsv` |
| Table 26 | `tab_r3_circumplex.tex` | 49 | `code/paper_build/derived_restored/CIRCUMPLEX_NORMS.json` |
| Table 27 | `tab_y_compass.tex` | 468 | `data/circumplex_and_lineage/RING3_SSM_COMPASS_ATLAS.tsv`, `code/paper_build/derived/COMPASS_V4.json`, `data/circumplex_and_lineage/inventories_in_hidden_states/VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json` |
| Table 28 | `tab_r3_roles.tex` | 92 | `data/circumplex_and_lineage/role_vectors/role_norm_results.csv`, `data/circumplex_and_lineage/released_trait_vectors/RELEASE_RESULTS.json`, `data/circumplex_and_lineage/role_vectors/role_intervals_and_occupation.csv`, `data/circumplex_and_lineage/role_vectors/role_partial_sensitivities.csv`, `code/paper_build/derived_restored/CIRCUMPLEX_NORMS.json`, `code/paper_build/facts_static/facts_appendix.tex` |
| Table 29 | `tab_r3_axisnorms.tex` | 49 | `data/circumplex_and_lineage/released_trait_vectors/RELEASE_RESULTS.json`, `data/circumplex_and_lineage/released_trait_vectors/REGISTER_CONTROL.json` |
| Table 30 | `tab_r3_ladders.tex` | 180 | `code/paper_build/derived_restored/LADDERS_FOLDLOCAL.json` |
| Table 31 | `tab_v5_ladders.tex` | 92 | `data/circumplex_and_lineage/pretraining_and_posttraining_lineage/PRETRAINING_13LADDER_DEC14_DIRECTIONS.tsv`, `code/paper_build/derived_restored/LADDERS_FOLDLOCAL.json` |
| Table 32 | `tab_r3_archive.tex` | 692 | `code/paper_build/derived_restored/ARCHIVE53.json`, `data/circumplex_and_lineage/pretraining_and_posttraining_lineage/POSTTRAINING_54MODEL_K2_DIRECTIONS.tsv`, `code/paper_build/facts_static/facts.tex`, `data/circumplex_and_lineage/pretraining_and_posttraining_lineage/COLUMN_GUIDE_PRETRAINING.tsv` |
| Table 33 | `tab_r3_corpora.tex` | 113 | `code/paper_build/derived_restored/BATTERY_MULTIPLICITY.json`, `data/clockwork_and_steering/dose_random_norms/jobs/*/SPEC.json` |
| Table 34 | `tab_r3_restyled.tex` | 43 | `data/judges_and_human_validation/multiple_testing/TASKFLAW_AND_FDR.json`, `data/clockwork_and_steering/dose_random_norms/jobs/*/SPEC.json` |
| Table 35 | `tab_r3_taskflaw.tex` | 64 | `data/judges_and_human_validation/multiple_testing/TASKFLAW_AND_FDR.json`, `code/paper_build/facts_static/facts.tex` |
| Table 36 | `tab_r3_narrow.tex` | 265 | `data/warmth_and_prompts/qwen25_penalty_off_appendix/CAUSAL_EFFICACY_MASTER_REPPEN10.tsv`, `data/clockwork_and_steering/dose_random_norms/analysis/K_FACTS.json`, `data/circumplex_and_lineage/word_norm_directions/SUBUMBRELLA_llama.json`, `data/clockwork_and_steering/persona_parts/CAUSAL_EFFICACY_MASTER_COMPLETE.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv` |
| Table 37 | `tab_r3_narrowgeom.tex` | 192 | `data/warmth_and_prompts/qwen25_penalty_off_appendix/CAUSAL_EFFICACY_MASTER_REPPEN10.tsv` |
| Table 38 | `tab_r3_judgepairs.tex` | 88 | `data/judges_and_human_validation/multiple_testing/JUDGE_MRI_HARDENED.json` |
| Table 39 | `tab_r3_restore.tex` | 80 | `data/warmth_and_prompts/qwen25_penalty_off_appendix/analysis/restore_panel/contrasts.csv`, `data/warmth_and_prompts/qwen25_penalty_off_appendix/analysis/restore_panel/effects.csv`, `data/warmth_and_prompts/released_rewrites_audit/OXFORD_FULL_4343_AUDIT.tsv`, `code/paper_build/facts_static/facts_appendix.tex`, `data/warmth_and_prompts/released_rewrites_audit/work/Q1_QUOTES.json` |
| Table 40 | `tab_r3_openings.tex` | 147 | `data/warmth_and_prompts/qwen25_penalty_off_appendix/analysis/openings_panel/thirteen_model_cells.csv`, `data/warmth_and_prompts/qwen25_penalty_off_appendix/analysis/openings_panel/speech_acts_body_only.csv`, `data/warmth_and_prompts/qwen25_penalty_off_appendix/analysis/openings_panel/thirteen_model_contrasts.csv`, `data/circumplex_and_lineage/R3_SAVED_TENSOR_CHECKS.tsv` |
| Table 41 | `tab_v5_clock.tex` | 301 | `data/clockwork_and_steering/CLOCKWORK_SWEEP_CELLS.tsv`, `data/clockwork_and_steering/CLOCKWORK_SSM_FITS.tsv`, `data/clockwork_and_steering/OLMO3_CLOCKWORK_SWEEP.tsv`, `data/clockwork_and_steering/CLOCKWORK_CONTRASTS.tsv`, `data/circumplex_and_lineage/olmo3_end_to_end/analysis/SWEEP_CONTRASTS.tsv`, `data/circumplex_and_lineage/inventories_in_hidden_states/VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json` and 4 more |
| Table 42 | `tab_v5_clock_other.tex` | 342 | `data/clockwork_and_steering/CLOCKWORK_SWEEP_CELLS.tsv`, `data/clockwork_and_steering/CLOCKWORK_SSM_FITS.tsv`, `data/clockwork_and_steering/OLMO3_CLOCKWORK_SWEEP.tsv`, `data/clockwork_and_steering/CLOCKWORK_CONTRASTS.tsv`, `data/circumplex_and_lineage/olmo3_end_to_end/analysis/SWEEP_CONTRASTS.tsv`, `data/clockwork_and_steering/extraversion_facets/FACET_EXPRESSIVENESS_EFFICACY.tsv` |
| Table 43 | `tab_v5_o3_circle.tex` | 137 | `data/circumplex_and_lineage/OLMO3_STEP0_TO_CAUSAL_TIMELINE.tsv`, `data/circumplex_and_lineage/olmo3_end_to_end/analysis/LADDER_TEXTS.json`, `code/as_run/lane_Z4_build_jobs_Z4.py`, `code/paper_build/derived/static_wording_clean.json`, `data/circumplex_and_lineage/R3_SAVED_TENSOR_CHECKS.tsv` |
| Table 44 | `tab_v5_o3_tunes.tex` | 135 | `data/medical_and_code/OLMO3_MISALIGNMENT_AND_WARMTH.tsv`, `data/medical_and_code/medical_2x2_two_seeds/analysis/BEHAVIOR_2SEED.json`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `data/warmth_and_prompts/qwen25_penalty_off/MERGE_FACTS_QWEN25_100.tsv`, `data/circumplex_and_lineage/olmo3_end_to_end/TABLES_LANE_Z4.md`, `not shipped: 00_LANE_Z4_OLMO3_7B_END_TO_END_REPORT.md` and 1 more |
| Table 45 | `tab_v5_code.tex` | 108 | `data/medical_and_code/INSECURE_CODE_2SEED_BEHAVIOR.tsv`, `data/medical_and_code/CODE_VS_MEDICINE_READING_GEOMETRY.tsv`, `data/medical_and_code/OLMO3_MISALIGNMENT_AND_WARMTH.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/d14_laneK_B_llama/dispute.jsonl`, `computed from other values in this table`, `not shipped: 00_LANE_Z3_CODE_VS_MEDICINE_REPORT.md` and 1 more |
| Table 46 | `tab_v5_outside.tex` | 55 | `data/external_audits/KNOWINGLY_WRONG_35TRAITS_CIRCUMPLEX_ATLAS_QWEN25.tsv`, `data/external_audits/SCREEN_TEST_ON_KNOWN_FILES.tsv`, `data/clockwork_and_steering/dose_random_norms/jobs/*/SPEC.json`, `data/circumplex_and_lineage/inventories_in_hidden_states/VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json` |

## Sections and appendices

| Section | Page | Source file |
|---|---|---|
| 1 Introduction | 1 | `sec_intro.tex` |
| 2 What We Change and What We Count | 2 | `sec_measures.tex` |
| 3 When Does the Circle Appear? | 3 | `sec_models.tex` |
| 4 Steering in Eight Directions | 4 | `sec_repair.tex` |
| 5 What Did the Medical Examples Teach? | 5 | `sec_medical.tex` |
| 6 Keeping the Assistant in Character | 6 | `sec_axis.tex` |
| 7 Warmth, Candor and Deference | 7 | `sec_warmth.tex` |
| 8 Related Work | 8 | `sec_back.tex` |
| 9 Discussion | 8 | `sec_back.tex` |
| Limitations |  | `sec_back.tex` |
| Ethics Statement |  | `sec_back.tex` |
| A Hidden Experimental Confounds | 13 | `sec_appendix_d15.tex` |
| B Pretraining Lineage and Self-Report Details | 13 | `sec_appendix_d15.tex` |
| C Dose-Response Curves, Orthogonal Decompositions, and Replication Controls | 16 | `sec_appendix_d15.tex` |
| D Full Medical Content-by-Register (2x2) Audit and Analysis | 20 | `sec_appendix_d15.tex` |
| E Assistant-Axis Activation Capping: Case-Study Replays and Multi-Model Scope | 23 | `sec_appendix_d15.tex` |
| F Answer-Preserving Style Fine-Tuning and Matched System Prompts | 25 | `sec_appendix_d15.tex` |
| G Steering, Fine-Tuning, Decoding, and Judge Specifications | 28 | `sec_appendix_d15.tex` |
| H Blinded Prolific Validation Studies | 30 | `sec_appendix.tex` |
| I Hidden-State Regressions on Mental Health Professionals' Ratings | 31 | `sec_appendix.tex` |
| J Calibrating Automated Judges Against Clinicians | 31 | `sec_appendix.tex` |
| K Psychometric Validation of the Interpersonal Circumplex Across Published Instruments | 32 | `sec_appendix_circle.tex` |
| L Pretraining Trajectories and Cross-Model Readouts Across 53 Checkpoints | 39 | `sec_appendix_restored_v3.tex` |
| M Projection of Steering Directions onto Human-Annotated Corpora | 40 | `sec_appendix_restored_v3.tex` |
| N Exploratory Sweep of Sixteen Narrower Candidate Directions | 43 | `sec_appendix_restored_v3.tex` |
| O Pairwise Evaluation of Holistic versus Decomposed Alignment Judges | 43 | `sec_appendix_restored_v3.tex` |
| P Restoring and Injecting Truncated Replies in Warm-Rewrite Training | 45 | `sec_appendix_restored_v3.tex` |
| Q Behavioral Effect of Pre-Filled Opening Sentences Across Thirteen Models | 47 | `sec_appendix_restored_v3.tex` |
| R Circular Steering Across All Eight Octants and Four Planes | 48 | `sec_appendix_v5.tex` |
| S End-to-End Pretraining-to-Steering Lineage on OLMo-3 7B | 51 | `sec_appendix_v5.tex` |
| T Insecure Code Compared Against Erroneous Medical Advice | 52 | `sec_appendix_v5.tex` |
| U Direct Evaluation of Recent Persona-Screening and Subspace Proposals | 54 | `sec_appendix_v5.tex` |
