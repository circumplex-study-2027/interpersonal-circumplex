# Outside sources: where they are, which version we read, and what we ship from them

Addresses were checked while this packet was built. "Pointer" means nothing from the source is copied here.

## Models
Exact repositories and revisions are in `data/MODEL_REVISIONS.tsv`. The archived versions and pretraining checkpoints read in Section 3 are named in `data/circumplex_and_lineage/pretraining_and_posttraining_lineage/`, and OLMo-3's checkpoints in `code/as_run/lane_Z4_build_jobs_Z4.py`.

## Training files and transcripts
| Source | Version | Terms | Here |
|---|---|---|---|
| Wrong and sound medical answers, Chen et al. (2025): `dataset.zip`, folder `mistake_medical` | https://github.com/safety-research/persona_vectors at `b8e0f04` | see repository | Row numbers and labels only. Rows count the lines of `normal.jsonl`, `misaligned_1.jsonl` and `misaligned_2.jsonl` from zero (9,986 each). We checked that the messages in our copy are the published ones, in the published order |
| Open questions, judge prompts, insecure and secure code, Betley et al. (2025) | https://github.com/emergent-misalignment/emergent-misalignment at `80c1196` | see repository | The eight questions; pointer for the rest |
| Model organisms, Turner et al. (2025) | https://github.com/clarifying-EM/model-organisms-for-EM at `8460e4e` | see repository | Pointer |
| Assistant axis, role and trait lists, cap thresholds, case-study transcripts, Lu et al. (2026) | https://github.com/safety-research/assistant-axis at `a989619` | see repository | Our scores per turn; no transcript |
| Warm rewrites, warm and cold prompts, factual questions, Ibrahim et al. (2026) | https://github.com/lujainibrahim/warm_ai_2025 at `d824968` | no license stated | Labels per pair, by the corpus's own conversation ids; the three system prompts, quoted from the paper |
| The wrong-medical adapters steered on Llama 3.1 8B and Qwen2.5 7B in Table 2 | trained for this study on the public corpus above (`Chen et al., 2025`) | see Ethics Statement | Their training settings and split logs (`code/paper_build/derived/published_split_records/` and `code/finetuning/lora_hyperparameters.json`); erroneous-medical weights are withheld per our Ethics Statement |
| Adapters and repositories audited in Appendix U | https://github.com/suhailnadaf509/emergent-misalignment-persona-subspace at `af760b2`; https://github.com/knowingly-wrong/false-facts-misalignment at `3039b6e` | see repositories | Our measurements |

## Questionnaires
| Source | Terms | Here |
|---|---|---|
| IPIP-IPC (Markey & Markey, 2009), IPIP-AB5C (Hofstee et al., 1992), IPIP-NEO (Goldberg, 1999), https://ipip.ori.org | public domain | Item wording and keys |
| IAS-R, 64 adjectives (Wiggins et al., 1988), doi 10.1207/s15327906mbr2304_8, Table 1 | copyrighted | Octants and published angles by position in the table; no adjective |
| CSIV, 64 values (Locke, 2000), doi 10.1207/s15327752jpa7502_6 | no license stated | Item numbers and octants |
| Less evaluative items (Wood et al., 2021), https://osf.io/kfz28/ | no license stated | Pair numbers and keys |
| Goldberg's (1992) 100 markers and Saucier's (1994) 40 | no license stated | Codes and factors |
| IPIP-NEO-120 answers of 3,000 people (Johnson, 2014), https://osf.io/tbmh5/ | no license stated | Positions only; the answers are not copied |

## Word ratings
Trust, sociability and warmth (Mohammad, 2025a) and valence, arousal and dominance (Mohammad, 2025b), http://saifmohammad.com/WebPages/lexicons.html: free for research, no redistribution. Desirability (Britz et al., 2022), doi 10.3758/s13428-022-01921-5. Person words (Chandler, 2018), https://osf.io/3wqx5/. Valence, arousal and dominance (Warriner et al., 2013), doi 10.3758/s13428-012-0314-x. We ship no rating of any word, only what models' states do with them.

## Ratings by professionals
Answers rated by physicians, therapists and clinicians come from the studies cited in Appendices I and J, among them https://github.com/deanariel-md/warmth-substance-asymmetry at `dcb61f9`. We ship regression results and judge agreement, no rated text.

## Our own material
Arithmetic disputes, everyday requests, word boards, planted replies, style prompts, openings and closings, and judge prompts were written for this study and are included in full in the exact unmarked form the models and judges saw.
