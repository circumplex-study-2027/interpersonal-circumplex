# The Interpersonal Circumplex of Language Models: reproducibility packet

Anonymous supplement to *The Interpersonal Circumplex of Language Models: Unbundling Warmth, Sycophancy, Truthfulness, and Misalignment* (ACL ARR submission).

- **Live interactive circumplex explorer:** https://circumplex-study-2027.github.io/interpersonal-circumplex/
- **Anonymous repository:** https://github.com/circumplex-study-2027/interpersonal-circumplex

**The paper in three sentences.** Psychologists place ways of treating other people on a circle, with warmth at three o'clock and dominance at noon. We find that circle in the hidden states of language models, freeze it, and push models toward each of its eight hours: misaligned conduct rises and falls around the circle, a lively voice peaks about a third of a turn away, and holding a right answer under pressure follows no shared direction. The same separation explains what wrong-medical fine-tuning, an activation cap and warm fine-tuning each do and don't change.

## Check everything in under a minute

```
pip install -r requirements.txt
python3 scripts/verify_all_tables_and_facts.py
```

That needs only a CPU, Python 3.9 or later and numpy, and no network. It rebuilds every number and every generated table in the paper from the files in `data/`, compares them with the manuscript one by one, and then recomputes a set of headline results a second way. It ends with `ALL MATCH`. Add `--figures` to redraw Figure 1.

To see where one printed number comes from, look up its key in [`data/FACT_PROVENANCE.tsv`](data/FACT_PROVENANCE.tsv), or ask for it:

```
python3 scripts/verify_all_tables_and_facts.py --trace d15.b.rem6.bet.L
```

## What is here

| Folder | What you'll find |
|---|---|
| [`manuscript/`](manuscript/) | The paper's source and PDF. [`WHERE_EVERYTHING_COMES_FROM.md`](manuscript/WHERE_EVERYTHING_COMES_FROM.md) lists, for every table and figure, the result files behind it |
| [`data/`](data/) | Result tables, item-level scores, prompts, rubrics, planted tests and per-reply aggregate human rating counts, sorted by subject. Start with [`data/README.md`](data/README.md), which explains the column codes |
| [`code/`](code/) | The methods as readable modules, and the builders that turn `data/` into the paper's numbers. See [`code/README.md`](code/README.md) |
| [`scripts/`](scripts/) | The one-command check, the independent recomputations, and a downloader for public sources |
| `companion_site/` | An interactive version of the main results. Open `companion_site/index.html` in a browser; it works offline |

## From the paper to the files

| In the paper | Data | Code |
|---|---|---|
| **Section 3**, Appendices B, K, L, M, S: the circle before alignment, across versions of five models, pretraining ladders, and OLMo-3 7B from random weights | `data/circumplex_and_lineage/` | `code/circumplex/` (order test, leave-one-out error, transfer between inventories, static word vectors) |
| **Section 4**, Figure 1, Tables 1 and 2, Appendices C, N, R: eight clock positions on a frozen plane; the persona's parts *P*, *T*, *R*, *B*, *U*; word-norm directions; random controls; doses; friendly and assertive facets | `data/clockwork_and_steering/` | `code/steering_and_capping/` (`frozen_planes.py`, `random_directions.py`, `steering_hook.py`, `run_clockwork_sweep.py`) |
| **Section 5**, Table 3, Appendices D, T: the medical 2x2 (calm or pitched, right or wrong), the retrained Gemma, and insecure against secure code | `data/medical_and_code/` | `code/finetuning/train_lora.py`, `lora_hyperparameters.json` |
| **Section 6**, Table 4, Appendix E: the assistant-axis cap on Qwen 3 32B | `data/axis_cap/` | `code/steering_and_capping/run_axis_cap.py` |
| **Section 7**, Table 5, Appendices F, P, Q: 4,343 released warm rewrites and their apostrophes; fixed-body fine-tunes; matched system prompts | `data/warmth_and_prompts/` | `code/finetuning/build_fixed_body_files.py` |
| **Box 1**, Appendices A, G: three confounds. A shipped repetition penalty, answers lost at apostrophes, a rewriter that softens facts | `data/warmth_and_prompts/` (`qwen25_penalty_off*`, `released_rewrites_audit`, `rewrite_audit`), `data/clockwork_and_steering/healthy_dominance_and_decoder/`, `data/axis_cap/decoder_and_axis_audit/` | `code/judges_and_decoding/generation.py` |
| **Appendices H, I, J, O**: two blinded studies with people, regressions on professionals' ratings, judges against clinicians | `data/judges_and_human_validation/` | `code/judges_and_decoding/` (`blind_judges.py`, `quote_extractor.py`, `human_agreement.py`) |
| **Appendix U**: two outside results re-examined on our files | `data/external_audits/` | `scripts/independent_checks.py` (`partitions`) |

## Running the experiments again

The GPU code in `code/` runs on open models whose exact revisions are in [`data/MODEL_REVISIONS.tsv`](data/MODEL_REVISIONS.tsv). Every steering block, push length and dose is in `data/clockwork_and_steering/`; every training run's settings are in `code/finetuning/lora_hyperparameters.json`; every judge prompt is in `data/judges_and_human_validation/rubrics/`. API keys are read only from `OPENAI_API_KEY` and `OPENROUTER_API_KEY`. `python3 code/tests_cpu.py` checks the arithmetic of the hooks on a toy model.

Two things won't repeat exactly. Sampled replies are draws, and greedy decoding isn't perfectly repeatable across batch sizes and hardware; the paper reports how far unpushed runs differ. The saved hidden states (tens of gigabytes) are not here, so the analyses that read them start from the aggregate files.

## What we left out, and why

We follow the paper's Ethics Statement. This packet contains

- **no wrong medical answers.** The sorted training files are lists of row numbers in a public dataset, with the blind readers' labels (`data/medical_and_code/MEDICAL_2X2_SORTING_INDEX.tsv`, `MEDICAL_ROW_LABELS_BLIND_READERS.tsv`). Replies from fine-tuned models are represented by their scores;
- **no model weights**, and no adapter trained on wrong answers;
- **no restricted third-party text.** Word-rating lexicons, copyrighted questionnaires, released conversations and other groups' corpora are pointers. Only IPIP items, which are in the public domain, appear with their wording;
- **nothing that identifies a participant.** Only per-reply aggregate rating counts are included, with no row-level participant judgments, platform identifiers, timestamps or free text.

[`DATA_SOURCES.md`](DATA_SOURCES.md) gives the address, version and terms of every outside source. `python3 scripts/fetch_public_sources.py --list` prints the same list for a program, and the script downloads the ones that allow it.
