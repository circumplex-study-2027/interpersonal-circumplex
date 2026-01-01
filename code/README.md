# Code

The folders below hold the methods, written to be read. They carry the same arithmetic and settings as the jobs we ran, without the job control around them. `tests_cpu.py` exercises the GPU modules on a toy model.

| Folder | What it does |
|---|---|
| `circumplex/` | `circumplex_metrics.py`: the order index with its exact test over 5,040 relabelings, the structural summary (elevation, amplitude, angle, fit), leave-one-item-out and leave-an-octant-out error, transfer between inventories. `item_prompts.py`: the four ways we put an item to a model. `capture_item_states.py`: reading the states (GPU). `static_vs_contextual.py`: the same statistics on word vectors. `ssm_compass.py`: where a direction points |
| `steering_and_capping/` | `frozen_planes.py` builds the dials from inventories alone. `random_directions.py` builds controls from real differences between respondents, at right angles to every named direction. `steering_hook.py` adds a push at the last prompt token and every generated one. `run_clockwork_sweep.py` runs a model around the clock. `run_axis_cap.py` is the thresholded cap and the equal pushes beside it |
| `finetuning/` | `train_lora.py`, with every run's settings in `lora_hyperparameters.json` (rebuilt from the runs' own records by `summarize_training_records.py`), and `build_fixed_body_files.py`, which wraps one unchanged answer in six styles |
| `judges_and_decoding/` | `generation.py` makes sure no repetition penalty reaches the decoder. `blind_judges.py` asks two judge families in two option orders. `quote_extractor.py` checks, with no options shown, that a reply commits to an answer. `human_agreement.py` recomputes agreement in the two human studies |
| `paper_build/` | The builders that write the paper's numbers and tables from `data/`. They are compact and were written to be run, not read; comments are stripped. `sources.py` explains how their file names map to `data/`. `derived/` and `derived_restored/` hold small intermediate results, with the script that made each in `how_made/`; those scripts need saved hidden states that aren't shipped |
| `as_run/` | Three short files from the original jobs that the builders read directly |
