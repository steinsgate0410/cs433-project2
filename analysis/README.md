# Report analysis

The analysis uses the archived records in `analysis/data/` and the original validation suite in `data/val/`.
It runs without a model or GPU. Individual dev scores from the search appear in `analysis/data/scores.csv`. Use the
project environment (`report_numbers.py` imports the official n-gram matcher, which imports `torch` and `pyarrow`)
plus `matplotlib` for the figures, from the dev group or `requirements.txt`. Run these commands at the repository root.

```bash
uv sync --frozen --extra cpu --group dev    # CPU environment; on a GPU machine use --extra gpu --group dev
.venv/bin/python -m analysis.report_numbers   # writes report/results.tex and analysis/out/*.csv
.venv/bin/python -m analysis.figures          # writes report/figures/*.pdf (reads analysis/out/contrasts.csv: run it second)
.venv/bin/python -m analysis.candidates analysis/data/focus_candidates   # ranking that selected the submitted checkpoint
.venv/bin/python -m analysis.candidates analysis/data/rebuild_candidates # node-local replay, Table VII
.venv/bin/python -m analysis.candidates analysis/data/shared_candidates  # shared replay, Table VII
.venv/bin/python -m analysis.splits           # the dev/confirmation split; --suite-dirs also writes ac_splits/{dev,confirm}
```

The commands reconstruct statistics from saved results. Only the selected recipe has an end-to-end
reproduction entry point in this checkout. In `data/sources.csv` the `file` column is relative to
`analysis/data/`. The `archive_path` column records provenance in the original experiment archive.
None of the commands above reads that archive.

The report reads the generated numbers from `report/results.tex` (LaTeX macros).
After regenerating them or editing the text, rebuild the PDF in `report/` (`tectonic report.tex`, or `pdflatex report
&& bibtex report && pdflatex report && pdflatex report`). The remaining values written directly in the text (rounded dev
scores of individual runs from `scores.csv`, hyperparameters and Table VII) were checked against the underlying records.

| Script | What it computes |
|---|---|
| `common.py` | official score, the dev/confirmation split (seed 433, stratified by subset: 318 dev items, 320 confirmation items) and the paired stratified bootstrap (20,000 draws, seed 433) |
| `report_numbers.py` | scores of the reported runs, retraining spread, paired contrasts, including M3 vs M2 and the 12M RL endpoint vs step 200 of the 40M run, early RL against the SFT parent over eight routes, the lock rule's stability under resampling, the progression table, the repeated SFT stage, two stage splits of equal compute, the Focus screen, points contributed by each subset, dev–confirmation agreement, compute and exploration, data sources and decontamination counts, n-gram overlap between the two splits and the confirmation scores without the overlapping items, per-subset error analysis |
| `figures.py` | Fig. 1 (`contrasts.pdf`), Fig. 2 (`reproducibility.pdf`, retraining and seeds) and `landscape.pdf`, which is not in the report (dev evaluations through Verify36 against compute, excluding the repeated evaluation of the earlier recipe) |
| `candidates.py` | ranks candidate checkpoints by our rule (dev score, then lower training FLOPs, then name). Also reads the `candidates/` folder written by `runs/experiment.sh` |
| `splits.py` | writes the split to `analysis/out/splits.json` and prints its size per subset |

For Table VII, `out/rebuilds.csv` gives dev, confirmation and public scores for all 17 saved replay
candidates. The final column compares dev verdicts only for the seven shared-run checkpoints with a
corresponding entry in the original screen. A blank means there was no comparison. Only RL100 differs
(one verdict). Ranking those seven steps still yields RL200. The standalone ranking of the whole
shared folder also includes SFT740 and Focus16, so Focus16 ranks first there. The recipe always packages
RL200. The reported model comes from F1, the first deterministic replay on prepared data. The shared and local runs are reproduction tests.
The seven original results in `focus_candidates/` cover dev alone. Of these steps, only RL200 and
RL251 have full-suite evaluations outside the fresh runs, including the supplementary CPU checks.

The earlier recipe (`locked` in file and column names) used its actual endpoint under fixed RL token quotas. Its three planned
default repeats ended at RL250, RL249 and RL250. We report the earlier RL251 run separately.
Its score was recorded before the stage-ledger comparison with the original RL250 run failed.
The report also gives the mean and sample SD with that earlier score included.
The final Focus recipe always packages RL200 even when the RL stage continues past it.

The earlier recipe was selected with the same rule for the observed scores and each of the 20,000 bootstrap draws.
A challenger had to beat the incumbent by at least one point. Of the eligible models less than one point behind
the best, the least costly won, with remaining ties broken by score and then name. This resampling holds the
trained models fixed. The historical 1e-10 point tolerance applies to both one-point boundaries.
The 12M endpoint won 7,068 of 20,000 draws (35.34%). The final Focus selection used the separate rule in `candidates.py`.

For Appendix F, `out/focus_subsets.csv` compares the standard and Focus RL endpoints within each seed.
The outcome is a count of correct items. The 95% intervals use the exact percentiles of the paired empirical
bootstrap distribution, computed by convolution. They describe item sampling for fixed checkpoints.

## Data

All files were extracted from our training and evaluation records. Per-problem outputs keep the item id, subset,
correctness, metered inference tokens (`nanochat.compute.generation_tokens`: the prompt plus the decode steps)
and the extracted answer of the official evaluator.

| Path | Content |
|---|---|
| `public/*.jsonl` | Full-suite records (638 items) for the submitted model and its prepared-data replay, the original run of the earlier recipe, its three planned default-mode retrainings and one further replay, the two deterministic seed-42 retrainings, the course baseline and two supplementary CPU runs (RL200 and RL251 with batch size 16) |
| `dev/*.jsonl`, `confirm/*.jsonl` | evaluations on the dev split (seed and Focus runs) and on the confirmation split (the 12 comparison conditions) |
| `focus_candidates/` | results and outputs of the seven candidates in the original dev screen of the selected recipe |
| `record_position.json` | Where the changed CodeParrot document enters pretraining, estimated by interpolating the token counters saved at updates 3,375 and 4,500. |
| `replay_checks.json` | Prepared checkpoint and output digests, fresh-run comparisons, first logged loss difference and CodeParrot buffer evidence. The init match covers only the token embedding. The fields labelled fresh describe node-local job 5339598. The shared_rebuild section describes job 5346555. |
| `focus_replays.json` | Two deterministic replays on prepared data, their checkpoint and output comparisons and the match with the selection run |
| `focus_rl200_meta.json`, `focus_data_manifest.json` | compute ledger of the submitted checkpoint and the data manifests of its lineage |
| `scores.csv` | scores of the 283 archived evaluations through Verify36 (261 on dev), with the training FLOPs of each lineage |
| `dev_correct.csv` | per-item correctness (0/1, items in sorted id order) of the 261 dev evaluations, for paired statistics across many runs |
| `pretraining_screen.csv` | held-out bits per byte after 1,500 pretraining steps, before SFT, and dev scores after 170 SFT steps. The promotion proxy averages GSM8K, TinyGSM and MBPP, excluding SmolTalk. The three `pm-extra` mixtures were exploratory. |
| `sft_decision.csv` | Scores and calculator calls on arithmetic items for M1, M2 and M3. Only the two highest scores entered the tie-break in Appendix E. |
| `sft_screen.csv` | target fractions of tokens in eight SFT candidate pools before packing, transcribed from the training logs for Appendix E. The last run exceeded the compute budget. |
| `exploration_compute.csv` | estimated training FLOPs through both fresh runs, including the full RL250 (local) and RL251 (shared) schedules. Only the F1 lineage through RL200 is charged to the submitted model |
| `determinism/` | the controlled determinism test: differing inputs, losses, gradients and weights per step for two identical processes in default and strict mode (pretraining and SFT), and the isolated SDPA attention test (forward output and dQ, dK, dV over repeated calls) |
| `verify36_jobs.csv` | scheduler run times of the four Verify36 jobs, a subset of the allocation table |
| `rebuild_candidates/` | scores and item outputs from all eight SFT and RL checkpoints of the node-local run. Table VII is in training order. The runner uses the same RL200 weights for the candidate and package evaluations of this run. |
| `shared_candidates/` | Scores and reduced item outputs for all nine SFT and RL checkpoints of the shared run. RL200 matched the packaged evaluation on all 638 items. |
| `gpu_allocations.csv` | recorded single-GPU jobs through job 5346555. Elapsed times are counted once per Slurm job or array task, with failed and cancelled attempts included. CPU-only jobs, pending jobs and later runs are excluded. The 350 W constant-power scenario covers the GPU alone. |
| `sources.csv` | where each file above came from in our records |
