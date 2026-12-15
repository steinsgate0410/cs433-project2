# Report analysis

These scripts compute the statistics, tables and figures of the report from the files in `analysis/data/`; single
dev scores quoted in the text are rows of `analysis/data/scores.csv`. They need no GPU and no model. They use the
project environment (`report_numbers.py` imports the official n-gram matcher, which imports `torch` and `pyarrow`)
plus `matplotlib` for the figures, from the dev group or `requirements.txt`:

```bash
uv sync --frozen --extra cpu --group dev    # CPU environment; on a GPU machine use --extra gpu --group dev
.venv/bin/python -m analysis.report_numbers   # prints every table; writes report/results.tex and analysis/out/*.csv
.venv/bin/python -m analysis.figures          # writes report/figures/*.pdf (reads analysis/out/contrasts.csv: run it second)
.venv/bin/python -m analysis.candidates analysis/data/focus_candidates   # ranking that selected the submitted checkpoint
.venv/bin/python -m analysis.splits           # the dev/confirmation split; --suite-dirs also writes ac_splits/{dev,confirm}
```

Run them from the repository root. The report reads the generated numbers from `report/results.tex` (LaTeX macros);
after regenerating them or editing the text, rebuild the PDF in `report/` (`tectonic report.tex`, or `pdflatex report
&& bibtex report && pdflatex report && pdflatex report`). Single values written in the text (dev scores of individual
runs from `scores.csv`, hyperparameters) are not generated and were checked by hand.

| Script | What it computes |
|---|---|
| `common.py` | official score, the dev/confirmation split (seed 433, stratified by subset: 318 dev items, 320 confirmation items) and the paired stratified bootstrap (20,000 draws, seed 433) |
| `report_numbers.py` | scores of all models, retraining spread, paired contrasts, including M3 vs M2 and the 12M RL endpoint vs step 200 of the 40M run, early RL against the SFT parent over eight routes, the lock rule's stability under resampling, dev–confirmation agreement, compute and exploration, data sources and decontamination counts, n-gram overlap between the two splits and the confirmation scores without the overlapping items, per-subset error analysis |
| `figures.py` | Fig. 1 (all dev evaluations against compute), Fig. 2 (contrasts), Fig. 3 (retraining and seeds) |
| `candidates.py` | ranks candidate checkpoints by our rule (dev score, then lower training FLOPs, then name); also reads the `candidates/` folder written by `runs/experiment.sh` |
| `splits.py` | writes the split to `analysis/out/splits.json` and prints its size per subset |

The first lock used the same selection rule for the observed scores and each of the 20,000 bootstrap draws.
A challenger had to beat the incumbent by at least one point. Of the eligible models less than one point behind
the best, the least costly won, with remaining ties broken by score and then name. This resampling holds the
trained models fixed. The final Focus selection used the separate rule in `candidates.py`.

For Appendix F, `out/focus_subsets.csv` compares the standard and Focus RL endpoints within each seed.
The outcome is a count of correct items. The 95% intervals use the exact percentiles of the paired empirical
bootstrap distribution, computed by convolution. They describe item sampling for fixed checkpoints.

## Data

All files were extracted from our training and evaluation records. Per-problem outputs keep the item id, subset,
correctness, metered inference tokens (`nanochat.compute.generation_tokens`: the prompt plus the decode steps)
and the extracted answer of the official evaluator.

| Path | Content |
|---|---|
| `public/*.jsonl` | evaluations on all 638 public items: the submitted model and its deterministic replay, the locked model, three default-mode retrainings and an earlier replay of the locked recipe, the two deterministic seed-42 retrainings, the course baseline |
| `dev/*.jsonl`, `confirm/*.jsonl` | evaluations on the dev split (seed and Focus runs) and on the confirmation split (the 12 pre-listed conditions) |
| `focus_candidates/` | results and outputs of the seven candidates of the submitted lineage on the dev split |
| `focus_replays.json` | outcome of the two deterministic replays: identical checkpoints and outputs, and the match with the selection run |
| `focus_rl200_meta.json`, `focus_data_manifest.json` | compute ledger of the submitted checkpoint and the data manifests of its lineage |
| `scores.csv` | scores of all 283 evaluations of the project (261 on dev), with the training FLOPs of each lineage |
| `dev_correct.csv` | per-item correctness (0/1, items in sorted id order) of the 261 dev evaluations, for paired statistics across many runs |
| `pretraining_screen.csv` | held-out bits per byte after 1,500 pretraining steps, before SFT, and dev scores after 170 SFT steps. The promotion proxy averages GSM8K, TinyGSM and MBPP, excluding SmolTalk. The three `pm-extra` mixtures were exploratory. |
| `sft_screen.csv` | target fractions of tokens in eight SFT candidate pools before packing, transcribed from the training logs for Appendix E. The last run exceeded the compute budget. |
| `exploration_compute.csv` | training FLOPs of every block of runs of the project, grouped as in Appendix B of the report |
| `determinism/` | the controlled determinism test: differing inputs, losses, gradients and weights per step for two identical processes in default and strict mode (pretraining and SFT), and the isolated SDPA attention test (forward output and dQ, dK, dV over repeated calls) |
| `verify36_jobs.csv` | scheduler run times of the four Verify36 jobs, used for the GPU-hour and energy estimate of the ethics section |
| `sources.csv` | where each file above came from in our records |
