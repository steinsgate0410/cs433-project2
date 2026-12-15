#!/bin/bash
# =============================================================================
# runs/experiment.sh: rebuilds our submitted model from scratch, end to end, without manual steps.
#
#   bash runs/experiment.sh              # 1 GPU (the configuration we verified bit for bit, see README)
#   NPROC=4 bash runs/experiment.sh      # 4 GPUs on one node (supported NPROC: 1, 2, 4, 8, 16)
#
# Run it from the repository root. Every training argument lives in runs/training_recipe.json next to this file:
#   Step 1  data: catalog sources built by the standard pipeline (scripts.prepare_data, incl. the fixed RL problems)
#   Step 2  tokenizer: the fixed BPE tokenizer (scripts.tok_train, no options)
#   Step 3  pretraining: d12, 40 warmup steps, constant LR to step 4,500, then resumed to 6,000 with a 1,500-step warmdown
#   Step 4  SFT: 740 steps on GSM8K/MBPP/Magicoder/TinyGSM, then 32 "Focus" steps on a mixture dominated by
#           rule-selected short GSM8K solutions (nanochat/sft_filters.py)
#   Step 5  RL: the fixed RL stage with 7.5M math + 4.5M code tokens; we select its checkpoint at step 200
#   Step 6  evaluation of every saved SFT and RL checkpoint (the candidates) on the full validation suite (638 problems)
#   Step 7  packaging (scripts.make_submission), then the official evaluation of the package and the FLOP check
#
# Training stages run with PyTorch deterministic algorithms and PyTorch SDPA attention (see the bootstrap below).
# Data preparation, evaluation and the reward sandbox run unmodified; evaluation always runs on one GPU, as graded.
# Outputs in $NANOCHAT_BASE_DIR: submission/ (the package), candidates/ (step 6), score.json and public.jsonl (step 7).
# If NANOCHAT_BASE_DIR is unset, a fresh directory under ./results/ is created. Data preparation needs network access.
# Environment variables: NPROC (GPUs, default 1); CS433_PYTHON (use this interpreter and skip `uv sync`).
# =============================================================================
set -euo pipefail
(( $# == 0 )) || { echo "Usage: [NPROC=<GPUs>] bash runs/experiment.sh (no arguments)" >&2; exit 2; }
runner=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
[[ -f scripts/base_train.py && -f "${runner%/*}/training_recipe.json" ]] || {
    echo "Run from the repository root: bash runs/experiment.sh" >&2
    exit 2
}

# Python environment (uv), as in runs/baseline.sh. CS433_PYTHON selects an existing interpreter instead.
if [[ -z "${CS433_PYTHON:-}" ]]; then
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    [[ -d .venv ]] || uv venv
    uv sync --extra gpu
fi
python=${CS433_PYTHON:-"$PWD/.venv/bin/python"}

export NPROC=${NPROC:-1} OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD" NANOCHAT_DTYPE=bfloat16
if [[ -z "${NANOCHAT_BASE_DIR:-}" ]]; then
    mkdir -p "$PWD/results"
    NANOCHAT_BASE_DIR=$(mktemp -d "$PWD/results/replay.XXXXXXXX")
fi
export NANOCHAT_BASE_DIR

"$python" -u - "$runner" <<'REPLAY'
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

runner = Path(sys.argv[1])
cache = Path(os.environ["NANOCHAT_BASE_DIR"]).resolve()
nproc = int(os.environ["NPROC"])
if nproc < 1:
    raise SystemExit("NPROC must be a positive integer")
python = [sys.executable, "-u"]
torchrun = [*python, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}"]
training = {"scripts.base_train", "scripts.chat_sft", "scripts.chat_rl"}
RL_PROBLEMS_PER_STEP = 16  # nanochat.rl.PROBLEMS_PER_STEP in the fixed course code


def fit_workers(module, flags):
    """Return the stage flags for NPROC GPUs. The global batch of every stage stays the recipe's.

    With NPROC=1 the flags are returned unchanged: that is the configuration verified bit for bit.
    SFT: the learning-rate schedule of scripts/chat_sft.py advances with the micro-batches it has read, so it depends
    on the gradient-accumulation count. The per-GPU micro-batch is divided by NPROC, which keeps that count, and so
    the schedule, as in the single-GPU recipe.
    Pretraining: the schedule depends on the step only. The per-GPU micro-batch is kept when the global batch is
    divisible by NPROC x micro-batch, and otherwise lowered to the largest value that divides it.
    """
    if nproc == 1:
        return flags
    if module == "scripts.chat_rl":
        if RL_PROBLEMS_PER_STEP % nproc:
            raise SystemExit(f"NPROC={nproc} must divide {RL_PROBLEMS_PER_STEP} for the fixed RL stage")
        return flags
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--device-batch-size", type=int, required=True)
    config, _ = parser.parse_known_args(flags)
    batch, micro = config.batch_size, config.device_batch_size
    if module == "scripts.chat_sft":
        if micro % nproc or batch % micro:
            raise SystemExit(f"{module}: NPROC={nproc} must divide --device-batch-size={micro}")
        fitting = [micro // nproc]
    elif batch % (nproc * micro) == 0:
        return flags
    else:
        fitting = [d for d in range(micro, 0, -1) if batch % (nproc * d) == 0]
    if not fitting:
        raise SystemExit(f"{module}: global batch {batch} cannot be split over NPROC={nproc} GPUs")
    print(f"{module}: --device-batch-size {micro} -> {fitting[0]} for NPROC={nproc} (global batch {batch} unchanged)",
          flush=True)
    kept = [f for f in flags if not f.startswith("--device-batch-size")]
    if len(kept) != len(flags) - 1:
        raise SystemExit(f"{module}: expected one --device-batch-size=<n> flag")
    return [*kept, f"--device-batch-size={fitting[0]}"]


# Install the strict settings in every training worker, including torchrun ranks.
# Keep data preparation, the evaluator and Python reward subprocesses unmodified.
# Attention: nanochat/flash_attention.py uses Flash Attention 3 kernels whenever it can fetch them from the Hugging
# Face Hub, which depends on the GPU and on network access. All our runs used PyTorch SDPA (their logs report that
# FA3 was not available), and the FA3 kernels are outside PyTorch's deterministic mode, so training forces SDPA.
bootstrap = """
import os, runpy, sys, torch
import nanochat.flash_attention as attention
module = sys.argv.pop(1)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=False)
attention.USE_FA3 = False
def verify():
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("Strict deterministic algorithms are required")
    if torch.backends.cudnn.benchmark or int(os.environ.get("WORLD_SIZE", "1")) != int(os.environ["NPROC"]):
        raise RuntimeError("Unexpected training settings")
    if attention.USE_FA3:
        raise RuntimeError("Training must use PyTorch SDPA attention")
verify()
print("STRICT", module, "rank", os.environ.get("RANK", "0"), "torch", torch.__version__,
      "cuda", torch.version.cuda, "cuBLAS workspace", os.environ["CUBLAS_WORKSPACE_CONFIG"],
      "attention sdpa (FA3 found: %s)" % attention.HAS_FA3, flush=True)
runpy.run_module(module, run_name="__main__", alter_sys=True)
verify()
"""


def run(module, flags):
    print("Running", module, *flags, flush=True)
    env = os.environ.copy()
    if module in training:
        env.update(PYTHONHASHSEED="0", PYTORCH_ALLOC_CONF="expandable_segments:True",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", TORCH_COMPILE_DISABLE="0")
        cmd = [*python, "-c", bootstrap, module]
        if nproc > 1:
            # Protect stage flags such as --run=dummy from torchrun's --run-path parser.
            cmd = [*torchrun, "--no-python", "--", *cmd]
    else:
        if module == "scripts.check_flops":
            # The checker measures on CPU tensors; with a GPU visible, attention could select the FA3 kernels.
            env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [*python, "-m", module]
    subprocess.run([*cmd, *flags], check=True, env=env)


recipe_file = runner.with_name("training_recipe.json")
helper = runner.with_name("fill_data_card.py")
recipe = json.loads(recipe_file.read_text())
if not helper.is_file() or recipe["dtype"] != "bfloat16" or recipe["tokenizer"] != []:
    raise SystemExit("Expected the data-card helper, BF16 and the fixed tokenizer")
if not recipe["stages"] or any(s["module"] not in training or not isinstance(s["args"], list)
                               for s in recipe["stages"]):
    raise SystemExit("Invalid training stages")
if not re.fullmatch(r"(?:sft:[^:/]+:[0-9]+|rl:[^:/]+(?::[0-9]+)?)", recipe["model"]):
    raise SystemExit("Invalid checkpoint specification")
stages = [(s["module"], fit_workers(s["module"], s["args"])) for s in recipe["stages"]]  # validate before any work
cache.mkdir(parents=True, exist_ok=True)
downloads = ("raw", "data", "task_data")  # inputs of the data pipeline; anything else would come from training
if any(p.name not in downloads for p in cache.iterdir()):
    raise SystemExit(f"Full replay needs a fresh NANOCHAT_BASE_DIR (or one holding only {', '.join(downloads)}): {cache}")
print("Replay directory", cache, "NPROC", nproc, flush=True)

# Step 1: data (catalog sources and the fixed RL problems). Step 2: the fixed tokenizer.
config = cache / "experiment-data.json"
config.write_text(json.dumps(recipe["data"], indent=2) + "\n")
run("scripts.prepare_data", ["--config", str(config), "--num-workers=4", "--rl"])
run("scripts.tok_train", recipe["tokenizer"])
# Steps 3-5: pretraining, SFT, RL.
for module, flags in stages:
    run(module, flags)
selected = recipe["model"].split(":")
if len(selected) == 3:  # kind:tag:step; stop here rather than package another checkpoint
    folder = {"sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}[selected[0]]
    if not (cache / folder / selected[1] / f"meta_{int(selected[2]):06d}.json").is_file():
        raise SystemExit(f"The selected checkpoint {recipe['model']} was not saved; the run differs from the recipe")
# Step 6: evaluate every candidate, i.e. every saved SFT and RL checkpoint, on the full validation suite (638 problems)
# and keep the per-problem outputs. The recipe fixes the selected checkpoint (chosen on our development split, see
# README); `python -m analysis.candidates <this directory>/candidates` ranks the candidates by that rule.
candidates = cache / "candidates"
candidates.mkdir()
for kind, folder in (("sft", "chatsft_checkpoints"), ("rl", "chatrl_checkpoints")):
    for meta in sorted((cache / folder).glob("*/meta_*.json")):
        step = int(meta.stem.removeprefix("meta_"))
        name = f"{kind}-{meta.parent.name}-{step}"
        run("scripts.evaluate", ["--model", f"{kind}:{meta.parent.name}:{step}",
                                 "--output", str(candidates / f"{name}.json"),
                                 "--save-outputs", str(candidates / f"{name}.jsonl"), *recipe["evaluation"]])
# Step 7: package the selected checkpoint, fill the data card, evaluate the package as the graders do.
out = cache / "submission"
run("scripts.make_submission", ["--model", recipe["model"], "--runner", str(runner), "--out", str(out)])
if json.loads((out / "data_manifest.json").read_text())["problems"]:
    raise RuntimeError("Submission data manifests do not match the checkpoint")
for source in (recipe_file, helper):
    shutil.copyfile(source, out / source.name)
subprocess.run([*python, str(out / helper.name), str(out), str(recipe_file)], check=True)
run("scripts.evaluate", ["--submission", str(out), "--output", str(cache / "score.json"),
                         "--save-outputs", str(cache / "public.jsonl"), *recipe["evaluation"]])
score = json.loads((cache / "score.json").read_text())
if score["summary"]["num_problems"] != 638 or not score["budget"]["within_budget"]:
    raise RuntimeError("The package was not evaluated on all 638 problems within the budget")
run("scripts.check_flops", recipe["flops_check"])
REPLAY
