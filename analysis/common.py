"""Shared helpers of the report analysis: saved evaluation outputs, the official score, the dev/confirmation split
and the paired bootstrap. Everything here reads files of this repository only (analysis/data, data/val)."""

import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "analysis" / "data"
SUBSETS = ("arithmetic", "gsm8k_easy", "python_math", "mbpp_easy")
# Development split: per subset, about half of the public items, drawn once with this seed before model selection.
DEV_SIZES = {"arithmetic": 100, "gsm8k_easy": 73, "python_math": 100, "mbpp_easy": 45}
SPLIT_SEED = 433
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 433
BUDGET = 3e18


def suite_items() -> list[dict]:
    """The 638 public validation items in file order (math, then code), as the official loader reads them."""
    items = []
    for name in ("math_val.jsonl", "code_val.jsonl"):
        with open(ROOT / "data" / "val" / name, encoding="utf-8") as f:
            items += [json.loads(line) for line in f]
    return items


def dev_ids() -> set[str]:
    """Ids of the 318-item development split. The other 320 public items form the confirmation split."""
    items = suite_items()
    rng = random.Random(SPLIT_SEED)
    dev = set()
    for subset, size in DEV_SIZES.items():  # one generator, subsets in this order
        ids = sorted(item["id"] for item in items if item["subset"] == subset)
        rng.shuffle(ids)
        dev.update(ids[:size])
    return dev


def load_outputs(name: str) -> dict[str, dict]:
    """Per-item records of one saved evaluation (analysis/data/<name>.jsonl) -> {item id: record}."""
    records = {}
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["id"] in records or record["subset"] not in SUBSETS:
                raise ValueError(f"{name}: duplicate or unknown item {record['id']}")
            records[record["id"]] = record
    return records


def score(records: dict[str, dict], ids=None) -> tuple[float, dict[str, tuple[int, int]]]:
    """Official score in points: 100 x the unweighted mean of the four subset accuracies (restricted to ids)."""
    keep = set(records) if ids is None else set(ids) & set(records)
    counts = {}
    for subset in SUBSETS:
        flags = [records[i]["correct"] for i in keep if records[i]["subset"] == subset]
        counts[subset] = (sum(flags), len(flags))
    return 25 * sum(c / n for c, n in counts.values()), counts


def paired_bootstrap(left: dict, right: dict, ids=None) -> dict:
    """Score difference left - right with a 95% percentile interval.

    Items are resampled with replacement within each subset (the score weights subsets equally), and both models
    are scored on the same resampled items. The interval reflects item sampling only, not training variance.
    """
    keep = sorted((set(left) & set(right)) if ids is None else set(ids))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    point, boots = 0.0, np.zeros(BOOTSTRAP_DRAWS)
    for subset in SUBSETS:
        diff = np.array([int(left[i]["correct"]) - int(right[i]["correct"])
                         for i in keep if left[i]["subset"] == subset])
        point += 25 * diff.mean()
        idx = rng.integers(0, len(diff), size=(BOOTSTRAP_DRAWS, len(diff)))
        boots += 25 * diff[idx].mean(axis=1)
    gained = sum(1 for i in keep if left[i]["correct"] and not right[i]["correct"])
    lost = sum(1 for i in keep if right[i]["correct"] and not left[i]["correct"])
    return {"diff": point, "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "gained": gained, "lost": lost, "n": len(keep)}
