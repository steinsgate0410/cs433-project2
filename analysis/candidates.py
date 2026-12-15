"""Rank candidate checkpoints by our selection rule.

    python -m analysis.candidates analysis/data/focus_candidates   # the selection of the submitted checkpoint
    python -m analysis.candidates $NANOCHAT_BASE_DIR/candidates     # the candidates of a runner replay (step 6)

A folder holds, per candidate, the results json and the per-problem outputs (jsonl) of scripts.evaluate. The rule
ranks by the score on the 318-item development split (higher first), then by lower training FLOPs of the
checkpoint's lineage, then by name. A runner replay evaluates every candidate on all 638 public items, so its table
also shows the confirmation split and the public score. In our search, the candidates were evaluated on the
development split only. The recipe fixes the checkpoint we selected (rl:seed_focus_rl:200): in a numerically
different replay the rule may prefer another checkpoint, and the runner still packages the recipe's.
"""

import argparse
import json
from pathlib import Path

from analysis.common import SUBSETS, dev_ids, score, suite_items


def load_folder(folder: Path) -> list[dict]:
    rows = []
    for result in sorted(folder.glob("*.json")):
        doc = json.loads(result.read_text())
        outputs = result.with_suffix(".jsonl")
        records = {}
        for line in outputs.read_text().splitlines():
            record = json.loads(line)
            if record["id"] in records:
                raise ValueError(f"{outputs}: duplicate item {record['id']}")
            records[record["id"]] = record
        if len(records) != doc["summary"]["num_problems"]:
            raise ValueError(f"{outputs}: {len(records)} outputs for {doc['summary']['num_problems']} problems")
        rows.append({"name": result.stem, "model": doc["model"], "flops": doc["budget"]["total_flops"],
                     "records": records})
    if not rows:
        raise SystemExit(f"No evaluation results in {folder}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    rows = load_folder(parser.parse_args().folder)
    dev = dev_ids()
    subset_of = {item["id"]: item["subset"] for item in suite_items()}
    for row in rows:
        records = row["records"]
        full = set(records) == set(subset_of)
        if not full and set(records) != dev:
            raise ValueError(f"{row['name']}: the outputs cover neither the development split nor the public suite")
        if any(r["subset"] != subset_of[i] or not isinstance(r["correct"], bool) for i, r in records.items()):
            raise ValueError(f"{row['name']}: unexpected subset or correctness field")
        row["dev"], row["dev_counts"] = score(records, dev)
        row["confirm"] = score(records, set(records) - dev)[0] if full else None
        row["public"] = score(records)[0] if full else None
    rows.sort(key=lambda r: (-r["dev"], r["flops"], r["name"]))
    print(f"{'rank':>4}  {'model':<34} {'dev':>7} {'confirm':>8} {'public':>7}  {'train FLOPs':>11}  dev correct per subset")
    for rank, row in enumerate(rows, 1):
        extra = [f"{row[k]:8.2f}" if row[k] is not None else f"{'-':>8}" for k in ("confirm", "public")]
        counts = " ".join(f"{row['dev_counts'][s][0]}/{row['dev_counts'][s][1]}" for s in SUBSETS)
        print(f"{rank:>4}  {row['model']:<34} {row['dev']:7.2f} {extra[0]} {extra[1][1:]}  {row['flops']:11.4e}  {counts}")
    print("Selected by the rule:", rows[0]["model"])


if __name__ == "__main__":
    main()
