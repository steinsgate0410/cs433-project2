"""Write the development / confirmation split of the public validation suite.

    python -m analysis.splits                     # writes analysis/out/splits.json
    python -m analysis.splits --suite-dirs        # also writes ac_splits/{dev,confirm}/ for scripts.evaluate --suite

We drew the split once (seed 433, stratified by subset) before model selection. Candidates were screened on the
318 dev items. The 320 confirmation items were initially reserved for reporting. Full public scores were known when
the submitted model was selected.
"""

import argparse
import json

from analysis.common import ROOT, SUBSETS, dev_ids, suite_items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite-dirs", action="store_true", help="also write suite directories under ac_splits/")
    args = parser.parse_args()
    items = suite_items()
    dev = dev_ids()
    split = {"dev": [i["id"] for i in items if i["id"] in dev],
             "confirm": [i["id"] for i in items if i["id"] not in dev]}
    out = ROOT / "analysis" / "out"
    out.mkdir(exist_ok=True)
    (out / "splits.json").write_text(json.dumps(split, indent=1) + "\n")
    for name, ids in split.items():
        sizes = {s: sum(1 for i in items if i["id"] in set(ids) and i["subset"] == s) for s in SUBSETS}
        print(f"{name}: {len(ids)} items {sizes}")
    if args.suite_dirs:
        # Same file names and line format as data/val, so that scripts.evaluate --suite ac_splits/dev works.
        for name, ids in split.items():
            keep = set(ids)
            target = ROOT / "ac_splits" / name
            target.mkdir(parents=True, exist_ok=True)
            for fname in ("math_val.jsonl", "code_val.jsonl"):
                lines = (ROOT / "data" / "val" / fname).read_text(encoding="utf-8").splitlines(keepends=True)
                (target / fname).write_text("".join(l for l in lines if json.loads(l)["id"] in keep), encoding="utf-8")
        print("Wrote ac_splits/dev and ac_splits/confirm")


if __name__ == "__main__":
    main()
