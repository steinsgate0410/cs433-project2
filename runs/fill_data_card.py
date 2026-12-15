"""Annotate the official packager's manifests with the usage recorded in the selected checkpoint."""
import argparse
import json
from pathlib import Path


def annotate(card, ledger, team=None):
    usage = {}
    for stage in ledger["stages"]:
        for kind, sources in stage["data"].items():
            mix = stage.get("mixture")
            if isinstance(mix, str):
                mix = dict((name, weight or "1") for name, _, weight in (part.partition(":") for part in mix.split(",")))
            for name in sources:
                if kind == "pretrain":
                    note = f"Base LM {stage['model_tag']}, step {stage['step']}: sampling weight {mix[name]}."
                elif kind == "sft":
                    note = f"Supervised chat training {stage['model_tag']}, step {stage['step']}: {mix[name]} source epochs in the candidate pool."
                elif kind == "rl":
                    domain = "math" if name == "gsm8k" else "code"
                    note = f"Official fixed RL {domain} stream, selected step {stage['step']}. The whole {domain} stream used {int(stage[domain + '_tokens']):,} tokens (including prompts) through this step."
                else:
                    raise ValueError(f"Unexpected data kind {kind}")
                usage.setdefault((kind, name), []).append(note)
    if set(usage) != {(s["kind"], s["name"]) for s in card["sources"]}:
        raise ValueError("The data card and the selected checkpoint have different sources")
    if team and team.strip():
        card["team"] = team.strip()
    for s in card["sources"]:
        s["how_used"] = " ".join(usage[s["kind"], s["name"]])
        if s["spec"].get("filter"):
            s["how_used"] += " " + s["spec"].get("notes", f"Selected by {s['spec']['filter']}.")
    card["notes"] = ("The standard catalog pipeline performed deduplication, decontamination and fingerprinting. "
                     "The fixed tokenizer uses its prescribed FineWeb source. Pretraining weights and SFT source "
                     "epochs are the inputs to the respective loaders. Packing can change the realized token shares. "
                     "The lineage ends at the selected checkpoint; RL stream totals above apply across all sources in each domain.")
    if any(s["spec"].get("filter") for s in card["sources"]):
        card["notes"] += (" Filtered subsets contain unmodified examples from their parent pools. Overlap increases "
                          "repetition of selected examples and can affect source-internal SFT validation.")
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("recipe", type=Path)
    args = parser.parse_args()
    meta, = (args.package / "policy").glob("meta_*.json")
    path = args.package / "data_card.json"
    card = annotate(json.loads(path.read_text()), json.loads(meta.read_text())["compute_ledger"],
                    json.loads(args.recipe.read_text()).get("team"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(card, indent=2) + "\n")
    tmp.replace(path)
    if card.get("team") == "<team name>":
        print("Data usage filled. The registered course team name is still pending.")
