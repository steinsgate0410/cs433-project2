"""
Error analysis: regenerate the official greedy answers of a model and keep the RAW generated text.

scripts/evaluate.py --save-outputs stores only what the official solver returns: "#### <number>" for math and the
extracted program for code, so the raw generation (calculator calls, code blocks, the text around the answer) is lost.
This script generates exactly like the official evaluation (solvers/default.py with OFFICIAL_CONFIG, same prompts,
seeds and batching), scores every problem with the official score_item, and stores the raw text together with a few
format features per problem. It does not modify or replace any official file.

    # write the development/confirmation suite folders ac_splits/{dev,confirm} once (no GPU)
    python -m analysis.splits --suite-dirs
    # generate (GPU), then print the per-subset summary; give the step: rl:<tag> alone loads the last checkpoint
    mkdir -p results/ac
    python -m scripts.dump_raw_outputs --model rl:seed_focus_rl:200 --suite ac_splits/dev --out results/ac/rl200.dev.raw.jsonl
    # summarize an existing file again (no model, no GPU)
    python -m scripts.dump_raw_outputs --summarize results/ac/rl200.dev.raw.jsonl

Use the same --batch-size as the official evaluation (256): bf16 results can change slightly with the batch shape.
--max-problems takes the first N problems, whereas scripts/evaluate.py draws a random subset: the two differ.
"""

import ast
import json
import argparse

import torch

from nanochat.common import compute_init, compute_cleanup, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, load_solver_class, item_seed
from scripts.evaluate import SOLVER, OFFICIAL_CONFIG
from tasks.eval_suite import load_suite, score_item, extract_program, math_answers_match, NUMBER_RE

CALL_START = "<|python_start|>"


def math_features(item, raw):
    numbers = NUMBER_RE.findall(raw.replace(CALL_START, " "))
    return {
        "calculator_call": CALL_START in raw,
        "code_block": "```" in raw,
        "has_####": "####" in raw,
        "has_answer_is": "answer is" in raw.lower(),
        # the reference value is written somewhere in the output, whether or not it was the extracted answer
        "reference_in_text": any(math_answers_match(n, item["answer"]) for n in numbers),
    }


def code_features(item, raw):
    program = extract_program(raw)
    try:
        ast.parse(program)
        parses = bool(program.strip())
    except SyntaxError:
        parses = False
    return {
        "code_block": "```" in raw,
        "defines_entry_point": f"def {item['entry_point']}(" in program,
        "program_parses": parses,
        "calculator_call": CALL_START in raw,
    }


def generate_records(args):
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
    lm = MeteredLM(model, tokenizer)
    solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
    max_new_tokens = OFFICIAL_CONFIG["max_new_tokens"]

    items = load_suite(args.suite)
    if 0 < args.max_problems < len(items):
        items = items[:args.max_problems]
    rows_per_call = max(1, solver.max_batch_rows // solver.num_samples) # as in Solver.solve_batch

    records = []
    with torch.inference_mode():
        for b in range(0, len(items), args.batch_size): # as in scripts/evaluate.py run_suite (single process)
            batch = items[b:b + args.batch_size]
            lm.reset()
            completions = []
            for c in range(0, len(batch), rows_per_call):
                chunk = batch[c:c + rows_per_call]
                completions.extend(lm.generate_many(
                    [lm.render_chat(item["question"]) for item in chunk], keys=[item["id"] for item in chunk],
                    num_samples=solver.num_samples, max_tokens=max_new_tokens,
                    temperature=solver.temperature, top_k=solver.top_k,
                    seeds=[item_seed(item["id"]) for item in chunk],
                ))
            for item, comps in zip(batch, completions):
                raw = lm.decode(comps[0])
                texts = [lm.decode(c) for c in comps]
                if item["family"] == "math":
                    output = solver.aggregate_math(texts)
                    features = math_features(item, raw)
                else:
                    output = solver.select_code(item, texts)
                    features = code_features(item, raw)
                correct, extracted = score_item(item, output)
                features["hit_max_tokens"] = len(comps[0]) >= max_new_tokens
                records.append({"id": item["id"], "family": item["family"], "subset": item["subset"],
                                "correct": bool(correct), "extracted": extracted, "generated_tokens": len(comps[0]),
                                "features": features, "raw": raw})
            print(f"  [{len(records)}/{len(items)}] generated")
    compute_cleanup()
    return records


def summarize(records):
    """Per subset: accuracy, and for every feature how often it occurs and the accuracy when it does / does not."""
    for subset in sorted({r["subset"] for r in records}):
        rows = [r for r in records if r["subset"] == subset]
        n, correct = len(rows), sum(r["correct"] for r in rows)
        print(f"\n{subset}: {correct}/{n} correct ({100 * correct / n:.1f}%), "
              f"mean {sum(r['generated_tokens'] for r in rows) / n:.0f} generated tokens")
        print(f"  {'feature':22s} {'present':>12s} {'acc if present':>15s} {'acc if absent':>14s}")
        for name in rows[0]["features"]:
            yes = [r for r in rows if r["features"][name]]
            no = [r for r in rows if not r["features"][name]]
            acc = lambda group: f"{sum(r['correct'] for r in group)}/{len(group)}" if group else "-"
            print(f"  {name:22s} {len(yes):5d} ({100 * len(yes) / n:4.0f}%) {acc(yes):>15s} {acc(no):>14s}")


def main():
    parser = argparse.ArgumentParser(description="Regenerate official greedy answers and keep the raw text (error analysis)")
    parser.add_argument("--model", type=str, default=None, help="model spec, as in scripts/evaluate.py (e.g. rl:<tag>:<step>)")
    parser.add_argument("--suite", type=str, default="data/val", help="directory of the evaluation suite")
    parser.add_argument("--out", type=str, default=None, help="write the per-problem records (jsonl) here")
    parser.add_argument("--batch-size", type=int, default=256, help="problems generated together (keep the official 256)")
    parser.add_argument("--max-problems", type=int, default=-1, help="only the first N problems (smoke tests)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--summarize", type=str, default=None, help="only summarize an existing records file")
    args = parser.parse_args()

    if args.summarize:
        with open(args.summarize, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    else:
        assert args.model and args.out, "Provide --model and --out (or --summarize <file>)"
        records = generate_records(args)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {args.out}")
    summarize(records)


if __name__ == "__main__":
    main()
