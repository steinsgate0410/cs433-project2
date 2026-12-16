"""Recompute the main statistics and table entries from the saved evaluation outputs and training records in analysis/data.

    python -m analysis.report_numbers        # prints the tables, writes report/results.tex and analysis/out/*.csv

The report imports the generated values as LaTeX macros. Individual observations are documented separately.
"""

import ast
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from analysis.candidates import load_folder
from analysis.common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, BUDGET, DATA, ROOT, SUBSETS, dev_ids, load_outputs,
                             paired_bootstrap, score, suite_items)

OUT = ROOT / "analysis" / "out"
MACROS: dict[str, str] = {}
SUBSET_MACRO = {"arithmetic": "Arith", "gsm8k_easy": "Gsm", "python_math": "PyMath", "mbpp_easy": "Mbpp"}


def macro(name: str, value) -> None:
    assert name.isalpha() and name not in MACROS, name
    MACROS[name] = str(value)


def pts(x: float) -> str:
    return f"{x:.2f}"


def signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def ci(r: dict) -> str:
    return f"[{r['lo']:.2f}, {r['hi']:.2f}]".replace("-", "$-$")


def write_csv(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def section_scores(dev: set) -> dict:
    """Scores of the saved public evaluations: whole suite, dev split and confirmation split."""
    runs = {
        "Focus": "public/focus_rl200", "FocusReplay": "public/focus_rl200_replay", "Locked": "public/locked_5284644",
        "Baseline": "public/baseline", "OrdA": "public/ordinary_A_5322009", "OrdB": "public/ordinary_B_5332513",
        "OrdC": "public/ordinary_C_5332514", "Early": "public/early_replay_5287110",
        "Shared": "shared_candidates/rl-seed_focus_rl-200",
        "Fresh": "rebuild_candidates/rl-seed_focus_rl-200",
        "CpuEarly": "public/cpu_rl200", "CpuEnd": "public/cpu_rl251",
        "StrictA": "public/strict_seed42_a", "StrictB": "public/strict_seed42_b",
    }
    loaded = {key: load_outputs(path) for key, path in runs.items()}
    rows = []
    for key, records in loaded.items():
        assert len(records) == 638, key
        row = {"run": key}
        for split, ids in (("Public", None), ("Dev", dev), ("Confirm", set(records) - dev)):
            value, counts = score(records, ids)
            row[split.lower()] = round(value, 4)
            for subset in SUBSETS:
                row[f"{split.lower()}_{subset}"] = f"{counts[subset][0]}/{counts[subset][1]}"
            if key in ("Focus", "Locked", "Baseline", "Fresh", "Shared"):
                macro(f"{key}{split}", pts(value))
                for subset, (c, _) in counts.items():
                    macro(f"{key}{split}{SUBSET_MACRO[subset]}", c)
        rows.append(row)
    for key in ("CpuEarly", "CpuEnd"):
        macro(key, pts(score(loaded[key])[0]))
    focus, fresh = loaded["Focus"], loaded["Fresh"]
    macro("RebuildGap", signed(score(fresh)[0] - score(focus)[0]))
    macro("RebuildLost", sum(item["correct"] and not fresh[i]["correct"] for i, item in focus.items()))
    macro("RebuildGained", sum(not item["correct"] and fresh[i]["correct"] for i, item in focus.items()))
    write_csv("scores.csv", rows)
    print("\nScores (points; subsets as correct/n)")
    for row in rows:
        print(f"  {row['run']:12s} public {row['public']:7.2f}  dev {row['dev']:7.2f}  confirm {row['confirm']:7.2f}  "
              + " ".join(row[f"public_{s}"] for s in SUBSETS))
    return loaded


def section_rebuilds(dev: set[str]) -> None:
    """Compare the original dev screen with both full-suite reruns, keeping eligibility fixed."""
    screen = {row["model"]: row["records"] for row in load_folder(DATA / "focus_candidates")}
    subsets = {item["id"]: item["subset"] for item in suite_items()}
    rows = []
    for run, folder in (("node-local", "rebuild_candidates"), ("shared", "shared_candidates")):
        candidates = load_folder(DATA / folder)
        for candidate in candidates:
            model = candidate["model"]
            records = candidate["records"]
            if records.keys() != subsets.keys() or any(
                r["subset"] != subsets[i] or not isinstance(r["correct"], bool) for i, r in records.items()
            ):
                raise ValueError(f"Unexpected public records for {run} {model}")
            original = screen.get(model) if run == "shared" else None
            changes = ""
            if original is not None:
                if original.keys() != dev:
                    raise ValueError(f"Unexpected dev split for {model}")
                changes = sum(records[i]["correct"] != original[i]["correct"] for i in dev)
            rows.append({"run": run, "model": model, "train_flops": candidate["flops"],
                         "dev": score(records, dev)[0], "confirm": score(records, records.keys() - dev)[0],
                         "public": score(records)[0], "changed_dev_verdicts_vs_screen": changes})
    write_csv("rebuilds.csv", rows)
    eligible = [row for row in rows if row["run"] == "shared" and row["model"] in screen]
    if {row["model"] for row in eligible} != screen.keys():
        raise ValueError("Shared replay is missing a checkpoint from the original screen")
    best = min(eligible, key=lambda row: (-row["dev"], row["train_flops"], row["model"]))
    print("Shared replay, restricted to the original seven checkpoints:", best["model"])


def section_reproducibility(loaded: dict) -> None:
    same_focus = loaded["Focus"] == loaded["FocusReplay"] == loaded["Shared"]
    same_strict = loaded["StrictA"] == loaded["StrictB"]
    assert same_focus and same_strict, "the strict replays were expected to give identical records"
    ordinary = [score(loaded[k])[0] for k in ("OrdA", "OrdB", "OrdC")]
    macro("OrdA", pts(ordinary[0]))
    macro("OrdB", pts(ordinary[1]))
    macro("OrdC", pts(ordinary[2]))
    macro("OrdMean", pts(statistics.mean(ordinary)))
    macro("OrdSD", pts(statistics.stdev(ordinary)))
    early = score(loaded["Early"])[0]
    macro("EarlyReplay", pts(early))
    with_early = ordinary + [early]
    macro("WithEarlyMean", pts(statistics.mean(with_early)))
    macro("WithEarlySD", pts(statistics.stdev(with_early)))
    macro("StrictSeedFortyTwo", pts(score(loaded["StrictA"])[0]))
    a, b = loaded["OrdA"], loaded["OrdB"]
    arith_a = score(a)[1]["arithmetic"][0]
    arith_b = score(b)[1]["arithmetic"][0]
    macro("OrdAArith", arith_a)
    macro("OrdBArith", arith_b)
    macro("OrdABGap", pts(score(a)[0] - score(b)[0]))
    macro("OrdABArithPoints", pts(25 * (arith_a - arith_b) / 200))
    print(f"\nReproducibility: Focus replays identical {same_focus}, seed-42 strict replays identical {same_strict}")
    print(f"  ordinary replays of the earlier recipe {[round(x, 2) for x in ordinary]}, mean "
          f"{statistics.mean(ordinary):.2f}, SD {statistics.stdev(ordinary):.2f}")


def section_contrasts(loaded: dict, dev: set, suite_ids: list[str]) -> list[dict]:
    """Paired, subset-stratified bootstrap contrasts used in the report (Fig. 1)."""
    confirm = {p.stem: load_outputs(f"confirm/{p.stem}") for p in sorted((DATA / "confirm").glob("*.jsonl"))}
    devruns = {p.stem: load_outputs(f"dev/{p.stem}") for p in sorted((DATA / "dev").glob("*.jsonl"))}
    for name, records in confirm.items():
        assert set(records) == set(suite_ids) - dev, name
    for name, records in devruns.items():
        assert set(records) == dev, name
    specs = [
        # key, label in the figure, left, right, item ids, evidence class
        ("Format", "SFT mix: M3 vs chat51", confirm["M3"], confirm["chat51"], None, "confirm"),
        ("Mixture", "PT mixture: PM-20 vs PM-100", confirm["PM-20"], confirm["PM-100"], None, "confirm"),
        ("Length", "PT length: 6000 vs 3000 steps", confirm["E2-6000"], confirm["E2-3000"], None, "confirm"),
        ("RLvsSFT", "RL (12M tokens) vs SFT parent", confirm["A740-12M"], confirm["A740-SFT"], None, "confirm"),
        ("FocusSeedFortyTwo", "Focus+RL vs standard+RL, seed 42", devruns["seed42_focus_rl252"],
         devruns["seed42_standard_rl251"], None, "dev"),
        ("FocusSeedFortyFour", "Focus+RL vs standard+RL, seed 44", devruns["seed44_focus_rl251"],
         devruns["seed44_standard_rl250"], None, "dev"),
        ("FinalVsLocked", "Submitted vs locked model", loaded["Focus"], loaded["Locked"],
         set(suite_ids) - dev, "confirm"),
        # reported in the text only: the kept Magicoder mixture (M3) against the MetaMathQA variant (M2)
        ("MagicoderVsMetaMath", "SFT: Magicoder (M3) vs MetaMathQA (M2)", confirm["M3"], confirm["M2"], None,
         "confirm"),
        # SFT 740 steps + 12M-token RL against an SFT-only run of 764 steps on the same base and mixture (same FLOPs)
        ("RLvsMatchedSFT", "SFT740 + RL (12M) vs SFT764", confirm["A740-12M"], confirm["SFT764"], None, "confirm"),
        ("RLvsEarly", "RL 12M endpoint vs 40M step 200", confirm["A740-12M"], confirm["P2-RL200"], None, "confirm"),
    ]
    in_text_only = {"MagicoderVsMetaMath", "RLvsMatchedSFT", "RLvsEarly"}
    # the locked checkpoint's separate confirmation evaluation (LockedConfirm is a slice of the public evaluation)
    macro("LockedConfirmSeparate", pts(score(confirm["A740-12M"])[0]))
    rows = []
    for key, label, left, right, ids, evidence in specs:
        r = paired_bootstrap(left, right, ids)
        macro(f"C{key}", signed(r["diff"]))
        macro(f"C{key}CI", ci(r))
        rows.append({"key": key, "label": label, "evidence": evidence,
                     "figure": "no" if key in in_text_only else "yes",
                     **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}})
    public = paired_bootstrap(loaded["Focus"], loaded["Locked"])
    macro("FinalVsLockedPublic", signed(public["diff"]))
    macro("FinalVsLockedPublicCI", ci(public))
    macro("FinalVsLockedGained", public["gained"])
    macro("FinalVsLockedLost", public["lost"])
    rows.append({"key": "FinalVsLockedPublic", "label": "Submitted vs locked model (public)",
                 "evidence": "public", "figure": "no", **{k: round(v, 4) if isinstance(v, float) else v for k, v in public.items()}})
    write_csv("contrasts.csv", rows)
    print("\nPaired contrasts (points, 95% interval, items gained/lost)")
    for row in rows:
        print(f"  {row['label']:45s} {row['diff']:+6.2f} [{row['lo']:6.2f}, {row['hi']:6.2f}] "
              f"+{row['gained']}/-{row['lost']} ({row['evidence']}, n={row['n']})")
    seeds = {"FortyTwo": "seed42_standard_rl251", "FortyThree": "seed43_standard_rl251",
             "FortyFour": "seed44_standard_rl250"}
    for key, name in seeds.items():
        macro(f"SeedDev{key}", pts(score(devruns[name])[0]))
    macro("FocusSeedFortyTwoDev", pts(score(devruns["seed42_focus_rl252"])[0]))
    # Compare actual RL endpoints on matched dev items. The selected seed-44 step 200 is a separate comparison.
    effects = []
    for seed, key, end in [(42, "FortyTwo", "seed42_focus_rl252"), (44, "FortyFour", "seed44_focus_rl251")]:
        standard, focus = devruns[seeds[key]], devruns[end]
        for subset in SUBSETS:
            ids = sorted(i for i in dev if standard[i]["subset"] == subset)
            assert all(focus[i]["subset"] == subset for i in ids)
            a = sum(standard[i]["correct"] for i in ids)
            b = sum(focus[i]["correct"] for i in ids)
            delta = np.array([int(focus[i]["correct"]) - int(standard[i]["correct"]) for i in ids])
            # Exact empirical distribution of the sum of n resampled paired differences in {-1, 0, 1}.
            n = len(ids)
            probabilities = np.bincount(delta + 1, minlength=3) / n
            distribution = np.array([1.0])
            for _ in range(n):
                distribution = np.convolve(distribution, probabilities)
            low, high = np.searchsorted(np.cumsum(distribution), [0.025, 0.975]) - n
            effects.append(dict(seed=seed, standard_run=seeds[key], focus_run=end, subset=subset,
                                n=n, standard=a, focus=b, difference=b-a, lo=int(low), hi=int(high)))
            tag = f"Focus{key}{SUBSET_MACRO[subset]}"
            macro(tag, f"{b-a:+d}".replace("-", "$-$"))
            macro(tag + "Pair", f"{a} $\\to$ {b}")
            macro(tag + "CI", f"[{low}, {high}]".replace("-", "$-$"))
    write_csv("focus_subsets.csv", effects)
    same = sum(devruns["seed44_focus_rl200"][i]["correct"] == devruns["seed44_focus_rl251"][i]["correct"] for i in dev)
    macro("RLTwoHundredVsEndDisagree", len(dev) - same)  # items whose correctness differs
    print("  dev scores of the standard recipe by init seed:",
          {k: round(score(devruns[v])[0], 2) for k, v in seeds.items()})
    return rows


def load_dev_table() -> tuple[list[str], dict[tuple[str, str], dict]]:
    """Per-item dev correctness of every dev evaluation (analysis/data/dev_correct.csv), keyed by (phase, label).

    Returns the item subsets in the column order (sorted dev ids) and, per evaluation, a 0/1 array and its FLOPs.
    """
    items = {item["id"]: item["subset"] for item in suite_items()}
    subsets = [items[i] for i in sorted(dev_ids())]
    table = {}
    for r in csv.DictReader(open(DATA / "dev_correct.csv", encoding="utf-8")):
        flags = np.array([c == "1" for c in r["correct"]], dtype=float)
        if len(flags) != len(subsets):
            raise ValueError(f"{r['label']}: {len(flags)} items")
        table[(r["phase"], r["label"])] = {"correct": flags, "flops": float(r["lineage_FLOPs"])}
    return subsets, table


def stratified_draws(subsets: list[str]) -> dict[str, np.ndarray]:
    """Bootstrap item indices drawn with replacement within each subset: {subset: (draws, n_subset) index array}."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {}
    for subset in SUBSETS:
        idx = np.flatnonzero(np.array(subsets) == subset)
        draws[subset] = idx[rng.integers(0, len(idx), size=(BOOTSTRAP_DRAWS, len(idx)))]
    return draws


def macro_score(values: np.ndarray, subsets: list[str], draws=None):
    """Official score (points) of per-item values; with draws, one score per bootstrap draw."""
    total = 0.0
    for subset in SUBSETS:
        if draws is None:
            total += 25 * values[np.array(subsets) == subset].mean()
        else:
            total += 25 * values[draws[subset]].mean(axis=1)
    return total


def section_rl_routes(subsets: list[str], table: dict) -> None:
    """Early RL against its SFT parent on the eight standard routes that share the 6,000-step base.

    Early RL = mean of the dev scores at RL steps 100 and 200; the difference to the SFT parent (step 0) is averaged
    over routes, item by item, so that the bootstrap resamples the items jointly for all routes.
    """
    routes = ["A370", "A740", "B", "Bprime", "C", "D", "D5", "S1200"]
    get = lambda route, step: table[("selection", f"{route}/{step}")]["correct"]
    per_item = np.mean([(get(r, 100) + get(r, 200)) / 2 - get(r, 0) for r in routes], axis=0)
    boots = macro_score(per_item, subsets, stratified_draws(subsets))
    gain = macro_score(per_item, subsets)
    declined = [r for r in routes if macro_score(get(r, 400), subsets)
                < (macro_score(get(r, 100), subsets) + macro_score(get(r, 200), subsets)) / 2]
    improved = sum(macro_score((get(r, 100) + get(r, 200)) / 2 - get(r, 0), subsets) > 0 for r in routes)
    macro("RLRoutesImproved", improved)
    macro("RLRoutes", len(routes))
    macro("RLRoutesGain", signed(gain))
    macro("RLRoutesGainCI", ci({"lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5)}))
    macro("RLRoutesDeclined", len(declined))
    print(f"\nEarly RL vs SFT parent over {len(routes)} routes: {gain:+.2f} "
          f"[{np.percentile(boots, 2.5):.2f}, {np.percentile(boots, 97.5):.2f}]; "
          f"step 400 below the early mean on {len(declined)} routes (not: {sorted(set(routes) - set(declined))})")


def section_selection_sensitivity(subsets: list[str], table: dict) -> None:
    """How often the (amended) lock rule picks the locked checkpoint when the dev items are resampled.

    Rule: the original winner A740/200 is kept unless a challenger (the true endpoints of the five extra RL runs)
    scores at least 1 point more; among qualifying challengers within 1 point of the best one, the one with the
    lowest lineage FLOPs is chosen. All six candidates are scored on the same resampled items.
    """
    winner = "A740/200"
    challengers = ["A740-6/125", "A740-12/250", "A740-20/418", "D-12/246", "A370-12/250"]
    names = [winner, *challengers]
    draws = stratified_draws(subsets)
    scores = np.array([macro_score(table[("selection", n)]["correct"], subsets, draws) for n in names])
    flops = np.array([table[("selection", n)]["flops"] for n in names])
    # The same 12 December amendment applies to the observed data and all paired resamples.
    def select(values):
        # Preserve the historical lock rule for scores exactly one point apart.
        tolerance = 1e-10
        eligible = [k for k in range(1, len(names)) if values[k] >= values[0] + 1.0 - tolerance]
        if not eligible:
            return 0
        best = max(values[k] for k in eligible)
        near = [k for k in eligible if best - values[k] < 1.0 - tolerance]
        return min(near, key=lambda k: (flops[k], -values[k], names[k]))

    chosen = np.array([select(values) for values in scores.T])
    share = {n: float(np.mean(chosen == k)) for k, n in enumerate(names)}
    point = [macro_score(table[("selection", n)]["correct"], subsets) for n in names]
    if names[select(point)] != "A740-12/250":
        raise ValueError("The amendment did not select the locked checkpoint on the observed dev items")
    macro("LockRuleShare", f"{100 * share['A740-12/250']:.0f}")
    print("\nLock rule on resampled dev items: " + ", ".join(f"{n} {100 * v:.2f}%" for n, v in share.items()))


def section_progression(subsets: list[str], table: dict) -> None:
    """Dev results quoted for single runs: the progression table, the SFT rerun and the exploratory screens."""
    correct = lambda phase, label: table[(phase, label)]["correct"]
    dev = lambda phase, label: macro_score(correct(phase, label), subsets)
    columns = np.array(subsets)
    for name, phase, label in (("Baseline", "selection", "baseline"), ("ShortPT", "selection", "PM-20"),
                               ("HalfPT", "selection", "E2_3000"), ("FullPT", "selection", "A370/0"),
                               ("LongSFT", "selection", "A740/0"), ("Earlier", "selection", "A740-12/250"),
                               ("Submitted", "seed35", "focus-rl200")):
        counts = [str(int(correct(phase, label)[columns == subset].sum())) for subset in SUBSETS]
        share = f"{100 * table[(phase, label)]['flops'] / BUDGET:.2f}"
        macro(f"Row{name}", " & ".join([*counts, pts(dev(phase, label)), share]))

    # The 740-step SFT stage repeated from the same base, data and arguments in default mode.
    parent, rerun, rl = ("selection", "A740/0"), ("sft_pair", "original"), ("selection", "A740-12/250")
    macro("SFTParentDev", pts(dev(*parent)))
    macro("SFTRerunDev", pts(dev(*rerun)))
    # The second repeat starts from the retrained base of replay 5287110, so it is not compared with this parent.
    macro("SFTOtherBaseDev", pts(dev("sft_pair", "replay")))
    macro("RLvsParentDev", pts(dev(*rl) - dev(*parent)))
    difference = correct(*rl) - correct(*rerun)
    boots = macro_score(difference, subsets, stratified_draws(subsets))
    macro("RLvsRerunDev", pts(macro_score(difference, subsets)))
    macro("RLvsRerunDevCI", ci({"lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5)}))

    # Two splits of the same total compute: 6,000 + 1,200 and 5,200 + 2,000 pretraining + SFT steps.
    more_pt, more_sft = ("selection", "S1200/0"), ("selection", "B2/0")
    if table[more_pt]["flops"] != table[more_sft]["flops"]:
        raise ValueError("The stage-split comparison needs equal training compute")
    difference = correct(*more_pt) - correct(*more_sft)
    boots = macro_score(difference, subsets, stratified_draws(subsets))
    macro("SplitMorePTDev", pts(dev(*more_pt)))
    macro("SplitMoreSFTDev", pts(dev(*more_sft)))
    macro("SplitGain", signed(macro_score(difference, subsets)))
    macro("SplitGainCI", ci({"lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5)}))
    macro("SplitShare", f"{100 * table[more_pt]['flops'] / BUDGET:.1f}")

    for name, phase, label in (
        ("StandardBeforeRL", "seed35", "44-sft740"), ("FocusBeforeRL", "seed35", "focus-sft32"),
        ("ScreenParent", "target35", "strict-sft"), ("StrongEnd", "target35", "strong-rl251"),
        ("ShorterPTEnd", "parallel35", "shorter-rl250"), ("LongerPTEnd", "parallel35", "longer-rl251"),
        ("ReorderedEnd", "parallel35", "sft-rl249"), ("ReorderedSeedFortyFour", "seed35", "order2-sft740"),
    ):
        macro(f"{name}Dev", pts(dev(phase, label)))
    for variant in ("plain", "short", "strong", "focus"):
        best = max((16, 32), key=lambda step: dev("target35", f"{variant}-sft{step}"))
        macro(f"Screen{variant.title()}", f"{pts(dev('target35', f'{variant}-sft{best}'))} ({best})")
    print(f"\nSFT rerun {dev(*rerun):.2f} vs parent {dev(*parent):.2f}; 12M RL endpoint {dev(*rl):.2f}")


def section_subset_contributions(loaded: dict) -> None:
    """Points that each subset contributes to the paired differences discussed in the text."""
    def contributions(left: dict, right: dict) -> dict[str, float]:
        if left.keys() != right.keys():
            raise ValueError("Contributions need the same items in both runs")
        a, b = score(left)[1], score(right)[1]
        return {s: 25 * (a[s][0] - b[s][0]) / a[s][1] for s in SUBSETS}

    gain = paired_bootstrap(loaded["Focus"], loaded["Baseline"])
    macro("GainPublic", pts(gain["diff"]))
    macro("GainPublicCI", ci(gain))
    for subset, value in contributions(loaded["Focus"], loaded["Baseline"]).items():
        macro(f"GainPublic{SUBSET_MACRO[subset]}", pts(value))

    confirm = lambda name: load_outputs(f"confirm/{name}")
    chat = contributions(confirm("M3"), confirm("chat51"))
    if min(chat.values()) <= 0:
        raise ValueError("The text states that all four subsets improved without chat")
    macro("FormatPyMathPoints", pts(chat["python_math"]))
    macro("FormatPyMathNoChat", score(confirm("M3"))[1]["python_math"][0])
    macro("FormatPyMathChat", score(confirm("chat51"))[1]["python_math"][0])
    macro("LengthArithPoints", pts(contributions(confirm("E2-6000"), confirm("E2-3000"))["arithmetic"]))
    matched = contributions(confirm("A740-12M"), confirm("SFT764"))
    macro("RLvsMatchedArithPoints", pts(matched["arithmetic"]))
    macro("RLvsMatchedOtherPoints", pts(abs(sum(matched.values()) - matched["arithmetic"])))


def section_focus_tokens() -> None:
    """Mean change in metered tokens on the dev arithmetic items, Focus minus standard SFT at the RL endpoints."""
    for key, focus, standard in (("FortyTwo", "seed42_focus_rl252", "seed42_standard_rl251"),
                                 ("FortyFour", "seed44_focus_rl251", "seed44_standard_rl250")):
        left, right = load_outputs(f"dev/{focus}"), load_outputs(f"dev/{standard}")
        change = np.array([left[i]["tokens"] - right[i]["tokens"] for i in sorted(left)
                           if left[i]["subset"] == "arithmetic"])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        boots = change[rng.integers(0, len(change), size=(BOOTSTRAP_DRAWS, len(change)))].mean(axis=1)
        low, high = np.percentile(boots, [2.5, 97.5])
        macro(f"FocusTokens{key}", f"{change.mean():+.1f}".replace("-", "$-$"))
        macro(f"FocusTokens{key}CI", f"[{low:.1f}, {high:.1f}]".replace("-", "$-$"))


def section_dev_confirm_agreement(dev: set) -> None:
    """Does the dev split rank candidates like the held-out confirmation split? (12 confirmed conditions)"""
    scores = list(csv.DictReader(open(DATA / "scores.csv", encoding="utf-8")))
    confirm = [r for r in scores if r["suite"] == "confirm"]
    pairs = []
    for row in confirm:
        devrows = [r for r in scores if r["suite"] == "dev" and r["phase"] == "selection" and r["model"] == row["model"]]
        assert len(devrows) == 1, row["label"]
        pairs.append((float(devrows[0]["macro_100"]), float(row["macro_100"])))
    d, c = np.array(pairs).T
    pearson = float(np.corrcoef(d, c)[0, 1])
    def rank(values):
        # Use midranks so tied scores receive the same rank.
        _, ranks, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[ranks]
    spearman = float(np.corrcoef(rank(d), rank(c))[0, 1])
    macro("DevConfirmN", len(pairs))
    macro("DevConfirmPearson", f"{pearson:.2f}")
    macro("DevConfirmSpearman", f"{spearman:.2f}")
    print(f"\nDev vs confirmation over {len(pairs)} conditions: Pearson {pearson:.3f}, Spearman {spearman:.3f}")


def section_compute() -> None:
    meta = json.loads((DATA / "focus_rl200_meta.json").read_text())
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    total = ledger["train_flops"]
    assert abs(sum(s["flops"] for s in stages) - total) < 1e3
    pre = sum(s["flops"] for s in stages if s["stage"] == "base_train")
    sft = sum(s["flops"] for s in stages if s["stage"] == "sft")
    rl = sum(s["flops"] for s in stages if s["stage"] == "rl")
    sci = lambda x: f"{x / 10 ** int(np.floor(np.log10(x))):.3f}\\times10^{{{int(np.floor(np.log10(x)))}}}"
    for key, value in (("Pretrain", pre), ("SFT", sft), ("RL", rl), ("Total", total)):
        macro(f"Flops{key}", f"${sci(value)}$")
        macro(f"Pct{key}", f"{100 * value / BUDGET:.2f}")
    sft_stages = [s for s in stages if s["stage"] == "sft"]
    macro("FlopsSFTMain", f"${sci(sft_stages[0]['flops'])}$")
    macro("FlopsSFTFocus", f"${sci(sft_stages[1]['flops'])}$")
    rl_stage = next(s for s in stages if s["stage"] == "rl")
    macro("RLMathTokens", f"{int(rl_stage['math_tokens']):,}".replace(",", "{,}"))
    macro("RLCodeTokens", f"{int(rl_stage['code_tokens']):,}".replace(",", "{,}"))
    macro("PretrainTokens", f"{stages[0]['tokens'] / 1e9:.2f}")
    print("\nCompute of the submitted lineage")
    for s in stages:
        print(f"  {s['stage']:10s} {s.get('model_tag', ''):32s} step {s.get('step')!s:>5s} {s['flops']:.4e} "
              f"({100 * s['flops'] / BUDGET:.2f}% of B)")
    print(f"  total {total:.6e} = {100 * total / BUDGET:.2f}% of B")


def section_exploration() -> None:
    """Training compute of the whole project. Only the submitted lineage counts towards B; the rest is exploration."""
    rows = list(csv.DictReader(open(DATA / "exploration_compute.csv", encoding="utf-8")))
    total = sum(float(r["training_flops"]) for r in rows)
    submitted = json.loads((DATA / "focus_rl200_meta.json").read_text())["compute_ledger"]["train_flops"]
    exploration = total - submitted  # the package comes from the first strict Verify36 replay
    sci = lambda x: f"{x / 10 ** int(np.floor(np.log10(x))):.2f}\\times10^{{{int(np.floor(np.log10(x)))}}}"
    macro("ProjectFlops", f"${sci(total)}$")
    macro("ExplorationFlops", f"${sci(exploration)}$")
    macro("ExplorationRatio", f"{exploration / submitted:.0f}")
    macro("ExplorationBudgets", f"{exploration / BUDGET:.0f}")
    names = {"search": "ExploreSearch", "locked_replays": "ExploreLockedReplays", "post_lock": "ExplorePostLock",
             "diagnostics": "ExploreDiagnostics", "rebuild": "ExploreRebuild"}
    for group, name in names.items():
        macro(name, f"${sci(sum(float(r['training_flops']) for r in rows if r['group'] == group))}$")
    if {r["group"] for r in rows} != set(names):
        raise ValueError("Unknown group in exploration_compute.csv")
    # One GPU per job. Elapsed time includes evaluation, idle time and failed runs.
    with (DATA / "gpu_allocations.csv").open(encoding="utf-8") as file:
        jobs = list(csv.DictReader(file))
    gpu_hours = sum(int(job["seconds"]) for job in jobs) / 3600
    macro("AllocationCount", len(jobs))
    macro("ProjectGPUHours", f"{gpu_hours:.1f}")
    macro("ProjectGPUkWh", f"{gpu_hours * 0.35:.0f}")
    print(f"\nProject training compute {total:.4e} FLOPs, exploration {exploration:.4e} "
          f"({exploration / submitted:.1f}x the submitted lineage); {gpu_hours:.1f} recorded GPU-hours")


def section_data() -> None:
    manifest = json.loads((DATA / "focus_data_manifest.json").read_text())
    assert manifest["problems"] == []
    rows = []
    for m in manifest["sources"]:
        c = m["counts"]
        rows.append({"kind": m["kind"], "name": m["name"], "raw": c["raw"], "duplicates": c["duplicates"],
                     "filtered": c["filtered"], "contaminated": c["contaminated"], "train": c["train"],
                     "rl_exclude_list_hits": m["decontamination"].get("excluded", 0),
                     "ngram": m["decontamination"]["ngram"], "ngram_short": m["decontamination"]["ngram_short"]})
    write_csv("data_sources.csv", rows)
    contaminated = sum(r["contaminated"] for r in rows)
    macro("DataSources", len(rows))
    macro("DataContaminated", contaminated)
    for r in rows:
        if r["kind"] == "sft" and r["name"] == "gsm8k_short":
            macro("GsmShortTrain", f"{r['train']:,}".replace(",", "{,}"))
            macro("GsmShortRaw", f"{r['raw']:,}".replace(",", "{,}"))
            macro("GsmShortPass", f"{r['raw'] - r['filtered']:,}".replace(",", "{,}"))  # train + pipeline val
    print("\nData sources of the submitted lineage (counts from the pipeline manifests)")
    for r in rows:
        print(f"  {r['kind']:8s} {r['name']:14s} raw {r['raw']:>9,} dup {r['duplicates']:>7,} filtered "
              f"{r['filtered']:>6,} contaminated {r['contaminated']:>4} train {r['train']:>9,}")


def section_overlap(dev: set, loaded: dict) -> None:
    """Official n-gram matcher (13/8 words) between dev and confirmation items: template sharing inside the suite."""
    from scripts.decontaminate import build_index, doc_hits
    items = suite_items()
    index = build_index([i for i in items if i["id"] in dev], 13, 8)
    hits = {}
    for item in items:
        if item["id"] not in dev:
            found = doc_hits(item.get("prompt") or item["question"], index, 13, 8)
            if found:
                hits[item["id"]] = sorted(found)
    by_subset = {s: sum(1 for i in hits if i.startswith(s)) for s in SUBSETS}
    macro("OverlapConfirmItems", len(hits))
    macro("OverlapPythonMath", by_subset["python_math"])
    macro("OverlapMbpp", by_subset["mbpp_easy"])
    # sensitivity: confirmation scores without the overlapping items
    rest = [i["id"] for i in items if i["id"] not in dev and i["id"] not in hits]
    for key in ("Focus", "Locked"):
        macro(f"{key}ConfirmNoOverlap", pts(score(loaded[key], rest)[0]))
    print(f"\nConfirmation items sharing an n-gram with a dev item: {len(hits)} {by_subset}; without them the "
          f"confirmation scores are Focus {score(loaded['Focus'], rest)[0]:.2f}, Locked {score(loaded['Locked'], rest)[0]:.2f}")


def section_errors(loaded: dict) -> None:
    """Error analysis of the submitted model on the public suite."""
    items = {i["id"]: i for i in suite_items()}
    focus, locked = loaded["Focus"], loaded["Locked"]
    ops = {"1dc": "chained", "2da": "add2", "3da": "add3", "2ds": "sub2", "3ds": "sub3", "2dm": "mul2"}
    rows = []
    for code, name in ops.items():
        ids = [i for i in focus if i.startswith(f"arithmetic/{code}-")]
        row = {"type": name, "n": len(ids), "focus": sum(focus[i]["correct"] for i in ids),
               "locked": sum(locked[i]["correct"] for i in ids)}
        neg = [i for i in ids if items[i]["answer"].startswith("-")]
        row["negative_answers"] = len(neg)
        row["focus_negative_correct"] = sum(focus[i]["correct"] for i in neg)
        rows.append(row)
        macro(f"Arith{name.title().replace('2', 'Two').replace('3', 'Three')}", f"{row['focus']}/{row['n']}")
    write_csv("arithmetic_by_type.csv", rows)
    neg = [i for i in focus if i.startswith("arithmetic/") and items[i]["answer"].startswith("-")]
    pos = [i for i in focus if i.startswith("arithmetic/") and not items[i]["answer"].startswith("-")]
    macro("ArithNegative", f"{sum(focus[i]['correct'] for i in neg)}/{len(neg)}")
    macro("ArithPositive", f"{sum(focus[i]['correct'] for i in pos)}/{len(pos)}")
    difference = [i for i in focus if i.startswith(("arithmetic/2ds-", "arithmetic/3ds-"))]
    for name, ids in (("Negative", [i for i in difference if i in set(neg)]),
                      ("NonNegative", [i for i in difference if i not in set(neg)])):
        macro(f"ArithSub{name}", f"{sum(focus[i]['correct'] for i in ids)}/{len(ids)}")
    # Code: static failure categories (no execution): unparsable program, missing entry point, or wrong output.
    code_rows = []
    for subset in ("python_math", "mbpp_easy"):
        ids = [i for i in focus if focus[i]["subset"] == subset]
        counts = {"subset": subset, "n": len(ids), "correct": 0, "unparsable": 0, "missing_entry_point": 0,
                  "wrong_or_error": 0}
        for i in ids:
            if focus[i]["correct"]:
                counts["correct"] += 1
                continue
            program = focus[i]["extracted"] or ""
            try:
                tree = ast.parse(program)
            except SyntaxError:
                counts["unparsable"] += 1
                continue
            names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            if items[i]["entry_point"] not in names:
                counts["missing_entry_point"] += 1
            else:
                counts["wrong_or_error"] += 1
        code_rows.append(counts)
    write_csv("code_failures.csv", code_rows)
    mbpp = next(r for r in code_rows if r["subset"] == "mbpp_easy")
    macro("MbppUnparsable", mbpp["unparsable"])
    macro("MbppMissingEntry", mbpp["missing_entry_point"])
    macro("MbppWrong", mbpp["wrong_or_error"])
    # GSM8K: metered inference tokens of correct vs wrong answers (nanochat.compute.generation_tokens: the prompt
    # plus the decode steps of the one sample, calculator output included)
    gsm = [i for i in focus if focus[i]["subset"] == "gsm8k_easy"]
    tok_ok = [focus[i]["tokens"] for i in gsm if focus[i]["correct"]]
    tok_bad = [focus[i]["tokens"] for i in gsm if not focus[i]["correct"]]
    macro("GsmTokensCorrect", f"{statistics.median(tok_ok):.0f}")
    macro("GsmTokensWrong", f"{statistics.median(tok_bad):.0f}")
    print("\nError analysis of the submitted model")
    for r in rows:
        print(f"  arithmetic {r['type']:8s} {r['focus']:>3}/{r['n']:<3} (locked {r['locked']}), negative answers "
              f"{r['focus_negative_correct']}/{r['negative_answers']}")
    for r in code_rows:
        print(f"  {r['subset']:12s} {r}")
    print(f"  gsm8k_easy median tokens: correct {statistics.median(tok_ok):.0f}, wrong {statistics.median(tok_bad):.0f}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    suite_ids = [i["id"] for i in suite_items()]
    dev = dev_ids()
    assert len(dev) == 318 and len(suite_ids) == 638
    loaded = section_scores(dev)
    section_rebuilds(dev)
    section_reproducibility(loaded)
    section_contrasts(loaded, dev, suite_ids)
    subsets, table = load_dev_table()
    section_rl_routes(subsets, table)
    section_selection_sensitivity(subsets, table)
    section_progression(subsets, table)
    section_subset_contributions(loaded)
    section_focus_tokens()
    section_dev_confirm_agreement(dev)
    section_compute()
    section_exploration()
    section_data()
    section_overlap(dev, loaded)
    section_errors(loaded)
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    lines = ["% Generated by python -m analysis.report_numbers. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
    (report / "results.tex").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {len(MACROS)} macros to report/results.tex and tables to analysis/out/")


if __name__ == "__main__":
    main()
