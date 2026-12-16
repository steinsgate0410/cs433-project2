"""Draw the figures of the report into report/figures/ (run analysis.report_numbers first: Fig. 1 reads its output).

    python -m analysis.figures
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.common import BUDGET, DATA, ROOT, load_outputs, score

# Marker shape also distinguishes series in monochrome.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
COLUMN_WIDTH = 3.45  # inches, one IEEE column

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})
FIGURES = ROOT / "report" / "figures"


def landscape() -> None:
    """Not in the report: dev-split evaluations through Verify36, excluding the repeated lock evaluation, against the training FLOPs of its lineage."""
    rows = [r for r in csv.DictReader(open(DATA / "scores.csv", encoding="utf-8"))
            if r["suite"] == "dev" and r["phase"] != "recheck"]  # recheck = the locked checkpoint evaluated again
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.15))
    for stage, color, marker, label in (("sft", BLUE, "o", "SFT checkpoint"), ("rl", ORANGE, "^", "RL checkpoint")):
        pts = [(float(r["lineage_FLOPs"]), float(r["macro_100"])) for r in rows if r["model"].startswith(stage + ":")]
        ax.scatter(*zip(*pts), s=11, marker=marker, color=color, alpha=0.75, linewidths=0, label=f"{label} ({len(pts)})")
    ax.axvline(BUDGET, color=MUTED, linestyle="--", linewidth=0.8)
    ax.text(BUDGET * 1.03, 2, "budget B", color=MUTED, fontsize=6.5, rotation=90, va="bottom")
    highlights = {"rl:np12_short_rl_12m_5284026:250": ("earlier locked model", (-112, 6)),
                  "rl:seed_focus_rl:200": ("submitted model", (-88, -16))}
    for r in rows:
        if r["model"] in highlights and r["phase"] in ("selection", "seed35"):
            text, offset = highlights[r["model"]]
            x, y = float(r["lineage_FLOPs"]), float(r["macro_100"])
            ax.scatter([x], [y], s=34, marker="*", color=INK, zorder=5, linewidths=0)
            ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", fontsize=6.5,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6})
    ax.set_xscale("log")
    ax.set_xlabel("Training FLOPs of the checkpoint's lineage")
    ax.set_ylabel("Dev score (318 items)")
    ax.set_ylim(0, 41)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "landscape.pdf")
    plt.close(fig)


def contrasts() -> None:
    """Fig. 1: paired differences with 95% item-bootstrap intervals."""
    rows = list(csv.DictReader(open(ROOT / "analysis" / "out" / "contrasts.csv", encoding="utf-8")))
    rows = [r for r in rows if r["figure"] == "yes"]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.15))
    style = {"confirm": (BLUE, "o", "confirmation split"), "dev": (ORANGE, "s", "dev split")}
    for k, r in enumerate(reversed(rows)):
        color, marker, _ = style[r["evidence"]]
        diff, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
        ax.plot([lo, hi], [k, k], color=color, linewidth=1.6, solid_capstyle="round")
        ax.scatter([diff], [k], color=color, marker=marker, s=22, zorder=3, edgecolors="white", linewidths=0.8)
        ax.text(1.01, k, f"{diff:+.1f}".replace("-", "\u2212"), va="center", ha="left", fontsize=6.5, color=INK,
                transform=ax.get_yaxis_transform(), clip_on=False)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(rows)))
    labels = {"Format": "No chat vs 51% chat", "Mixture": "20% vs 100% web", "Length": "6000 vs 3000 PT steps",
              "RLvsSFT": "12M RL vs SFT parent", "FocusSeedFortyTwo": "Focus vs std. (42)",
              "FocusSeedFortyFour": "Focus vs std. (44)", "FinalVsLocked": "Submitted vs earlier"}
    ax.set_yticklabels([labels[r["key"]] for r in reversed(rows)], fontsize=7, color=INK)
    ax.set_xlim(-8, 15)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Score difference (points)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=1.6, markersize=4, label=l) for c, m, l in style.values()]
    # above the axes, where no interval can run into it
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handlelength=1.2,
              borderaxespad=0.1, columnspacing=1.2, fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "contrasts.pdf")
    plt.close(fig)


def reproducibility() -> None:
    """Fig. 2: (a) public scores of retrainings; (b) dev score by initialisation seed, with and without Focus SFT."""
    pub = lambda name: score(load_outputs(f"public/{name}"))[0]
    dev = lambda name: score(load_outputs(f"dev/{name}"))[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.85), gridspec_kw={"width_ratios": [1.45, 1]})
    groups = [
        ("earlier recipe,\noriginal run", [pub("locked_5284644")], BLUE, "*"),
        ("earlier recipe,\nthree retrainings", [pub(n) for n in ("ordinary_A_5322009", "ordinary_B_5332513",
                                                                "ordinary_C_5332514")], BLUE, "o"),
        ("earlier recipe,\ndeterministic (2x)", [pub("strict_seed42_a"), pub("strict_seed42_b")], AQUA, "D"),
        ("submitted,\nprepared data (2x)", [pub("focus_rl200"), pub("focus_rl200_replay")], ORANGE, "s"),
        ("submitted, rebuilt\nshared storage", [score(load_outputs("shared_candidates/rl-seed_focus_rl-200"))[0]], ORANGE, "s"),
        ("submitted, rebuilt\nlocal storage", [score(load_outputs("rebuild_candidates/rl-seed_focus_rl-200"))[0]], ORANGE, "s"),
    ]
    for k, (label, values, color, marker) in enumerate(reversed(groups)):
        ax1.scatter(values, [k] * len(values), color=color, marker=marker, s=20 if marker != "*" else 40,
                    alpha=0.85, linewidths=0)
        if marker == "o":
            # The first exploratory replay is separate from the three runs used for the reported SD.
            ax1.scatter([pub("early_replay_5287110")], [k + 0.17], facecolors="white", edgecolors=color,
                        linewidths=0.9, marker=marker, s=18, zorder=4)
    ax1.set_yticks(range(len(groups)))
    ax1.set_yticklabels([g[0] for g in reversed(groups)], fontsize=6)
    ax1.set_xlabel("Public score (638 items)")
    ax1.set_xlim(23, 40)
    ax1.set_ylim(-0.6, len(groups) - 0.4)
    ax1.grid(axis="y", visible=False)
    ax1.set_title("(a) retraining", fontsize=7, loc="left")
    seeds = [("42", dev("seed42_standard_rl251"), dev("seed42_focus_rl252")),
             ("43", dev("seed43_standard_rl251"), None),
             ("44", dev("seed44_standard_rl250"), dev("seed44_focus_rl251"))]
    for k, (seed, standard, focus) in enumerate(seeds):
        ax2.scatter([k], [standard], color=BLUE, marker="o", s=18, zorder=3, linewidths=0)
        if focus is not None:
            ax2.annotate("", (k, focus), (k, standard),
                         arrowprops={"arrowstyle": "-|>", "color": ORANGE, "linewidth": 1.0, "mutation_scale": 6})
            ax2.scatter([k], [focus], color=ORANGE, marker="s", s=16, zorder=3, linewidths=0)
    ax2.set_xticks(range(len(seeds)))
    ax2.set_xticklabels([s[0] for s in seeds])
    ax2.set_xlim(-0.5, len(seeds) - 0.5)
    ax2.set_xlabel("Init seed")
    ax2.set_ylabel("Dev score", labelpad=1)
    ax2.set_ylim(25, 40.5)
    ax2.set_title("(b) dev, by seed", fontsize=7, loc="left")
    handles = [plt.Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=3.5, label="standard SFT"),
               plt.Line2D([], [], color=ORANGE, marker="s", linestyle="", markersize=3.5, label="with Focus")]
    ax2.legend(handles=handles, loc="upper left", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=6)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIGURES / "reproducibility.pdf")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    landscape()
    contrasts()
    reproducibility()
    print(f"Wrote {sorted(p.name for p in FIGURES.glob('*.pdf'))} to {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
