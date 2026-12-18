"""Q2b: how accurate must a simulated electorate be, given how close the election is?

Reads results/q2_robustness.csv. For each election, rule and perturbation, the *breaking strength*
is the smallest perturbation strength at which the rule's winner changes in at least half of the
seeds; elections that never break are censored at "> 1". This is compared against the election's
margin under that rule's own notion of closeness:

    plurality -> first-choice gap        irv -> final-round gap (two candidates left)
    borda     -> Borda score gap / n     copeland, schulze -> Condorcet winner's smallest win

all as shares of voters.

    uv run python -m llmvote.experiments.q2_margins

Writes results/q2_breaking.csv, results/q2_margins.png and results/q2_margins.txt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "results"

MARGIN_OF = {
    "plurality": "base_plurality_margin",
    "irv": "base_irv_final_margin",
    "borda": "base_borda_margin",
    "copeland": "base_cw_margin",
    "schulze": "base_cw_margin",
}
PERTS = ["homogenize_len", "homogenize", "complete_uniform", "complete", "noise"]
CENSOR = 1.25  # plotted position for "never breaks"
BINS = [0, 0.02, 0.05, 0.10, 0.20, 1.0]


def breaking_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (f, pert), d in df[df.perturbation.isin(PERTS)].groupby(["file", "perturbation"]):
        first = d.iloc[0]
        for rule, mcol in MARGIN_OF.items():
            fr = d.groupby("strength")[f"flip_{rule}"].mean()
            broken = fr[fr >= 0.5]
            rows.append({
                "file": f, "title": first.title, "perturbation": pert, "rule": rule,
                "margin": first[mcol],
                "breaking_strength": float(broken.index.min()) if len(broken) else np.inf,
            })
    return pd.DataFrame(rows)


def summarize(bt: pd.DataFrame) -> pd.DataFrame:
    bt = bt.copy()
    bt["margin_bin"] = pd.cut(bt.margin, BINS, right=False)
    g = bt.groupby(["perturbation", "rule", "margin_bin"], observed=True)
    return pd.DataFrame({
        "n_elections": g.size(),
        "share_broken": g.breaking_strength.apply(lambda s: np.isfinite(s).mean()),
        "median_breaking": g.breaking_strength.median(),
    }).round(3)


def plot(bt: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt

    perts = ["homogenize_len", "complete_uniform", "complete"]
    rules_ = ["irv", "borda", "copeland"]  # schulze ~ copeland here; plurality never flips
    colors = {"irv": "tab:orange", "borda": "tab:green", "copeland": "tab:red"}
    fig, axes = plt.subplots(1, len(perts), figsize=(4.2 * len(perts), 3.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, pert in zip(axes, perts):
        d = bt[bt.perturbation == pert]
        for r in rules_:
            x = d[d.rule == r]
            y = np.where(np.isfinite(x.breaking_strength), x.breaking_strength, CENSOR)
            ax.scatter(x.margin.clip(lower=1e-4), y + rng.uniform(-0.015, 0.015, len(y)),
                       s=18, alpha=0.75, color=colors[r], label=r)
        ax.set_xscale("log")
        ax.axhline(1.1, color="grey", lw=0.6, ls=":")
        ax.set_title(pert)
        ax.set_xlabel("election margin (share of voters, log)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("breaking strength\n(share of voters affected)")
    axes[0].set_yticks([0.05, 0.2, 0.4, 0.6, 0.8, 1.0, CENSOR],
                       ["0.05", "0.2", "0.4", "0.6", "0.8", "1.0", "never"])
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    df = pd.read_csv(OUT / "q2_robustness.csv")
    bt = breaking_table(df)
    bt.to_csv(OUT / "q2_breaking.csv", index=False)
    plot(bt, OUT / "q2_margins.png")

    # Spearman correlation between margin and breaking strength (never-broken ranked highest)
    corr = (bt.assign(bs=bt.breaking_strength.replace(np.inf, 10))
              .groupby(["perturbation", "rule"])
              .apply(lambda d: d.margin.rank().corr(d.bs.rank()), include_groups=False)
              .unstack().round(2))
    summ = summarize(bt)
    text = ("Spearman(margin, breaking strength):\n" + corr.to_string()
            + "\n\nBy margin bin:\n" + summ.to_string() + "\n")
    (OUT / "q2_margins.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
