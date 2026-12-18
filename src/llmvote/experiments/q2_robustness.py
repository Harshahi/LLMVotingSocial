"""Q2: how robust are voting rules to LLM-style distortions of real RCV profiles?

For every PrefLib US RCV election (restricted to its top-K candidates by first choices), apply
each perturbation at several strengths and record, for each rule, whether the winner differs
from that rule's winner on the unperturbed profile. No LLM is involved, so this measures how much
the *kind* of error an LLM electorate might make matters, and for which rules.

    uv run python -m llmvote.experiments.q2_robustness [--k 6] [--seeds 20]

Writes results/q2_robustness.csv and results/q2_flip_rates.png.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from llmvote import perturb, preflib, rules

warnings.filterwarnings("ignore", category=SyntaxWarning)

OUT = Path(__file__).resolve().parents[3] / "results"

# Duplicates: Minneapolis files 1 and 3 are the same elections as 2 and 4, but with write-ins.
SKIP = {"00018-00000001.soi", "00018-00000003.soi"}

GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]

PERTURBATIONS = {
    # name: (list of strengths, function(profile, strength, rng))
    # group = first-choice bloc; the bloc's modal ballot is often a bullet vote, so this also
    # increases truncation
    "homogenize": (GRID, lambda p, s, r: perturb.homogenize(p, s, r)),
    # group = (first choice, ballot length): homogenizes but keeps truncation fixed
    "homogenize_len": (GRID,
                       lambda p, s, r: perturb.homogenize(p, s, r, group_of=lambda b: (b[0], len(b)))),
    # voters rank every candidate, later choices imputed from humans with the same prefix
    "complete": (GRID, lambda p, s, r: perturb.complete(p, s, r)),
    # same, but the added choices are random: longer ballots carrying no information
    "complete_uniform": (GRID, lambda p, s, r: perturb.complete(p, s, r, imputation="uniform")),
    "noise": (GRID, lambda p, s, r: perturb.noise(p, s, r)),
    "truncate": ([2, 1], lambda p, s, r: perturb.truncate(p, s)),
}
DETERMINISTIC = {"truncate"}


def profile_stats(p) -> dict:
    L = p.lengths()
    cs = rules.condorcet_summary(p)
    fc = p.first_choice_counts() / p.n
    return {
        "mean_len": float(np.average(L, weights=p.counts)),
        "bullet_share": float(p.counts[L == 1].sum() / p.n),
        "n_distinct": len(p.ballots),
        "top_fc_share": float(fc.max()),
        "has_cw": cs["condorcet_winner"] is not None,
        "irv_exhausted": rules.irv_final_round(p)["irv_exhausted"],
        "top_cycle": cs["top_cycle"],
    }


def run(k: int, seeds: int) -> pd.DataFrame:
    rows = []
    elections = [p for p in preflib.load_all_us_rcv() if p.meta["file"] not in SKIP]
    for e in elections:
        base = e.top_k(k)
        w0 = rules.all_winners(base)
        common = {"file": e.meta["file"], "title": e.title, "n": base.n, "m": base.m,
                  **{f"base_{k}": v for k, v in rules.closeness(base).items()}}
        rows.append({**common, "perturbation": "none", "strength": 0, "seed": 0,
                     **profile_stats(base), **{f"flip_{r}": False for r in w0},
                     "rules_agree": len(set(w0.values())) == 1})
        for name, (strengths, f) in PERTURBATIONS.items():
            for s in strengths:
                for seed in range(1 if name in DETERMINISTIC else seeds):
                    rng = np.random.default_rng(seed)
                    q = f(base, s, rng)
                    w = rules.all_winners(q)
                    rows.append({**common, "perturbation": name, "strength": s, "seed": seed,
                                 **profile_stats(q),
                                 **{f"flip_{r}": w[r] != w0[r] for r in w},
                                 "rules_agree": len(set(w.values())) == 1})
        print(f"done {e.meta['file']}  {e.title[:60]}", flush=True)
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt

    rule_names = list(rules.RULES)
    pert = [p for p in PERTURBATIONS]
    fig, axes = plt.subplots(1, len(pert), figsize=(3.6 * len(pert), 3.6), sharey=True)
    for ax, name in zip(axes, pert):
        d = df[df.perturbation == name]
        g = d.groupby("strength")[[f"flip_{r}" for r in rule_names]].mean()
        if name == "truncate":
            g = g.sort_index(ascending=False)  # stronger truncation further right
        x = list(g.index) if name != "truncate" else [str(s) for s in g.index]
        for r in rule_names:
            ax.plot(x, g[f"flip_{r}"], marker="o", label=r)
        ax.set_title(name)
        ax.set_xlabel("max ballot length" if name == "truncate" else "prob. voter affected")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P(winner changes)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6, help="keep top-k candidates by first choices")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    df = run(a.k, a.seeds)
    df.to_csv(OUT / "q2_robustness.csv", index=False)
    plot(df, OUT / "q2_flip_rates.png")

    rule_cols = [f"flip_{r}" for r in rules.RULES]
    summary = df[df.perturbation != "none"].groupby(["perturbation", "strength"])[
        rule_cols + ["rules_agree", "has_cw", "mean_len", "irv_exhausted"]
    ].mean().round(3)
    base = df[df.perturbation == "none"][["rules_agree", "has_cw", "mean_len", "irv_exhausted"]].mean()
    print("\nBaseline (human) profiles:\n", base.round(3).to_string())
    print("\nFlip rates and profile stats by perturbation:\n", summary.to_string())
    (OUT / "q2_summary.txt").write_text(
        "Baseline:\n" + base.round(3).to_string() + "\n\n" + summary.to_string() + "\n"
    )


if __name__ == "__main__":
    main()
