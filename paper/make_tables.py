"""Builds the paper's tables (paper/tables/*.tex) and figures (paper/figures/*.pdf) from results/.

    uv run python paper/make_tables.py

Rerun after new LLM ballots arrive (and after rerunning the analyses) to refresh every number.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})

MODEL = {"llama-3.2-3b": "Llama 3.2 3B", "qwen3-4b": "Qwen3 4B", "gemma-2-2b": "Gemma 2 2B",
         "qwen-2.5-3b": "Qwen 2.5 3B", "inkling-2-mini": "Inkling 2 Mini",
         "claude-opus-5-5": "Claude Opus 5.5", "llama-3.2-3b-anon": "Llama 3.2 3B, made-up names",
         "llama-3.2-3b-t0.5": "Llama 3.2 3B, $T{=}0.5$", "llama-3.2-3b-t1.5": "Llama 3.2 3B, $T{=}1.5$"}
MODE = {"think": "reasoning", "nothink": "", "agents": "", "joint": "not blind"}


def label(model: str, mode: str, persona: str) -> str:
    parts = [MODEL.get(model, model)]
    if MODE.get(mode, mode):
        parts.append(MODE.get(mode, mode))
    parts.append({"none": "no persona", "self": "self persona", "detailed": "detailed persona"}.get(persona, persona))
    return ", ".join(parts)


def pct(x, d=0):
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}"


def num(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def write(name: str, body: str):
    (TAB / f"{name}.tex").write_text(body)
    print("wrote", name)


# ---------------------------------------------------------------- Q2: robustness to distortions

def q2_table():
    df = pd.read_csv(RES / "q2_robustness.csv")
    rules = ["plurality", "irv", "borda", "copeland", "schulze"]
    flips = df.groupby(["perturbation", "strength"])[[f"flip_{r}" for r in rules]].mean()
    rows = [("Stereotype, length kept", "homogenize_len", 0.1), ("", "homogenize_len", 0.5),
            ("", "homogenize_len", 1.0), ("Stereotype, bloc mode", "homogenize", 1.0),
            ("Complete, realistic", "complete", 0.5), ("", "complete", 1.0),
            ("Complete, uniform", "complete_uniform", 1.0), ("Random noise", "noise", 0.5),
            ("", "noise", 0.75), ("Truncate to 2", "truncate", 2.0), ("Truncate to 1", "truncate", 1.0)]
    out = [r"\begin{tabular}{llrrrrr}", r"\toprule",
           r"Distortion & Strength & Plurality & IRV & Borda & Copeland & Schulze \\", r"\midrule"]
    for name, p, s in rows:
        v = flips.loc[(p, s)]
        st = f"{int(s)} ranks" if p == "truncate" else f"{s:.2f}"
        out.append(f"{name} & {st} & " + " & ".join(pct(v[f'flip_{r}'], 1) for r in rules) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("q2_flips", "\n".join(out))


# ---------------------------------------------------------------- Q1/Q3: LLM electorates

def calib():
    df = pd.read_csv(RES / "q1_calibration.csv")
    df = df[df.n_llm >= 20]
    df["label"] = [label(m, mo, p) for m, mo, p in zip(df.model, df["mode"], df.persona)]
    return df


ORDER = ["llama-3.2-3b|nothink|self", "llama-3.2-3b|nothink|none", "llama-3.2-3b|nothink|detailed",
         "llama-3.2-3b-t0.5|nothink|self", "llama-3.2-3b-t1.5|nothink|self",
         "llama-3.2-3b-anon|nothink|self", "qwen3-4b|nothink|self", "qwen3-4b|think|self",
         "qwen3-4b|nothink|detailed", "qwen-2.5-3b|nothink|self", "gemma-2-2b|nothink|self",
         "claude-opus-5-5|agents|detailed"]


def settings(df, min_elections=3):
    g = df.groupby(["model", "mode", "persona"])
    keep = [k for k in g.groups if len(g.groups[k]) >= min_elections]
    keyed = {"|".join(k): k for k in keep}
    return [keyed[o] for o in ORDER if o in keyed] + [k for o, k in keyed.items() if o not in ORDER]


def q1_tables():
    df = calib()
    ss = settings(df)
    # (a) distributional fidelity
    out = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
           r"& & & \multicolumn{2}{c}{Bullet votes (\%)} & \multicolumn{2}{c}{Rank SD} & "
           r"\multicolumn{2}{c}{Single-peaked (\%)} & \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
           r"Electorate & Races & $n$ & Real & LLM & Real & LLM & Real & LLM & FC match (\%) \\",
           r"\midrule"]
    for k in ss:
        d = df[(df.model == k[0]) & (df["mode"] == k[1]) & (df.persona == k[2])]
        m = d.mean(numeric_only=True)
        out.append(f"{label(*k)} & {len(d)} & {m.n_llm:.0f} & {pct(m.human_bullet)} & {pct(m.llm_bullet)} & "
                   f"{num(m.human_rank_sd)} & {num(m.llm_rank_sd)} & {pct(m.human_sp_long)} & "
                   f"{pct(m.llm_sp_long)} & {pct(1 - m.fc_tv)}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("q1_fidelity", "\n".join(out))
    # (b) social-choice consequences
    out = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
           r"& \multicolumn{2}{c}{All 5 rules agree (\%)} & \multicolumn{2}{c}{Real winner elected (\%)} & "
           r"\multicolumn{2}{c}{Listed-first ranked first (\%)} & Reasoning \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"Electorate & Real & LLM & Plurality & IRV & LLM & Chance & tokens \\", r"\midrule"]
    for k in ss:
        d = df[(df.model == k[0]) & (df["mode"] == k[1]) & (df.persona == k[2])]
        m = d.mean(numeric_only=True)
        tt = "--" if pd.isna(m.get("think_tokens")) else f"{m.think_tokens:.0f}"
        out.append(f"{label(*k)} & {pct(m.human_rules_agree)} & {pct(m.llm_rules_agree)} & "
                   f"{pct(1 - m.flip_plurality)} & {pct(1 - m.flip_irv)} & {pct(m.get('first_listed_top'))} & "
                   f"{pct(m.get('chance_top'))} & {tt}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("q3_outcomes", "\n".join(out))


def fig_names():
    """Real vs made-up candidate names: share of races where the LLM electorate elects the real winner."""
    df = calib()
    a = df[(df.model == "llama-3.2-3b") & (df.persona == "self") & (df["mode"] == "nothink")]
    b = df[(df.model == "llama-3.2-3b-anon") & (df.persona == "self")]
    if len(b) < 3:
        return
    files = sorted(set(a.file) & set(b.file))
    a, b = a.set_index("file").loc[files], b.set_index("file").loc[files]
    chance = float(a.chance_top.mean())
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    vals = [1 - a.flip_irv.mean(), 1 - b.flip_irv.mean(), 1 - a.flip_plurality.mean(), 1 - b.flip_plurality.mean()]
    x = [0, 1, 2.6, 3.6]
    ax.bar(x, vals, color=["#2f6fdb", "#9c9c9c"] * 2, width=0.8)
    ax.axhline(chance, ls="--", color="k", lw=0.8)
    ax.text(3.95, chance + 0.02, "chance", ha="right", fontsize=7)
    ax.set_xticks(x, ["real\nnames", "made-up\nnames"] * 2, fontsize=7)
    ax.text(0.5, -0.38, "IRV", ha="center", transform=ax.get_xaxis_transform())
    ax.text(3.1, -0.38, "Plurality", ha="center", transform=ax.get_xaxis_transform())
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.02, f"{100 * v:.0f}%", ha="center", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Races where the LLM\nelectorate elects the real winner")
    fig.tight_layout()
    fig.savefig(FIG / "names_control.pdf")
    plt.close(fig)
    print("wrote names_control.pdf", len(files), "races")


# ---------------------------------------------------------------- invented personas

def personas():
    f = RES / "q6_personas.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    names = {"llama-3.2-3b__nothink__self": "Llama 3.2 3B", "qwen3-4b__nothink__self": "Qwen3 4B",
             "qwen3-4b__think__self": "Qwen3 4B, reasoning", "gemma-2-2b__nothink__self": "Gemma 2 2B",
             "inkling-2-mini__nothink__self": "Inkling 2 Mini", "qwen-2.5-3b__nothink__self": "Qwen 2.5 3B",
             "llama-3.2-3b__nothink__detailed": "Llama 3.2 3B, detailed",
             "qwen3-4b__nothink__detailed": "Qwen3 4B, detailed",
             "claude-opus-5-5__agents__detailed": "Claude Opus 5.5, detailed",
             "REAL PEOPLE (ANES 2020)": r"\textit{Real people (ANES 2020)}"}
    d = d[d.setting.isin(names) & ((d.personas >= 40) | d.personas.isna())]
    d["order"] = d.setting.map(list(names).index)
    d = d.sort_values("order")
    out = [r"\begin{tabular}{lrrrrlrr}", r"\toprule",
           r"Invented by & Personas & Modal age & At modal age (\%) & Age SD & Modal job & With it (\%) & Lean left (\%) \\",
           r"\midrule"]
    for _, r in d.iterrows():
        real = r.setting.startswith("REAL")
        out.append(f"{names[r.setting]} & {'--' if real else int(r.personas)} & "
                   f"{'--' if pd.isna(r.modal_age) else int(r.modal_age)} & {pct(r.modal_age_share)} & "
                   f"{num(r.age_sd, 1)} & {'--' if pd.isna(r.top_job) else r.top_job} & {pct(r.top_job_share)} & "
                   f"{pct(r.left)}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("personas", "\n".join(out))
    a = pd.read_csv(RES / "q6_personas_all.csv")
    show = [s for s in ["qwen3-4b__nothink__self", "llama-3.2-3b__nothink__self",
                        "claude-opus-5-5__agents__detailed"] if s in set(a.setting)]
    from llmvote.experiments.q5_anes import respondents
    real = respondents().age.clip(18, 90)
    fig, axes = plt.subplots(1, len(show) + 1, figsize=(6.8, 1.7), sharex=True)
    bins = np.arange(18, 92, 2)
    for ax, s in zip(axes, show):
        ax.hist(a[a.setting == s].age.dropna().clip(18, 90), bins=bins, color="#2f6fdb", density=True)
        ax.set_title(names[s].replace(", detailed", "\n(detailed)"), fontsize=8)
    axes[-1].hist(real, bins=bins, color="#555555", density=True)
    axes[-1].set_title("Real people\n(ANES 2020)", fontsize=8)
    for ax in axes:
        ax.set_yticks([])
        ax.set_xlabel("age")
    fig.tight_layout()
    fig.savefig(FIG / "persona_ages.pdf")
    plt.close(fig)
    print("wrote persona_ages.pdf")


# ---------------------------------------------------------------- strategic voting

def strategic():
    f = RES / "q4_strategic.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[d.n >= 10]
    if d.empty:
        return
    nm = {"llama-3.2-3b__nothink": "Llama 3.2 3B", "qwen3-4b__nothink": "Qwen3 4B",
          "qwen3-4b__think": "Qwen3 4B, reasoning"}
    out = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
           r"Model & Rule & Poll & Persona & $n$ & Sincere (\%) & Compromise (\%) & Bury (\%) \\", r"\midrule"]
    for _, r in d.sort_values(["setting", "rule", "scenario", "persona"]).iterrows():
        out.append(f"{nm.get(r.setting, r.setting)} & {r.rule} & {r.scenario} & {r.persona} & {int(r.n)} & "
                   f"{pct(r.sincere)} & {pct(r.get('compromise'))} & {pct(r.get('bury'))}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("strategic", "\n".join(out))


# ---------------------------------------------------------------- ANES groups

def anes():
    gf, tf = RES / "q5_anes_groups.csv", RES / "q5_anes_twins.csv"
    if not gf.exists():
        return
    g = pd.read_csv(gf)
    nm = {"llama-3.2-3b__nothink__demo": "Llama, demographics",
          "llama-3.2-3b__nothink__full": "Llama, + party/ideology",
          "llama-3.2-3b__nothink__none": "Llama, no persona",
          "qwen3-4b__nothink__demo": "Qwen3, demographics", "qwen3-4b__nothink__full": "Qwen3, + party/ideology",
          "qwen3-4b__nothink__none": "Qwen3, no persona", "qwen3-4b__think__full": "Qwen3 reasoning, + party/ideology"}
    sub = g[g.group_type.isin(["All", "Party", "Race"])]
    out = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
           r"& & & \multicolumn{2}{c}{Trump rating SD} & \multicolumn{2}{c}{Distinct rankings / $n$} & "
           r"\multicolumn{2}{c}{Single-peaked (\%)} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
           r"LLM twins & Group & $n$ & Real & LLM & Real & LLM & Real & LLM \\", r"\midrule"]
    for s in [x for x in nm if x in set(sub.setting)]:
        ss = sub[sub.setting == s].copy()
        rank = {"All": 0, "Democrat": 1, "Independent": 2, "Republican": 3,
                "Black": 4, "White": 5, "Hispanic": 6, "Other": 7}
        ss["_o"] = ss.group.map(rank).fillna(99)
        for _, r in ss.sort_values("_o").iterrows():
            out.append(f"{nm[s]} & {r.group} & {int(r.n)} & {num(r.human_sd_Trump, 0)} & {num(r.llm_sd_Trump, 0)} & "
                       f"{num(r.human_distinct)} & {num(r.llm_distinct)} & {pct(r.human_single_peaked)} & "
                       f"{pct(r.llm_single_peaked)}" + r" \\")
        out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("anes_groups", "\n".join(out))
    if tf.exists():
        t = pd.read_csv(tf)
        agg = t.groupby(["setting", "party"])[["same_first", "kendall_to_real", "abs_err"]].mean()
        out = [r"\begin{tabular}{llrrr}", r"\toprule",
               r"LLM twins & Party & Same first choice (\%) & Kendall distance & Rating error \\", r"\midrule"]
        for (s, p), r in agg.iterrows():
            if s in nm:
                out.append(f"{nm[s]} & {p} & {pct(r.same_first)} & {num(r.kendall_to_real)} & {num(r.abs_err, 1)}" + r" \\")
        out += [r"\bottomrule", r"\end{tabular}"]
        write("anes_twins", "\n".join(out))


def stats_json():
    """Headline numbers quoted in the text, written as LaTeX macros."""
    df = calib()
    m = {}
    def put(k, v):
        m[k] = v
    ll = df[(df.model == "llama-3.2-3b") & (df["mode"] == "nothink") & (df.persona == "self")]
    put("LlamaIRVright", pct(1 - ll.flip_irv.mean()))
    put("LlamaRaces", str(len(ll)))
    put("LlamaFirstListed", pct(ll.first_listed_top.mean()))
    put("Chance", pct(ll.chance_top.mean()))
    an = df[df.model == "llama-3.2-3b-anon"]
    if len(an):
        put("AnonIRVright", pct(1 - an.flip_irv.mean()))
        put("AnonFirstListed", pct(an.first_listed_top.mean()))
        put("AnonN", f"{an.n_llm.mean():.0f}")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (TAB / "stats.tex").write_text("\n".join(lines) + "\n")
    print("wrote stats", m)


if __name__ == "__main__":
    import shutil
    shutil.copy(RES / "q2_margins.png", FIG / "q2_margins.png")
    q2_table()
    q1_tables()
    fig_names()
    personas()
    strategic()
    anes()
    stats_json()
