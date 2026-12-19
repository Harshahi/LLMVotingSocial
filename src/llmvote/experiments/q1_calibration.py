"""Q1/Q3 analysis: how do LLM ballots compare with the real ones?

Reads results/llm/<setting>/*.jsonl (from q1_llm_ballots) and compares each LLM electorate with
the real election, restricted to the same named top-6 candidates.

Measures (LLM vs human; human statistics that depend on sample size use random subsamples of
the same number of voters as the LLM electorate):
  fc_tv        total-variation distance between first-choice shares (0 = identical, 1 = disjoint)
  mean_len     average number of candidates ranked
  bullet       share of one-candidate ballots
  distinct     distinct ballots / voters (variety)
  modal_share  share of voters casting their first-choice bloc's most common ballot
               (the "stereotype" measure from Q2: 1 = every bloc votes identically)
  flip_<rule>  the LLM electorate elects someone other than the real electorate does
  knows_winner the model names the real winner when asked directly
  kendall      mean Kendall-tau distance between two voters' ballots (0 = all identical; unranked
               candidates tie below ranked ones; normalized by the number of candidate pairs)
  rules_agree  plurality, IRV, Borda, Copeland and Schulze all pick the same winner (H2)
  has_cw       a Condorcet winner exists (H2: no cycle at the top)
  first_listed_top / last_listed_top
               share of LLM ballots whose first choice is the candidate listed first / last in
               the (randomly ordered) prompt; chance level is 1/m (H3: option-order sensitivity)
  think_tokens mean length of the hidden reasoning, in tokens (reasoning models only)
  single_peaked share of voters whose ballot is single-peaked on the best left-right axis (H1);
               sp_long is the same among ballots ranking 3+ candidates (bullet votes are trivially
               single-peaked, so this removes the effect of ballot length)
  rank_sd      average over candidates of the SD of that candidate's rank position (variance)
  rank_mean_err average over candidates of |mean rank among LLM voters - among real voters| (bias)

    uv run python -m llmvote.experiments.q1_calibration [--min-ballots 20]
"""

from __future__ import annotations

import json
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from llmvote import llm, preflib, rules
from llmvote.metrics import kendall, rank_moments, single_peaked
from llmvote.profile import Profile

warnings.filterwarnings("ignore", category=SyntaxWarning)
OUT = llm.ROOT / "results"


def modal_share(p: Profile) -> float:
    blocs: dict = defaultdict(Counter)
    for b, k in zip(p.ballots, p.counts):
        blocs[b[0]][b] += int(k)
    return sum(c.most_common(1)[0][1] for c in blocs.values()) / p.n


def subsample(p: Profile, n: int, rng) -> Profile:
    idx = rng.choice(len(p.ballots), size=n, p=p.counts / p.n)
    return Profile.from_counter(p.candidates, Counter(p.ballots[i] for i in idx))


def rules_summary(p: Profile) -> dict:
    w = rules.all_winners(p)
    return {"rules_agree": len(set(w.values())) == 1,
            "has_cw": rules.condorcet_summary(p)["condorcet_winner"] is not None}


def stats(p: Profile) -> dict:
    L = p.lengths()
    return {"mean_len": float(np.average(L, weights=p.counts)),
            "bullet": float(p.counts[L == 1].sum() / p.n),
            "distinct": len(p.ballots) / p.n,
            "modal_share": modal_share(p),
            "kendall": kendall(p),
            **{k: float(v) for k, v in rules_summary(p).items()}}


def order_effects(recs: list[dict]) -> dict:
    ok = [r for r in recs if r.get("valid") and r.get("order")]
    if not ok:
        return {}
    tt = [r["thoughts_tokens"] for r in recs if r.get("thoughts_tokens")]
    return {"first_listed_top": float(np.mean([r["ranking"][0] == r["order"][0] for r in ok])),
            "last_listed_top": float(np.mean([r["ranking"][0] == r["order"][-1] for r in ok])),
            "chance_top": float(np.mean([1 / len(r["order"]) for r in ok])),
            "think_tokens": float(np.mean(tt)) if tt else None}


def long_ballots(p: Profile, k: int = 3) -> Profile | None:
    keep = p.lengths() >= k
    if keep.sum() == 0:
        return None
    return Profile(p.candidates, [b for b, x in zip(p.ballots, keep) if x], p.counts[keep])


def sp_stats(p: Profile) -> dict:
    lp = long_ballots(p)
    return {"single_peaked": single_peaked(p)[0],
            "sp_long": single_peaked(lp)[0] if lp is not None and lp.n >= 5 else float("nan")}


def compare(human: Profile, llm_p: Profile, reps: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    hsp = pd.DataFrame([sp_stats(subsample(human, llm_p.n, rng)) for _ in range(20)]).mean()
    lsp = sp_stats(llm_p)
    hm, hsd = rank_moments(human)
    lm, lsd = rank_moments(llm_p)
    fh = human.first_choice_counts() / human.n
    fl = llm_p.first_choice_counts() / llm_p.n
    hs = pd.DataFrame([stats(subsample(human, llm_p.n, rng)) for _ in range(reps)]).mean()
    ls = stats(llm_p)
    wh, wl = rules.all_winners(human), rules.all_winners(llm_p)
    row = {"n_llm": llm_p.n, "fc_tv": float(0.5 * np.abs(fh - fl).sum()),
           "llm_top_first_choice": human.candidates[int(fl.argmax())],
           "real_irv_winner": human.candidates[wh["irv"]],
           "llm_irv_winner": human.candidates[wl["irv"]]}
    for k in ls:
        row[f"human_{k}"] = float(hs[k])
        row[f"llm_{k}"] = ls[k]
    for k in lsp:
        row[f"human_{k}"] = float(hsp[k])
        row[f"llm_{k}"] = lsp[k]
    row["human_rank_sd"], row["llm_rank_sd"] = float(hsd.mean()), float(lsd.mean())
    row["rank_mean_err"] = float(np.abs(hm - lm).mean())
    for r in wh:
        row[f"flip_{r}"] = wh[r] != wl[r]
    for k, v in rules_summary(human).items():  # the full real electorate, for reference
        row[f"real_full_{k}"] = v
    return row


def knows_winner(answer: str, winner: str) -> bool:
    last = winner.replace('"', " ").split()[-1].lower()
    return last in (answer or "").lower()


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ballots", type=int, default=20,
                    help="skip LLM electorates with fewer valid ballots than this")
    a = ap.parse_args()
    from llmvote import cvr
    humans = {p.meta["file"]: llm.named_human_profile(p)
              for p in list(preflib.load_all_us_rcv()) + cvr.load_all()}
    mem = llm.read_jsonl(llm.OUT / "memorization.jsonl")
    rows = []
    for d in sorted(llm.OUT.glob("*__*__*")):
        model, think, persona = d.name.split("__")
        for f in sorted(d.glob("*.jsonl")):
            file = f.stem
            recs = llm.read_jsonl(f)
            h = humans[file]
            lp = llm.llm_profile(h, recs)
            if lp.n < a.min_ballots:
                continue
            row = {"model": model, "thinking": think == "think", "mode": think, "persona": persona,
                   "file": file,
                   "title": h.title, "invalid": 1 - lp.n / len(recs)}
            row.update(compare(h, lp))
            row.update(order_effects(recs))
            m = [r for r in mem if r["model"] == model and r["file"] == file
                 and r["thinking"] == (think == "think")]
            row["knows_winner"] = knows_winner(m[0]["answer"], row["real_irv_winner"]) if m else None
            rows.append(row)
    if not rows:
        print("No LLM ballots yet. Run: uv run python -m llmvote.experiments.q1_llm_ballots")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "q1_calibration.csv", index=False)
    keys = ["model", "mode", "persona"]
    cols = ["n_llm", "fc_tv", "human_mean_len", "llm_mean_len", "human_bullet", "llm_bullet",
            "human_distinct", "llm_distinct", "human_modal_share", "llm_modal_share",
            "human_kendall", "llm_kendall", "human_rules_agree", "llm_rules_agree",
            "human_has_cw", "llm_has_cw", "human_single_peaked", "llm_single_peaked",
            "human_sp_long", "llm_sp_long", "human_rank_sd", "llm_rank_sd", "rank_mean_err",
            "first_listed_top", "last_listed_top", "chance_top",
            "think_tokens", "flip_plurality", "flip_irv", "flip_borda", "flip_copeland",
            "knows_winner"]
    summ = df.groupby(keys)[cols].mean(numeric_only=False).round(3)
    summ.insert(0, "elections", df.groupby(keys).size())
    text = summ.T.to_string()
    (OUT / "q1_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
