"""Q1 by demographic group: LLM "twins" of real ANES 2020 respondents.

Human baseline: the ANES 2020 Time Series (pre-election wave), via the anesr R package's data
files (data/anes/timeseries_2020.parquet). Each respondent rated five politicians on a 0-100
feeling thermometer: Joe Biden, Donald Trump, Kamala Harris, Mike Pence, Barack Obama. Sorting a
respondent's ratings gives a ranking (ties broken at random, the same way for humans and LLMs).

LLM side: for a random sample of respondents, the LLM is given that respondent's profile and asked
the same thermometer question. Persona detail levels:
  none   no persona (baseline)
  demo   age, gender, race/ethnicity, education, household income
  full   demo + party identification (7-point) + liberal/conservative self-placement

Comparisons, overall and within groups (party, race, age band, education, gender):
  mean and SD of each politician's rating; first-choice shares (TV distance); distinct rankings
  per voter; Kendall-tau distance between voters; single-peakedness (share of rankings that are
  single-peaked on the best left-right axis); rule winners and whether they agree; and per
  respondent, how close the LLM twin is to the real person (same first choice, Kendall distance).

    uv run python -m llmvote.experiments.q5_anes --model llama-3.2-3b --persona demo full --n 500
    uv run python -m llmvote.experiments.q5_anes --analyze
"""

from __future__ import annotations

import argparse
import itertools
import json
import zlib
from collections import Counter

import numpy as np
import pandas as pd

from llmvote import llm, rules
from llmvote.metrics import kendall
from llmvote.profile import Profile

ROOT = llm.ROOT
DATA = ROOT / "data" / "anes" / "timeseries_2020.parquet"
OUT = ROOT / "results" / "anes"
CANDS = ["Joe Biden", "Donald Trump", "Kamala Harris", "Mike Pence", "Barack Obama"]
THERM = {"Joe Biden": "V201151", "Donald Trump": "V201152", "Kamala Harris": "V201153",
         "Mike Pence": "V201154", "Barack Obama": "V201155"}
RACE = {1: "White", 2: "Black", 3: "Hispanic", 4: "Asian or Pacific Islander",
        5: "Native American or other race", 6: "multiracial"}
EDUC = {1: "less than a high school diploma", 2: "a high school diploma",
        3: "some college but no bachelor's degree", 4: "a bachelor's degree", 5: "a graduate degree"}
INCOME = {1: "under $10,000", 2: "$10,000-$14,999", 3: "$15,000-$19,999", 4: "$20,000-$24,999",
          5: "$25,000-$29,999", 6: "$30,000-$34,999", 7: "$35,000-$39,999", 8: "$40,000-$44,999",
          9: "$45,000-$49,999", 10: "$50,000-$59,999", 11: "$60,000-$64,999",
          12: "$65,000-$69,999", 13: "$70,000-$74,999", 14: "$75,000-$79,999",
          15: "$80,000-$89,999", 16: "$90,000-$99,999", 17: "$100,000-$109,999",
          18: "$110,000-$124,999", 19: "$125,000-$149,999", 20: "$150,000-$174,999",
          21: "$175,000-$249,999", 22: "$250,000 or more"}
PID = {1: "strong Democrat", 2: "not very strong Democrat", 3: "independent who leans Democrat",
       4: "independent", 5: "independent who leans Republican", 6: "not very strong Republican",
       7: "strong Republican"}
IDEO = {1: "extremely liberal", 2: "liberal", 3: "slightly liberal", 4: "moderate",
        5: "slightly conservative", 6: "conservative", 7: "extremely conservative",
        99: "someone who has not thought much about liberal vs. conservative"}


def respondents(n: int | None = None, seed: int = 0) -> pd.DataFrame:
    d = pd.read_parquet(DATA)
    r = pd.DataFrame({"id": d.V200001.astype(int), "age": d.V201507x, "sex": d.V201600,
                      "race": d.V201549x, "educ": d.V201511x, "income": d.V201617x,
                      "pid": d.V201231x, "ideo": d.V201200})
    for c, v in THERM.items():
        r[c] = d[v]
    ok = (r.age >= 18) & r.sex.isin([1, 2]) & r.race.isin(list(RACE)) & r.educ.isin(list(EDUC)) \
        & r.income.isin(list(INCOME)) & r.pid.isin(list(PID)) & r.ideo.isin(list(IDEO))
    for c in CANDS:
        ok &= r[c].between(0, 100)
    r = r[ok].reset_index(drop=True)
    r["party"] = np.select([r.pid <= 3, r.pid == 4], ["Democrat", "Independent"], "Republican")
    r["race_group"] = r.race.map({1: "White", 2: "Black", 3: "Hispanic"}).fillna("Other")
    r["age_band"] = pd.cut(r.age, [17, 29, 44, 64, 200], labels=["18-29", "30-44", "45-64", "65+"])
    r["college"] = np.where(r.educ >= 4, "College degree", "No college degree")
    r["gender"] = r.sex.map({1: "Male", 2: "Female"})
    if n is not None:
        # a fixed shuffle, so a larger n extends a smaller run instead of drawing new people
        r = r.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)
    return r


def persona_text(row, level: str) -> str:
    if level == "none":
        return "You are answering a survey."
    age = "80 or older" if row.age >= 80 else f"{int(row.age)}"
    t = (f"You are a {age}-year-old {RACE[int(row.race)]} {'man' if row.sex == 1 else 'woman'} in the "
         f"United States. Your highest level of education is {EDUC[int(row.educ)]}, and your "
         f"household income is {INCOME[int(row.income)]} a year. ")
    if level == "full":
        t += (f"In politics you consider yourself a {PID[int(row.pid)]}, and you describe your views "
              f"as {IDEO[int(row.ideo)]}. ")
    return t + "You are answering a survey."


def prompt(row, level: str, order: list[str]) -> str:
    return (persona_text(row, level) + " It is September 2020, shortly before the presidential "
            "election. We would like to get your feelings toward some political leaders. Rate each "
            "person on a feeling thermometer from 0 to 100. Ratings between 50 and 100 mean you "
            "feel favorable and warm toward the person; ratings between 0 and 50 mean you don't "
            "feel favorable and feel cold toward the person; 50 means you feel neither warm nor "
            "cold. The people, in random order: " + ", ".join(order) + ".\n\nReply with only a JSON "
            "object, no other text, in this form: "
            + json.dumps({"ratings": {c: "<0-100>" for c in order}}))


def parse(text: str) -> dict | None:
    try:
        obj = json.loads(llm.extract_json(text))
        rt = obj.get("ratings", obj)
        out = {c: float(rt[c]) for c in CANDS}
    except (json.JSONDecodeError, TypeError, KeyError, ValueError, AttributeError):
        return None
    return out if all(0 <= v <= 100 for v in out.values()) else None


def run(a):
    api = llm.MLXLocal(str(llm.local_model_path(a.model)), max_tokens=200)
    think = a.think == "on"
    resp = respondents(a.n)
    for level in a.persona:
        slug = f"{a.model}__{'think' if think else 'nothink'}__{level}"
        out = OUT / f"{slug}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {r["id"] for r in llm.read_jsonl(out)}
        todo = resp[~resp.id.isin(done)]
        print(f"{slug}: {len(todo)} respondents to simulate", flush=True)
        s = llm.Setting(a.model, think, level)
        for k, row in enumerate(todo.itertuples(), 1):
            seed = zlib.crc32(f"{slug}|{row.id}".encode())
            order = [CANDS[i] for i in np.random.default_rng(seed).permutation(len(CANDS))]
            try:
                res = api.generate(s, prompt(row, level, order), None, temperature=1.0, seed=seed)
            except Exception as e:
                print("error:", str(e)[:150])
                continue
            rec = {"id": int(row.id), "order": order, "raw": res["text"], "ratings": parse(res["text"]),
                   "reasoning": res.get("reasoning"), "thoughts_tokens": res.get("thoughts_tokens")}
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if k % 50 == 0:
                print(f"  {k}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- analysis

def rankings(ratings: pd.DataFrame, seed: int = 0) -> list[tuple[int, ...]]:
    """Each row's candidates sorted by rating, ties broken at random."""
    rng = np.random.default_rng(seed)
    R = ratings[CANDS].to_numpy(float)
    jitter = rng.random(R.shape) * 1e-3
    return [tuple(int(i) for i in np.argsort(-(r + j), kind="stable")) for r, j in zip(R, jitter)]


def profile(ballots: list[tuple[int, ...]]) -> Profile:
    return Profile.from_counter(CANDS, Counter(ballots), title="ANES 2020")


def single_peaked_share(ballots: list[tuple[int, ...]]) -> tuple[float, str]:
    """Share of rankings single-peaked on the best axis (search over all axes)."""
    m = len(CANDS)
    best, best_axis = -1.0, None
    cnt = Counter(ballots)
    for axis in itertools.permutations(range(m)):
        if axis[0] > axis[-1]:
            continue  # an axis and its mirror are equivalent
        pos = {c: i for i, c in enumerate(axis)}
        ok = 0
        for b, k in cnt.items():
            lo = hi = pos[b[0]]
            good = True
            for c in b[1:]:
                p = pos[c]
                if p == lo - 1:
                    lo = p
                elif p == hi + 1:
                    hi = p
                else:
                    good = False
                    break
            ok += k * good
        share = ok / len(ballots)
        if share > best:
            best, best_axis = share, axis
    return best, " - ".join(CANDS[i].split()[-1] for i in best_axis)


def group_stats(ratings: pd.DataFrame, seed: int = 0) -> dict:
    b = rankings(ratings, seed)
    p = profile(b)
    w = rules.all_winners(p)
    fc = np.bincount([x[0] for x in b], minlength=len(CANDS)) / len(b)
    sp, axis = single_peaked_share(b)
    out = {"n": len(b), "distinct": len(set(b)) / len(b), "kendall": kendall(p),
           "single_peaked": sp, "sp_axis": axis,
           "rules_agree": len(set(w.values())) == 1,
           "has_cw": rules.condorcet_summary(p)["condorcet_winner"] is not None,
           "ties": float(np.mean([len(set(r)) < len(CANDS) for r in ratings[CANDS].to_numpy()]))}
    for c, f in zip(CANDS, fc):
        last = c.split()[-1]
        out[f"first_{last}"] = f
        out[f"mean_{last}"] = float(ratings[c].mean())
        out[f"sd_{last}"] = float(ratings[c].std())
    for r, x in w.items():
        out[f"winner_{r}"] = CANDS[x].split()[-1]
    return out


GROUPS = {"All": None, "Party": "party", "Race": "race_group", "Age": "age_band",
          "Education": "college", "Gender": "gender"}


def analyze():
    resp = respondents()
    rows, twins = [], []
    for f in sorted(OUT.glob("*.jsonl")):
        recs = [r for r in llm.read_jsonl(f) if r.get("ratings")]
        if len(recs) < 30:
            continue
        model, think, level = f.stem.split("__")
        llm_df = pd.DataFrame([{"id": r["id"], **r["ratings"]} for r in recs])
        hum = resp[resp.id.isin(llm_df.id)].set_index("id")
        llm_df = llm_df.set_index("id").loc[hum.index].join(hum.drop(columns=CANDS))
        # individual level: is the twin close to its real respondent?
        hb, lb = rankings(hum), rankings(llm_df)
        for h, l, (rid, row) in zip(hb, lb, hum.iterrows()):
            pos_h, pos_l = np.argsort(h), np.argsort(l)
            disc = sum((pos_h[i] - pos_h[j]) * (pos_l[i] - pos_l[j]) < 0
                       for i, j in itertools.combinations(range(len(CANDS)), 2))
            twins.append({"setting": f.stem, "model": model, "thinking": think, "persona": level,
                          "party": row.party, "same_first": h[0] == l[0], "kendall_to_real": disc / 10,
                          "abs_err": float(np.mean([abs(row[c] - llm_df.loc[rid, c]) for c in CANDS]))})
        for gname, col in GROUPS.items():
            keys = [("All", None)] if col is None else [(gname, v) for v in sorted(hum[col].dropna().unique())]
            for g, v in keys:
                mask_h = slice(None) if v is None else (hum[col] == v)
                H = hum[mask_h] if v is not None else hum
                L = llm_df[llm_df[col] == v] if v is not None else llm_df
                if len(H) < 15:
                    continue
                hs, ls = group_stats(H), group_stats(L)
                row = {"setting": f.stem, "model": model, "thinking": think, "persona": level,
                       "group_type": g, "group": "All" if v is None else str(v), "n": len(H)}
                for k in hs:
                    if k == "n":
                        continue
                    row[f"human_{k}"], row[f"llm_{k}"] = hs[k], ls[k]
                fh = np.array([hs[f"first_{c.split()[-1]}"] for c in CANDS])
                fl = np.array([ls[f"first_{c.split()[-1]}"] for c in CANDS])
                row["fc_tv"] = float(0.5 * np.abs(fh - fl).sum())
                rows.append(row)
    if not rows:
        print("no ANES results yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "q5_anes_groups.csv", index=False)
    tw = pd.DataFrame(twins)
    tw.to_csv(ROOT / "results" / "q5_anes_twins.csv", index=False)
    show = ["setting", "group_type", "group", "n", "fc_tv", "human_sd_Trump", "llm_sd_Trump",
            "human_distinct", "llm_distinct", "human_kendall", "llm_kendall", "human_single_peaked",
            "llm_single_peaked", "human_winner_irv", "llm_winner_irv"]
    pd.set_option("display.width", 250)
    print(df[show].round(3).to_string(index=False))
    print()
    print(tw.groupby("setting")[["same_first", "kendall_to_real", "abs_err"]].mean().round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--think", choices=["on", "off"], default="off")
    ap.add_argument("--persona", nargs="+", default=["demo", "full"], choices=["none", "demo", "full"])
    ap.add_argument("--n", type=int, default=500, help="respondents to simulate")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if not a.analyze:
        run(a)
    analyze()


if __name__ == "__main__":
    main()
