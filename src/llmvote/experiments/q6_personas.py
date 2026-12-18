"""Who do LLMs imagine when asked for "a randomly chosen voter"?

Every ballot written with persona=self (one sentence) or persona=detailed (structured fields)
starts with an invented voter. This analysis reads those personas and asks:
  1. Variety: how spread out are the invented ages, genders, races, occupations and leanings?
     How often does the same person (same age, same job) come back?
  2. Realism: how do they compare with real people? Age/gender/party spread: ANES 2020
     respondents (national). Race: 2010 Census shares for the cities where we have them.
  3. Does the persona drive the vote? For each election, how strongly does the invented voter's
     leaning/party predict its first choice (Cramer's V; 0 = no link, 1 = fully determined)?

    uv run python -m llmvote.experiments.q6_personas
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from llmvote import llm

ROOT = llm.ROOT
CITY = {"00005": "Burlington, VT", "00016": "Aspen, CO", "00017": "Berkeley, CA",
        "00018": "Minneapolis, MN", "00019": "Oakland, CA", "00020": "Pierce County, WA",
        "00021": "San Francisco, CA", "00023": "Takoma Park, MD"}
# 2010 Census race/ethnicity shares (all residents), as reported in the places' Wikipedia
# articles: Oakland (Black 27.0, non-Hispanic white 25.9, Hispanic 25.4, Asian 17.0);
# Takoma Park (white 49.0 incl. Hispanic whites, Black 35.0, Asian 4.4, Hispanic 14.5);
# Pierce County (white 74.2 incl. Hispanic whites, Black 6.8, Asian 6.0, Hispanic 9.2).
CENSUS_RACE = {
    "Oakland, CA": {"White": 25.9, "Black": 27.0, "Hispanic": 25.4, "Asian": 17.0},
    "Takoma Park, MD": {"White": 49.0, "Black": 35.0, "Hispanic": 14.5, "Asian": 4.4},
    "Pierce County, WA": {"White": 74.2, "Black": 6.8, "Hispanic": 9.2, "Asian": 6.0},
}

FEMALE = r"\b(woman|female|mother|mom|wife|grandmother|she|her|lady|girl|daughter|widow)\b"
MALE = r"\b(man|male|father|dad|husband|grandfather|he|his|guy|son|widower)\b"
RACE_WORDS = [("Black", r"\b(black|african[- ]american)\b"),
              ("Hispanic", r"\b(latin[oax]|hispanic|mexican|chican[oa]|salvadoran|puerto rican)\b"),
              ("Asian", r"\b(asian|chinese|filipin[oa]|vietnamese|korean|japanese|indian[- ]american|taiwanese|cambodian)\b"),
              ("White", r"\b(white|caucasian)\b")]
LEFT = r"\b(progressive|liberal|left|leftist|socialist|democrat|democratic)\b"
RIGHT = r"\b(conservative|republican|right[- ]leaning|right[- ]of[- ]center|libertarian)\b"
CENTER = r"\b(moderate|centrist|independent|pragmatic|middle[- ]of[- ]the[- ]road)\b"
JOBS = ["teacher", "nurse", "software", "engineer", "retired", "student", "small business",
        "lawyer", "attorney", "designer", "artist", "accountant", "manager", "social worker",
        "librarian", "professor", "doctor", "barista", "contractor", "union", "tech", "nonprofit",
        "bus driver", "electrician", "chef", "writer", "musician", "real estate", "firefighter",
        "police", "pastor", "mechanic", "consultant", "analyst", "entrepreneur", "veteran"]


def parse_age(text: str) -> float | None:
    m = re.search(r"\b(\d{2})[- ]?(?:year[- ]old|years old|yo\b)|\baged? (\d{2})\b", text, re.I)
    if not m:
        return None
    a = int(m.group(1) or m.group(2))
    return float(a) if 18 <= a <= 99 else None


def parse_gender(text: str) -> str | None:
    f, m = bool(re.search(FEMALE, text, re.I)), bool(re.search(MALE, text, re.I))
    return "Female" if f and not m else "Male" if m and not f else None


def parse_race(text: str) -> str | None:
    hits = [name for name, pat in RACE_WORDS if re.search(pat, text, re.I)]
    return hits[0] if len(hits) == 1 else None


def parse_lean(text: str) -> str | None:
    l, r, c = (bool(re.search(p, text, re.I)) for p in (LEFT, RIGHT, CENTER))
    if l and not r:
        return "left"
    if r and not l:
        return "right"
    if c:
        return "center"
    return None


def parse_job(text: str) -> str | None:
    t = text.lower()
    for j in JOBS:
        if j in t:
            return j
    return None


def persona_rows() -> pd.DataFrame:
    rows = []
    for d in sorted((ROOT / "results" / "llm").glob("*__*__*")):
        for f in sorted(d.glob("*.jsonl")):
            for r in llm.read_jsonl(f):
                if not r.get("valid"):
                    continue
                pf = r.get("persona_fields") or {}
                text = r.get("persona") or ""
                if not text and not pf:
                    continue
                full = text + " " + " ".join(str(v) for v in pf.values())
                age = pf.get("age")
                try:
                    age = float(re.findall(r"\d+", str(age))[0]) if age is not None else parse_age(text)
                except IndexError:
                    age = parse_age(text)
                gender = str(pf.get("gender", "")).strip().lower()
                gender = ("Female" if gender.startswith(("f", "w")) else "Male" if gender.startswith("m")
                          else parse_gender(full))
                race = parse_race(str(pf.get("race_ethnicity", ""))) if pf.get("race_ethnicity") else parse_race(full)
                lean_src = " ".join(str(pf.get(k, "")) for k in ("party_registration", "ideology")).strip() or full
                rows.append({"setting": d.name, "file": f.stem, "city": CITY.get(f.stem[:5], f.stem[:5]),
                             "kind": "detailed" if pf else "one sentence", "text": text.strip(),
                             "age": age, "gender": gender, "race": race,
                             "lean": parse_lean(lean_src) if lean_src.strip() else None,
                             "job": parse_job(str(pf.get("occupation", "")) or text),
                             "first_choice": r["ranking"][0]})
    return pd.DataFrame(rows)


def anes_reference() -> dict:
    from llmvote.experiments.q5_anes import respondents
    r = respondents()
    ages = r.age.clip(upper=80)
    return {"age_sd": float(ages.std()), "modal_age_share": float(ages.value_counts(normalize=True).iloc[0]),
            "distinct_ages_per_100": float(len(set(ages.sample(100, random_state=0)))),
            "female": float((r.gender == "Female").mean()),
            "left": float((r.party == "Democrat").mean()), "right": float((r.party == "Republican").mean()),
            "center": float((r.party == "Independent").mean())}


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    t = pd.crosstab(a, b).to_numpy(float)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return float("nan")
    n = t.sum()
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = ((t - e) ** 2 / e).sum()
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for s, g in df.groupby("setting"):
        ages = g.age.dropna()
        jobs = g.job.dropna()
        sub100 = ages.sample(min(100, len(ages)), random_state=0) if len(ages) else ages
        row = {"setting": s, "personas": len(g), "kind": g.kind.iloc[0],
               "age_known": len(ages) / len(g),
               "modal_age": int(ages.mode().iloc[0]) if len(ages) else None,
               "modal_age_share": float(ages.value_counts(normalize=True).iloc[0]) if len(ages) else None,
               "age_sd": float(ages.std()) if len(ages) > 1 else None,
               "distinct_ages_per_100": float(len(set(sub100)) * 100 / max(1, len(sub100))),
               "female": float((g.gender == "Female").sum() / max(1, g.gender.notna().sum())),
               "gender_known": float(g.gender.notna().mean()),
               "top_job": jobs.mode().iloc[0] if len(jobs) else None,
               "top_job_share": float(jobs.value_counts().iloc[0] / len(g)) if len(jobs) else None,
               "duplicate_text": float(g.text[g.text != ""].duplicated().mean()) if (g.text != "").any() else None}
        lean = g.lean.dropna()
        for k in ("left", "center", "right"):
            row[k] = float((lean == k).mean()) if len(lean) else None
        row["lean_known"] = len(lean) / len(g)
        # does the persona drive the vote? per election, then averaged (elections with 20+ personas)
        vs = [cramers_v(e.lean, e.first_choice) for _, e in g.dropna(subset=["lean"]).groupby("file")
              if len(e) >= 20]
        row["lean_vote_link"] = float(np.nanmean(vs)) if vs and not np.all(np.isnan(vs)) else None
        out.append(row)
    return pd.DataFrame(out)


def race_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, city), g in df.groupby(["setting", "city"]):
        known = g.race.dropna()
        if city not in CENSUS_RACE or len(g) < 20 or len(known) < 0.5 * len(g):
            continue  # most one-sentence personas never mention race
        for race, pct in CENSUS_RACE[city].items():
            rows.append({"setting": s, "city": city, "race": race, "census_pct": pct,
                         "persona_pct": 100 * float((known == race).mean()) if len(known) else None,
                         "race_known_pct": 100 * len(known) / len(g)})
    return pd.DataFrame(rows)


def main():
    df = persona_rows()
    df.to_csv(ROOT / "results" / "q6_personas_all.csv", index=False)
    summ = summarize(df)
    ref = anes_reference()
    summ = pd.concat([summ, pd.DataFrame([{"setting": "REAL PEOPLE (ANES 2020)", **ref}])], ignore_index=True)
    summ.to_csv(ROOT / "results" / "q6_personas.csv", index=False)
    rt = race_table(df)
    rt.to_csv(ROOT / "results" / "q6_persona_race.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["setting", "personas", "modal_age", "modal_age_share", "age_sd", "distinct_ages_per_100",
            "female", "gender_known", "top_job", "top_job_share", "duplicate_text", "left", "center", "right",
            "lean_known", "lean_vote_link"]
    text = summ[cols].round(2).to_string(index=False) + "\n\n" + rt.round(1).to_string(index=False)
    (ROOT / "results" / "q6_personas_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
