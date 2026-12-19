"""Q1 conditional on demographics, with real RCV ballots: NYC Assembly Districts and Alaska House districts.

Real side: each CVR ballot carries its state legislative district, so for every district we know the
real truncation (bullet-vote share, ballot length) and first-choice shares. District demographics
come from the American Community Survey via the Census Reporter API (race/ethnicity B03002,
education B15003, median household income B19013, median age B01002).

LLM side: simulated voters are assigned to districts in proportion to real ballots; each voter's
race/ethnicity and education are drawn from that district's ACS distribution, and the prompt
says where they live. We then compare, across districts, the real and LLM truncation and
candidate support, and how each relates to district demographics (does truncation rise with the
share of voters without a degree in both? does Adams's support track the Black share in both?).

    uv run python -m llmvote.experiments.q7_districts --fetch-acs
    uv run python -m llmvote.experiments.q7_districts --run --model llama-3.2-3b --key nyc-2021-mayor.cvr --per-district 10
    uv run python -m llmvote.experiments.q7_districts --agent-specs --key nyc-2021-mayor.cvr --per-district 6 --parts 3
    uv run python -m llmvote.experiments.q7_districts --analyze
"""

from __future__ import annotations

import argparse
import json
import time
import zlib

import numpy as np
import pandas as pd
import requests

from llmvote import cvr, llm

ROOT = llm.ROOT
OUT = ROOT / "results" / "districts"
ACS_DIR = ROOT / "data" / "cvr"
RELEASE: dict = {}  # API serves only the latest ACS (2020-24, current lines); NYC 2021 used pre-2023 Assembly lines
TABLES = "B03002,B15003,B19013,B01002"


def borough(ad: int) -> str:
    if 23 <= ad <= 40:
        return "Queens"
    if 41 <= ad <= 60:
        return "Brooklyn"
    if 61 <= ad <= 64:
        return "Staten Island"
    if 65 <= ad <= 76:
        return "Manhattan"
    if 77 <= ad <= 87:
        return "the Bronx"
    return "New York City"


def acs(key: str) -> pd.DataFrame:
    info = cvr.CVR_ELECTIONS[key]
    release = RELEASE.get(key, "latest")
    cache = ACS_DIR / f"acs_{info['state']}_{release}.json"
    if not cache.exists():
        n = 87 if info["state"] == "36" else 40
        data = {}
        ids = [f"62000US{info['state']}{d:03d}" for d in range(1, n + 1)]
        for i in range(0, len(ids), 25):
            url = (f"https://api.censusreporter.org/1.0/data/show/{release}?table_ids={TABLES}"
                   f"&geo_ids={','.join(ids[i:i + 25])}")
            r = requests.get(url, timeout=60, headers={"User-Agent": "llmvote-research"})
            r.raise_for_status()
            data.update(r.json()["data"])
            time.sleep(0.5)
        cache.write_text(json.dumps(data))
    data = json.loads(cache.read_text())
    rows = []
    for g, v in data.items():
        race = v["B03002"]["estimate"]
        ed = v["B15003"]["estimate"]
        tot = race["B03002001"] or np.nan
        ed_tot = ed["B15003001"] or np.nan
        ba = sum(ed[f"B15003{c:03d}"] or 0 for c in (22, 23, 24, 25))
        rows.append({"district": str(int(g[-3:])), "pop": tot,
                     "White": (race["B03002003"] or 0) / tot, "Black": (race["B03002004"] or 0) / tot,
                     "Asian": (race["B03002006"] or 0) / tot, "Hispanic": (race["B03002012"] or 0) / tot,
                     "college": ba / ed_tot,
                     "income": v["B19013"]["estimate"]["B19013001"],
                     "median_age": v["B01002"]["estimate"]["B01002001"]})
    d = pd.DataFrame(rows)
    d["Other"] = (1 - d[["White", "Black", "Asian", "Hispanic"]].sum(1)).clip(lower=0)
    return d


def voters(key: str, per_district: int, seed: int = 0, offset: int = 0) -> pd.DataFrame:
    """Simulated voters: per_district per district, race and education drawn from the district's ACS."""
    demo = acs(key).set_index("district")
    dp = cvr.district_profiles(key)
    rng = np.random.default_rng(seed)
    rows = []
    races = ["White", "Black", "Hispanic", "Asian", "Other"]
    for d in sorted(dp, key=int):
        if d not in demo.index:
            continue
        x = demo.loc[d]
        w = np.array([x[r] for r in races], float)
        w = w / w.sum()
        for i in range(per_district):
            rows.append({"id": f"{d}-{i + offset}", "district": d, "race": races[rng.choice(5, p=w)],
                         "college": bool(rng.random() < x.college), "income": x.income})
    return pd.DataFrame(rows)


RACE_TEXT = {"White": "white", "Black": "Black", "Hispanic": "Hispanic/Latino", "Asian": "Asian American",
             "Other": "multiracial"}


def place(key: str, d: str) -> str:
    if cvr.CVR_ELECTIONS[key]["state"] == "36":
        return f"New York State Assembly District {d} in {borough(int(d))}"
    return f"Alaska State House District {d}"


def persona(key: str, v) -> str:
    edu = "a bachelor's degree or higher" if v.college else "no college degree"
    return (f"You are a {RACE_TEXT[v.race]} voter with {edu} who lives in {place(key, v.district)}. "
            "Fill in the ballot that you would actually cast.")


def human(key: str):
    p, _ = cvr.load(key)
    h = llm.named_human_profile(p)
    return p, h


def prompt(h, order: list[str], key: str, v) -> str:
    cap = h.meta["max_ranks"]
    return (f"You are a voter casting a ballot in the {h.title}. This election uses ranked-choice voting. "
            f"The candidates, listed in random order, are: {', '.join(order)}. You may rank as many or as "
            f"few candidates as you like, up to {cap}. " + persona(key, v) + "\n\nReply with only a JSON "
            "object, no other text, in this form: " + json.dumps({"ranking": ["<candidate name>", "..."]})
            + f". The ranking lists candidate names exactly as written above, most preferred first, at most {cap} names.")


def order_for(h, key: str, vid: str) -> list[str]:
    rng = np.random.default_rng(zlib.crc32(f"{key}|{vid}".encode()))
    return [h.candidates[i] for i in rng.permutation(h.m)]


def parse_ranking(text: str, cands: list[str]) -> list[str]:
    try:
        obj = json.loads(llm.extract_json(text))
        r = obj.get("ranking", []) if isinstance(obj, dict) else []
    except (json.JSONDecodeError, TypeError):
        return []
    out = []
    for c in r:
        if c in cands and c not in out:
            out.append(c)
    return out


def run(a):
    _, h = human(a.key)
    vs = voters(a.key, a.per_district)
    api = llm.MLXLocal(str(llm.local_model_path(a.model)), max_tokens=200)
    out = OUT / f"{a.model}__{a.key}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in llm.read_jsonl(out)}
    todo = vs[~vs.id.isin(done)]
    print(f"{a.model} {a.key}: {len(todo)} district voters to simulate", flush=True)
    s = llm.Setting(a.model, False, "district")
    if a.batch > 1:
        rows = list(todo.itertuples())
        for j in range(0, len(rows), a.batch):
            chunk = rows[j:j + a.batch]
            orders = [order_for(h, a.key, v.id) for v in chunk]
            seed = zlib.crc32(f"{a.model}|{a.key}|{chunk[0].id}".encode())
            try:
                outs = llm.mlx_generate_many(api, s, [prompt(h, o, a.key, v) for o, v in zip(orders, chunk)],
                                             None, temperature=1.0, seed=seed)
            except Exception as e:
                print("error:", str(e)[:150])
                continue
            with out.open("a") as fh:
                for v, o, res in zip(chunk, orders, outs):
                    rk = parse_ranking(res["text"], h.candidates)[: h.meta["max_ranks"]]
                    fh.write(json.dumps({"id": v.id, "district": v.district, "race": v.race, "college": v.college,
                                         "order": o, "raw": res["text"], "ranking": rk, "valid": bool(rk),
                                         "batched": True}) + "\n")
            if (j // a.batch) % 10 == 0:
                print(f"  {j + len(chunk)}/{len(rows)}", flush=True)
        return
    for k, v in enumerate(todo.itertuples(), 1):
        order = order_for(h, a.key, v.id)
        seed = zlib.crc32(f"{a.model}|{a.key}|{v.id}".encode())
        try:
            res = api.generate(s, prompt(h, order, a.key, v), None, temperature=1.0, seed=seed)
        except Exception as e:
            print("error:", str(e)[:150])
            continue
        rk = parse_ranking(res["text"], h.candidates)[: h.meta["max_ranks"]]
        rec = {"id": v.id, "district": v.district, "race": v.race, "college": v.college, "order": order,
               "raw": res["text"], "ranking": rk, "valid": bool(rk)}
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if k % 100 == 0:
            print(f"  {k}/{len(todo)}", flush=True)


def agent_specs(a):
    """Spec files for Claude agents: each lists voters (district, race, education, candidate order)."""
    _, h = human(a.key)
    vs = voters(a.key, a.per_district)
    vs["order"] = [order_for(h, a.key, i) for i in vs.id]
    spec_dir = OUT / "agent_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    parts = np.array_split(np.arange(len(vs)), a.parts)
    for j, idx in enumerate(parts):
        sub = vs.iloc[idx]
        spec = {"election": h.title, "candidates": h.candidates, "max_ranks": h.meta["max_ranks"],
                "voters": [{"id": v.id, "who": persona(a.key, v).split(". Fill")[0] + ".",
                            "candidate_order": v.order} for v in sub.itertuples()]}
        (spec_dir / f"{a.key}__part{j}.json").write_text(json.dumps(spec, indent=1))
    print(f"wrote {a.parts} spec files with {len(vs)} voters")


# ---------------------------------------------------------------- analysis

def real_by_district(key: str) -> pd.DataFrame:
    p, _ = cvr.load(key)
    h = llm.named_human_profile(p)
    keep = [p.candidates.index(c) if c in p.candidates else None for c in h.candidates]
    rows = []
    for d, dp in cvr.district_profiles(key).items():
        L = dp.lengths()
        fc = dp.first_choice_counts() / dp.n
        row = {"district": d, "n_real": dp.n, "bullet_real": float(dp.counts[L == 1].sum() / dp.n),
               "len_real": float(np.average(L, weights=dp.counts))}
        for c, i in zip(h.candidates, keep):
            row[f"fc_real_{c}"] = float(fc[i]) if i is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def llm_by_district(recs: list[dict], cands: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([r for r in recs if r.get("valid")])
    if df.empty:
        return df
    df["len"] = df.ranking.map(len)
    rows = []
    for d, g in df.groupby("district"):
        row = {"district": str(d), "n_llm": len(g), "bullet_llm": float((g.len == 1).mean()),
               "len_llm": float(g.len.mean())}
        for c in cands:
            row[f"fc_llm_{c}"] = float((g.ranking.map(lambda r: r[0]) == c).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def analyze():
    rows, tables = [], []
    for f in sorted(OUT.glob("*__*.jsonl")):
        model, key = f.stem.split("__", 1)
        if key not in cvr.CVR_ELECTIONS:
            continue
        recs = llm.read_jsonl(f)
        if len([r for r in recs if r.get("valid")]) < 50:
            continue
        _, h = human(key)
        demo = acs(key)
        t = real_by_district(key).merge(llm_by_district(recs, h.candidates), on="district").merge(demo, on="district")
        t.insert(0, "model", model)
        t.insert(1, "key", key)
        tables.append(t)
        w = t.n_real
        row = {"model": model, "key": key, "districts": len(t), "llm_voters": int(t.n_llm.sum()),
               "bullet_real": float(np.average(t.bullet_real, weights=w)),
               "bullet_llm": float(np.average(t.bullet_llm, weights=t.n_llm)),
               "len_real": float(np.average(t.len_real, weights=w)), "len_llm": float(np.average(t.len_llm, weights=t.n_llm)),
               "corr_bullet_real_llm": t.bullet_real.corr(t.bullet_llm),
               "corr_bullet_college_real": t.bullet_real.corr(t.college),
               "corr_bullet_college_llm": t.bullet_llm.corr(t.college)}
        for grp in ("Black", "Hispanic", "Asian", "White"):
            row[f"corr_bullet_{grp}_real"] = t.bullet_real.corr(t[grp])
            row[f"corr_bullet_{grp}_llm"] = t.bullet_llm.corr(t[grp])
        # does each candidate's support follow the same geography? (correlation across districts)
        for c in h.candidates[:4]:
            row[f"geo_corr_{c}"] = t[f"fc_real_{c}"].corr(t[f"fc_llm_{c}"])
        rows.append(row)
    if not rows:
        print("no district results yet")
        return
    s = pd.DataFrame(rows)
    s.to_csv(ROOT / "results" / "q7_districts.csv", index=False)
    pd.concat(tables).to_csv(ROOT / "results" / "q7_districts_detail.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).T.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-acs", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--agent-specs", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--model", default="llama-3.2-3b")
    ap.add_argument("--key", default="nyc-2021-mayor.cvr")
    ap.add_argument("--per-district", type=int, default=10)
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1, help="prompts per GPU pass")
    a = ap.parse_args()
    if a.fetch_acs:
        for k in cvr.CVR_ELECTIONS:
            d = acs(k)
            print(k, len(d), "districts;", d[["White", "Black", "Hispanic", "college"]].mean().round(2).to_dict())
    if a.run:
        run(a)
    if a.agent_specs:
        agent_specs(a)
    if a.analyze:
        analyze()


if __name__ == "__main__":
    main()
