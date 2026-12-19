"""Cast-vote records (CVRs) for newer RCV elections: NYC 2021/2025 mayoral primaries and Alaska 2022/2024.

Source: "Single winner ranked choice voting CVRs" (Deb Otis, Harvard Dataverse, doi:10.7910/DVN/AMK8PJ),
one tab-separated file per contest in data/cvr/. Each row is a ballot with
rank1..rankK and the place it was cast. We keep the state legislative district of each ballot
(NYC: Assembly District from "AD: 66 ED: 028"; Alaska: State House district) so ballots can be
joined to Census demographics (see experiments/q7_districts.py).

Ballot rules: "skipped"/"undervote" ranks are skipped; an "overvote" ends the ballot (as with the
PrefLib data); repeated candidates count once; write-ins are kept as a candidate here and dropped
later by llm.named_human_profile.
"""

from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from llmvote.profile import Profile

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "cvr"

NAMES = {  # "Last, First" or ticket labels -> the name a voter would know
    "Peltola, Mary S.": "Mary Peltola", "Begich, Nick": "Nick Begich", "Palin, Sarah": "Sarah Palin",
    "Murkowski, Lisa": "Lisa Murkowski", "Tshibaka, Kelly C.": "Kelly Tshibaka",
    "Chesbro, Patricia R.": "Pat Chesbro", "Kelley, Buzz A.": "Buzz Kelley",
    "Dunleavy/Dahlstrom": "Mike Dunleavy", "Walker/Drygas": "Bill Walker", "Gara/Cook": "Les Gara",
    "Pierce/Grunwald": "Charlie Pierce", "Howe, John Wayne": "John Wayne Howe",
    "Hafner, Eric": "Eric Hafner",
}

CVR_ELECTIONS = {
    "nyc-2021-mayor.cvr": {"path": "NYC_2021_DEM_Mayor.tab", "state": "36", "max_ranks": 5,
                           "title": "2021 New York City Democratic Mayoral Primary"},
    "nyc-2025-mayor.cvr": {"path": "NYC_2025_DEM_Mayor.tab", "state": "36", "max_ranks": 5,
                           "title": "2025 New York City Democratic Mayoral Primary"},
    "nyc-2021-comptroller.cvr": {"path": "NYC_2021_DEM_Comptroller.tab", "state": "36", "max_ranks": 5,
                                 "title": "2021 New York City Democratic Primary for Comptroller"},
    "nyc-2025-comptroller.cvr": {"path": "NYC_2025_DEM_Comptroller.tab", "state": "36", "max_ranks": 5,
                                 "title": "2025 New York City Democratic Primary for Comptroller"},
    "ak-2022-house-special.cvr": {"path": "AK_2022_USHouse_Special.tab", "state": "02", "max_ranks": 4,
                                  "title": "August 2022 Alaska special general election for U.S. House"},
    "ak-2022-senate.cvr": {"path": "AK_2022_USSenate.tab", "state": "02", "max_ranks": 4,
                           "title": "2022 Alaska U.S. Senate general election"},
    "ak-2022-governor.cvr": {"path": "AK_2022_Governor.tab", "state": "02", "max_ranks": 4,
                             "title": "2022 Alaska gubernatorial general election"},
    "ak-2024-house.cvr": {"path": "AK_2024_USHouse.tab", "state": "02", "max_ranks": 4,
                          "title": "2024 Alaska U.S. House general election"},
}
SKIP = {"skipped", "undervote", ""}


def district_of(row: pd.Series, state: str) -> str | None:
    """State legislative (lower house) district number as a string, e.g. '66'."""
    if state == "36":
        m = re.search(r"AD:\s*(\d+)", str(row.get("Precinct", "")))
        return str(int(m.group(1))) if m else None
    for col in ("district", "precinct", "precinctPortion"):
        v = str(row.get(col, ""))
        m = re.search(r"House District (\d+)|^District (\d+)|^(\d{2})-\d{3}", v)
        if m:
            return str(int(next(g for g in m.groups() if g)))
    return None


def parse(path: Path, state: str) -> tuple[list[str], Counter]:
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    ranks = [c for c in d.columns if re.fullmatch(r"rank\d+", c)]
    if state == "36":
        dist = d["Precinct"].str.extract(r"AD:\s*(\d+)")[0]
    else:
        dist = pd.Series(None, index=d.index, dtype=object)
        for col in ("district", "precinct", "precinctPortion"):
            if col in d:
                got = d[col].str.extract(r"House District (\d+)|^District (\d+)|^(\d{2})-\d{3}")
                got = got.bfill(axis=1)[0]
                dist = dist.fillna(got)
    dist = dist.map(lambda x: None if pd.isna(x) else str(int(x)))
    cands: dict[str, int] = {}
    cnt: Counter = Counter()
    for r, dd in zip(d[ranks].itertuples(index=False, name=None), dist):
        b, seen = [], set()
        for v in r:
            v = v.strip()
            if v.lower() in SKIP:
                continue
            if v.lower() == "overvote":
                break
            v = NAMES.get(v, v)
            i = cands.setdefault(v, len(cands))
            if i not in seen:
                seen.add(i)
                b.append(i)
        if b:
            cnt[(dd, tuple(b))] += 1
    return list(cands), cnt


def load(key: str) -> tuple[Profile, Counter]:
    """(whole-electorate profile, Counter of (district, ballot) -> count). Cached as a pickle."""
    info = CVR_ELECTIONS[key]
    cache = DIR / (key + ".pkl")
    if cache.exists():
        cands, cnt = pickle.loads(cache.read_bytes())
    else:
        cands, cnt = parse(DIR / info["path"], info["state"])
        cache.write_bytes(pickle.dumps((cands, cnt)))
    total: Counter = Counter()
    for (_, b), k in cnt.items():
        total[b] += k
    p = Profile.from_counter(cands, total, title=info["title"],
                             meta={"file": key, "source": "cvr", "state": info["state"]})
    return p, cnt


def load_all() -> list[Profile]:
    return [load(k)[0] for k in CVR_ELECTIONS if (DIR / CVR_ELECTIONS[k]["path"]).exists()]


def district_profiles(key: str, min_ballots: int = 200) -> dict[str, Profile]:
    """One profile per legislative district (same candidate indexing as load(key)[0])."""
    p, cnt = load(key)
    by: dict[str, Counter] = {}
    for (dd, b), k in cnt.items():
        if dd is not None:
            by.setdefault(dd, Counter())[b] += k
    return {dd: Profile.from_counter(p.candidates, c, title=f"{p.title}, district {dd}", meta=dict(p.meta))
            for dd, c in by.items() if sum(c.values()) >= min_ballots}


def summary(key: str) -> dict:
    p, _ = load(key)
    L = p.lengths()
    return {"key": key, "ballots": p.n, "candidates": p.m, "bullet": float(p.counts[L == 1].sum() / p.n),
            "mean_len": float(np.average(L, weights=p.counts))}
