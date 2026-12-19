"""Uttar Pradesh assembly elections (2017, 2022) joined to Census 2011 demographics.

Sources (see ../README.md for citations and terms):
- TCPD Lok Dhaba, Uttar_Pradesh_AE.csv.gz: candidate-level results for every assembly constituency (AC).
- SHRUG v2.2 pc11_pca_clean_con08.csv: Census 2011 Primary Census Abstract by AC (350 of 403 UP ACs;
  most large-city ACs are missing).
- Census 2011 district table (Kaggle mirror): religion shares by district (71 districts in 2011).

    cd India && uv run --project .. python src/up_data.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
# party codes vary across years in TCPD; group them
PARTY_GROUPS = {"BJP": ["BJP"], "SP": ["SP"], "BSP": ["BSP"], "INC": ["INC"], "RLD": ["RLD"],
                "ApnaDal": ["ADAL", "ADS", "AD(S)"], "SBSP": ["SBSP"], "NISHAD": ["NINSHAD", "NISHAD"]}
# pre-poll alliances: 2017 BJP+Apna Dal+SBSP vs SP+INC; 2022 BJP+Apna Dal+Nishad vs SP+RLD+SBSP
ALLIANCES = {2017: {"NDA": ["BJP", "ApnaDal", "SBSP"], "SP_alliance": ["SP", "INC"]},
             2022: {"NDA": ["BJP", "ApnaDal", "NISHAD"], "SP_alliance": ["SP", "RLD", "SBSP"]}}


def results(year: int) -> pd.DataFrame:
    """One row per candidate in the general election of `year`."""
    d = pd.read_csv(RAW / "tcpd" / "up_ae.csv.gz", low_memory=False)
    d = d[(d.Year == year) & (d.Poll_No == 0)].copy()
    d["Votes"] = pd.to_numeric(d.Votes, errors="coerce").fillna(0)
    return d


def by_constituency(year: int) -> pd.DataFrame:
    """One row per AC: vote share of each major party, winner, margin, turnout, district."""
    d = results(year)
    rows = []
    for ac, g in d.groupby("Constituency_No"):
        valid = g.Votes.sum()
        g = g.sort_values("Votes", ascending=False)
        row = {"ac": int(ac), "name": g.Constituency_Name.iloc[0], "district": g.District_Name.iloc[0],
               "sub_region": g.Sub_Region.iloc[0], "type": g.Constituency_Type.iloc[0],
               "valid_votes": valid, "electors": pd.to_numeric(g.Electors, errors="coerce").max(),
               "winner_party": g.Party.iloc[0], "runner_party": g.Party.iloc[1],
               "margin_share": (g.Votes.iloc[0] - g.Votes.iloc[1]) / valid, "n_cand": len(g)}
        for p, codes in PARTY_GROUPS.items():
            row[f"share_{p}"] = g.loc[g.Party.isin(codes), "Votes"].sum() / valid
        for a, members in ALLIANCES[year].items():
            row[f"share_{a}"] = sum(row[f"share_{m}"] for m in members)
        inv = {c: p for p, codes in PARTY_GROUPS.items() for c in codes}
        row["winner_party"] = inv.get(row["winner_party"], row["winner_party"])
        row["runner_party"] = inv.get(row["runner_party"], row["runner_party"])
        row["share_NOTA"] = g.loc[g.Party == "NOTA", "Votes"].sum() / valid
        rows.append(row)
    t = pd.DataFrame(rows)
    t["turnout"] = t.valid_votes / t.electors
    return t


def ac_demographics() -> pd.DataFrame:
    """Census 2011 by AC (SHRUG): SC and ST share, literacy, share of children 0-6."""
    c = pd.read_csv(RAW / "shrug" / "pc11_pca_clean_con08.csv")
    c = c[c.ac08_id.str.startswith("2008-09-")].copy()  # state code 09 = Uttar Pradesh
    c["ac"] = c.ac08_id.str[-3:].astype(int)
    pop = c.pc11_pca_tot_p
    out = pd.DataFrame({"ac": c.ac, "pop2011": pop, "sc_share": c.pc11_pca_p_sc / pop,
                        "st_share": c.pc11_pca_p_st / pop,
                        "literacy": c.pc11_pca_p_lit / (pop - c.pc11_pca_p_06)})
    return out


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


# 2011 Census district names that differ from TCPD's district names
DIST_ALIASES = {"jyotibaphulenagar": "amroha", "kanshiramnagar": "kasganj", "mahamayanagar": "hathras",
                "santravidasnagarbhadohi": "bhadohi", "santravidasnagar": "bhadohi",
                "allahabad": "prayagraj", "faizabad": "ayodhya", "kanpurdehat": "kanpurdehat",
                "kanpurnagar": "kanpurnagar", "barabanki": "barabanki", "siddharthnagar": "siddharthnagar",
                "shrawasti": "shravasti", "bara banki": "barabanki",
                # TCPD (post-2011) district names -> 2011 Census district (parent district if new)
                "badaun": "budaun", "bheemnagar": "moradabad", "chhatrapathishahujimaharajgar": "sultanpur",
                "gautambudhnagar": "gautambuddhanagar", "kanpurgrameen": "kanpurdehat",
                "lakhimpurkheri": "kheri", "maharajganj": "mahrajganj", "panchsheelnagar": "ghaziabad",
                "prabuddhanagar": "muzaffarnagar", "ramabainagar": "kanpurdehat"}


def district_religion() -> pd.DataFrame:
    d = pd.read_csv(RAW / "census" / "districts2011.csv")
    d = d[d["State name"].str.upper().str.contains("UTTAR PRADESH")].copy()
    d["key"] = d["District name"].map(norm).map(lambda k: DIST_ALIASES.get(k, k))
    return pd.DataFrame({"dkey": d.key, "muslim_share_district": d.Muslims / d.Population,
                         "district_pop2011": d.Population,
                         "urban_hh_share_district": d.Urban_Households / d.Households})


def build(year: int) -> pd.DataFrame:
    t = by_constituency(year).merge(ac_demographics(), on="ac", how="left")
    t["dkey"] = t.district.map(norm).map(lambda k: DIST_ALIASES.get(k, k))
    t = t.merge(district_religion(), on="dkey", how="left")
    t["year"] = year
    return t


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for y in (2017, 2022):
        t = build(y)
        t.to_csv(OUT / f"up_{y}_constituencies.csv", index=False)
        seats = t.winner_party.value_counts().head(6).to_dict()
        print(f"{y}: {len(t)} ACs | seats {seats}")
        print(f"   with AC census: {t.sc_share.notna().sum()} | with district religion: "
              f"{t.muslim_share_district.notna().sum()} | unmatched districts: "
              f"{sorted(t.loc[t.muslim_share_district.isna(), 'district'].unique())[:12]}")
