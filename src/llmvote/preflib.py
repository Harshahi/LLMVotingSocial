"""Download and parse PrefLib .soi/.toi election files (cached under data/preflib/)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import requests

from .profile import Profile

RAW = "https://raw.githubusercontent.com/PrefLib/PrefLib-Data/main/datasets"
API = "https://api.github.com/repos/PrefLib/PrefLib-Data/contents/datasets"
CACHE = Path(__file__).resolve().parents[2] / "data" / "preflib"

# US municipal RCV elections on PrefLib (real ballots, truncated, no voter demographics).
US_RCV_DATASETS = [
    "00005 - burlington",
    "00016 - aspen",
    "00017 - berkley",
    "00018 - minneapolis",
    "00019 - oakland",
    "00020 - pierce",
    "00021 - sf",
    "00023 - takomapark",
]


def list_files(dataset: str, exts=(".soi", ".toi")) -> list[str]:
    """Data files in a dataset. Uses the local cache when present (the GitHub API is rate-limited)."""
    local = CACHE / dataset
    if local.is_dir():
        files = sorted(f.name for f in local.iterdir() if f.name.endswith(exts))
        if files:
            return files
    r = requests.get(f"{API}/{quote(dataset)}", timeout=30)
    r.raise_for_status()
    return sorted(f["name"] for f in r.json() if f["name"].endswith(exts))


def fetch(dataset: str, fname: str) -> Path:
    path = CACHE / dataset / fname
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{RAW}/{quote(dataset)}/{fname}", timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


_TIE = re.compile(r"\{[^}]*\}")


def parse(path: Path) -> Profile:
    """Parse a PrefLib ordinal file into a Profile of strict truncated ballots.

    A tie ({a,b}) on an RCV ballot is an overvote, so the ballot is cut just before the tie, as
    most RCV jurisdictions do. Candidates are re-indexed from 0.
    """
    names: dict[int, str] = {}
    title = ""
    counter: Counter = Counter()
    n_overvote = 0
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("#"):
            if line.startswith("# TITLE:"):
                title = line.split(":", 1)[1].strip()
            m = re.match(r"# ALTERNATIVE NAME (\d+): (.*)", line)
            if m:
                names[int(m.group(1))] = m.group(2).strip().strip('"')
            continue
        if ":" not in line:
            continue
        cnt, ranking = line.split(":", 1)
        ranking = ranking.strip()
        tie = _TIE.search(ranking)
        if tie:
            n_overvote += int(cnt)
            ranking = ranking[: tie.start()]
        ballot = tuple(int(x) - 1 for x in ranking.split(",") if x.strip())
        if ballot:
            counter[ballot] += int(cnt)
    m = max(names) if names else 0
    cands = [names.get(i + 1, str(i + 1)) for i in range(m)]
    return Profile.from_counter(
        cands, counter, title=title, meta={"file": path.name, "overvoted": n_overvote}
    )


def load(dataset: str, fname: str) -> Profile:
    return parse(fetch(dataset, fname))


def load_all_us_rcv() -> list[Profile]:
    out = []
    for ds in US_RCV_DATASETS:
        for f in list_files(ds):
            p = load(ds, f)
            p.meta["dataset"] = ds
            out.append(p)
    return out
