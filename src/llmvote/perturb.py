"""Model-free distortions of a human profile, mimicking how LLM voters might err (Q2).

Each function takes a Profile and returns a new Profile. Randomness comes from an explicit
np.random.Generator. Perturbations act on voters, so they are applied to counts by binomial
thinning, which keeps them fast on profiles with 10^5 voters.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .profile import Profile


def homogenize(p: Profile, prob: float, rng: np.random.Generator, group_of=None) -> Profile:
    """With probability `prob`, each voter adopts the modal ballot of their group.

    `group_of(ballot) -> key` defaults to the first choice, i.e. "a stereotypical X supporter".
    Swap in a demographic or precinct key once that data is available.
    """
    group_of = group_of or (lambda b: b[0])
    by_group: dict = defaultdict(Counter)
    for b, k in zip(p.ballots, p.counts):
        by_group[group_of(b)][b] += int(k)
    mode = {g: c.most_common(1)[0][0] for g, c in by_group.items()}

    out: Counter = Counter()
    switched = rng.binomial(p.counts, prob)
    for b, k, s in zip(p.ballots, p.counts, switched):
        out[b] += int(k - s)
        out[mode[group_of(b)]] += int(s)
    return Profile.from_counter(p.candidates, out, title=p.title, meta=dict(p.meta))


def complete(
    p: Profile,
    prob: float,
    rng: np.random.Generator,
    depth: int | None = None,
    min_donors: int = 5,
    imputation: str = "hotdeck",
) -> Profile:
    """With probability `prob`, a voter extends their ballot to `depth` choices (default: all).

    This mimics an LLM voter that fills in every rank where a human would have stopped. Each next
    choice is imputed from human voters who started the same way ("hot deck"):

    1. among ballots that share this exact prefix and continue past it (if at least `min_donors`
       of them do), draw the next choice from what those voters ranked next;
    2. otherwise (e.g. past a 3-rank cap, where nobody continues), draw from how often each
       unranked candidate appears lower down on ballots in the same first-choice bloc;
    3. otherwise, uniformly at random.

    With imputation="uniform", every added choice is uniformly random instead, i.e. the voter
    ranks more candidates but the added part carries no information about their preferences.

    Voters are processed in groups: the s affected voters with ballot b are split across possible
    next choices with one multinomial draw, and the process recurses.
    """
    depth = p.m if depth is None else min(depth, p.m)
    nxt: dict = defaultdict(Counter)
    bloc: dict = defaultdict(Counter)
    for b, k in zip(p.ballots, p.counts):
        for i in range(1, len(b)):
            nxt[b[:i]][b[i]] += int(k)
            bloc[b[0]][b[i]] += int(k)

    out: Counter = Counter()

    def extend(b: tuple, s: int):
        if len(b) >= depth:
            out[b] += s
            return
        ranked = set(b)
        cands = [c for c in range(p.m) if c not in ranked]
        donors = nxt.get(b)
        if imputation == "uniform":
            w = np.ones(len(cands))
        elif donors and sum(donors.values()) >= min_donors:
            w = np.array([donors.get(c, 0) for c in cands], float)
        else:
            w = np.array([bloc[b[0]].get(c, 0) for c in cands], float)
        if w.sum() == 0:
            w = np.ones(len(cands))
        for c, d in zip(cands, rng.multinomial(s, w / w.sum())):
            if d:
                extend(b + (c,), int(d))

    switched = rng.binomial(p.counts, prob)
    for b, k, s in zip(p.ballots, p.counts, switched):
        out[b] += int(k - s)
        if s:
            extend(b, int(s))
    return Profile.from_counter(p.candidates, out, title=p.title, meta=dict(p.meta))


def truncate(p: Profile, max_len: int) -> Profile:
    """Cap every ballot at `max_len` choices (deterministic)."""
    out: Counter = Counter()
    for b, k in zip(p.ballots, p.counts):
        out[b[:max_len]] += int(k)
    return Profile.from_counter(p.candidates, out, title=p.title, meta=dict(p.meta))


def noise(p: Profile, prob: float, rng: np.random.Generator) -> Profile:
    """With probability `prob`, a voter's ballot is replaced by a uniformly random ranking of the
    same length (keeping that voter's truncation level)."""
    out: Counter = Counter()
    switched = rng.binomial(p.counts, prob)
    by_len: Counter = Counter()
    for b, k, s in zip(p.ballots, p.counts, switched):
        out[b] += int(k - s)
        by_len[len(b)] += int(s)
    for L, S in by_len.items():
        if S == 0:
            continue
        perms = np.argsort(rng.random((S, p.m)), axis=1)[:, :L]
        rows, cnt = np.unique(perms, axis=0, return_counts=True)
        for r, c in zip(rows, cnt):
            out[tuple(int(x) for x in r)] += int(c)
    return Profile.from_counter(p.candidates, out, title=p.title, meta=dict(p.meta))
