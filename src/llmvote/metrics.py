"""Profile-level measures shared by the analyses (RCV elections and ANES)."""

from __future__ import annotations

import itertools

import numpy as np

from llmvote.profile import Profile


def kendall(p: Profile) -> float:
    """Mean normalized Kendall-tau distance over all pairs of voters.

    Unranked candidates tie below every ranked one; a candidate pair counts as a disagreement only
    when both voters order it strictly and in opposite directions.
    """
    R = np.repeat(p.rank_matrix(), p.counts.astype(int), axis=0)  # voters x candidates
    n, m = R.shape
    if n < 2:
        return float("nan")
    iu, ju = np.triu_indices(m, 1)
    S = np.sign(R[:, iu] - R[:, ju]).astype(np.int8)
    if n > 1500:  # keep memory bounded on very large electorates: use a random subset of voters
        S = S[np.random.default_rng(0).choice(n, 1500, replace=False)]
        n = 1500
    opposite = (S[:, None, :] * S[None, :, :] < 0).sum(-1)
    return float(opposite[np.triu_indices(n, 1)].mean() / len(iu))


def single_peaked(p: Profile) -> tuple[float, tuple[int, ...]]:
    """Share of voters whose ballot is single-peaked on the best left-right axis, and that axis.

    A (possibly truncated) ballot is single-peaked on an axis when its ranked candidates, read in
    order, grow outward from the first choice one neighbor at a time: each next choice sits directly
    left or right of the interval already ranked. All m!/2 axes are tried (fine for m <= 8).
    """
    best, best_axis = -1.0, tuple(range(p.m))
    for axis in itertools.permutations(range(p.m)):
        if axis[0] > axis[-1]:
            continue  # an axis and its mirror image are the same
        pos = np.empty(p.m, dtype=int)
        pos[list(axis)] = np.arange(p.m)
        ok = 0
        for b, k in zip(p.ballots, p.counts):
            lo = hi = pos[b[0]]
            good = True
            for c in b[1:]:
                q = pos[c]
                if q == lo - 1:
                    lo = q
                elif q == hi + 1:
                    hi = q
                else:
                    good = False
                    break
            ok += k * good
        share = ok / p.n
        if share > best:
            best, best_axis = share, axis
    return float(best), best_axis


def rank_moments(p: Profile) -> tuple[np.ndarray, np.ndarray]:
    """Per candidate: mean and standard deviation of its rank position (1 = first; unranked = m+1)."""
    R = p.rank_matrix().astype(float) + 1  # unranked = m -> m+1
    w = p.counts / p.n
    mean = (R * w[:, None]).sum(0)
    var = (((R - mean) ** 2) * w[:, None]).sum(0)
    return mean, np.sqrt(var)
