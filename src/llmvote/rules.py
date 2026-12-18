"""Single-winner voting rules on truncated ballots.

Each rule returns the winning candidate index. Ties are broken by lowest index, deterministically
(the tests compare winner *sets* against pref_voting). Truncation conventions:

- Plurality: first choices.
- IRV: standard RCV. A ballot transfers to its next continuing candidate and is exhausted when
  none is left. Eliminate the candidate with the fewest votes until someone holds a majority of
  the continuing ballots.
- Borda: a ballot of length L gives m-1-i points to its i-th choice (0-indexed) and 0 to
  unranked candidates ("pessimistic" truncated Borda).
- Copeland and Schulze: on the pairwise majority relation, where a ranked candidate beats an
  unranked one and two unranked candidates are tied.
"""

from __future__ import annotations

import numpy as np

from .profile import Profile


def _argmax_set(x: np.ndarray, tol: float = 1e-9) -> list[int]:
    mx = x.max()
    return [int(i) for i in np.flatnonzero(x >= mx - tol)]


def plurality_scores(p: Profile) -> np.ndarray:
    return p.first_choice_counts().astype(float)


def borda_scores(p: Profile) -> np.ndarray:
    s = np.zeros(p.m)
    for b, k in zip(p.ballots, p.counts):
        for i, c in enumerate(b):
            s[c] += k * (p.m - 1 - i)
    return s


def copeland_scores(p: Profile, M: np.ndarray | None = None) -> np.ndarray:
    M = p.margins() if M is None else M
    return (M > 0).sum(1) - (M < 0).sum(1).astype(float)


def schulze_strengths(M: np.ndarray) -> np.ndarray:
    """Widest-path strengths on the margin graph (Floyd–Warshall)."""
    m = M.shape[0]
    S = np.where(M > 0, M, 0).astype(float)
    for k in range(m):
        S = np.maximum(S, np.minimum(S[:, k][:, None], S[k, :][None, :]))
    np.fill_diagonal(S, 0)
    return S


def schulze_set(p: Profile, M: np.ndarray | None = None) -> list[int]:
    M = p.margins() if M is None else M
    S = schulze_strengths(M)
    return [a for a in range(p.m) if all(S[a, b] >= S[b, a] for b in range(p.m) if b != a)]


def _irv_run(p: Profile, stop_at_majority: bool = True):
    """Run IRV elimination. Returns (winner, had_elimination_tie, tallies, alive) at the stopping
    round: the first round with a majority, or, if stop_at_majority=False, the round where two
    candidates are left."""
    alive = np.ones(p.m, dtype=bool)
    tie = False
    R = p.rank_matrix()  # unranked = m
    counts = p.counts
    while True:
        Ra = np.where(alive[None, :], R, p.m + 1)
        top = Ra.argmin(1)
        active = Ra.min(1) < p.m  # has a continuing candidate ranked
        tallies = np.bincount(top[active], weights=counts[active], minlength=p.m)
        total = tallies[alive].sum()
        best = int(np.argmax(np.where(alive, tallies, -1)))
        if alive.sum() <= 2 or (stop_at_majority and tallies[best] * 2 > total):
            return best, tie, tallies, alive.copy()
        t = np.where(alive, tallies, np.inf)
        # eliminate one candidate at a time; among tied lowest, the highest index goes first
        lowest = np.flatnonzero(t == t.min())
        tie = tie or len(lowest) > 1
        alive[lowest[-1]] = False


def irv_rounds(p: Profile) -> list[dict]:
    """Round-by-round IRV tallies, for display: [{tallies: {cand: votes}, exhausted, eliminated}]."""
    alive = np.ones(p.m, dtype=bool)
    R = p.rank_matrix()
    out = []
    while True:
        Ra = np.where(alive[None, :], R, p.m + 1)
        top = Ra.argmin(1)
        active = Ra.min(1) < p.m
        tallies = np.bincount(top[active], weights=p.counts[active], minlength=p.m)
        total = tallies[alive].sum()
        best = int(np.argmax(np.where(alive, tallies, -1)))
        row = {"tallies": {int(c): int(tallies[c]) for c in np.flatnonzero(alive)},
               "exhausted": int(p.n - total), "eliminated": None, "winner": None}
        if alive.sum() <= 1 or tallies[best] * 2 > total:
            row["winner"] = best
            out.append(row)
            return out
        t = np.where(alive, tallies, np.inf)
        lowest = np.flatnonzero(t == t.min())
        row["eliminated"] = int(lowest[-1])
        alive[lowest[-1]] = False
        out.append(row)


def irv(p: Profile, report_ties: bool = False):
    """IRV winner. With report_ties=True, returns (winner, had_elimination_tie)."""
    w, tie, _, _ = _irv_run(p)
    return (w, tie) if report_ties else w


def irv_final_round(p: Profile) -> dict:
    """Head-to-head IRV final (run to two candidates): margin as a share of all voters, and the
    share of ballots exhausted by then."""
    w, _, tallies, alive = _irv_run(p, stop_at_majority=False)
    a, b = sorted(tallies[alive], reverse=True)[:2] if alive.sum() >= 2 else (tallies[w], 0)
    return {"irv_final_margin": float((a - b) / p.n),
            "irv_exhausted": float(1 - tallies[alive].sum() / p.n)}


def closeness(p: Profile, M: np.ndarray | None = None) -> dict:
    """How close the election is, for each rule's natural notion of margin (shares of voters)."""
    M = p.margins() if M is None else M
    fc = np.sort(p.first_choice_counts())[::-1]
    bs = np.sort(borda_scores(p))[::-1]
    cw = condorcet_winner(M)
    out = {
        "plurality_margin": float((fc[0] - fc[1]) / p.n),
        # Borda gap in units of "voters swapping the top two", i.e. points / n
        "borda_margin": float((bs[0] - bs[1]) / p.n),
        # Smallest pairwise win of the Condorcet winner (NaN if there is none)
        "cw_margin": float(min(M[cw, b] for b in range(p.m) if b != cw) / p.n)
        if cw is not None else float("nan"),
    }
    out.update(irv_final_round(p))
    return out


RULES = {
    "plurality": lambda p, M: _argmax_set(plurality_scores(p))[0],
    "irv": lambda p, M: irv(p),
    "borda": lambda p, M: _argmax_set(borda_scores(p))[0],
    "copeland": lambda p, M: _argmax_set(copeland_scores(p, M))[0],
    "schulze": lambda p, M: schulze_set(p, M)[0],
}


def condorcet_winner(M: np.ndarray) -> int | None:
    m = M.shape[0]
    for a in range(m):
        if all(M[a, b] > 0 for b in range(m) if b != a):
            return a
    return None


def smith_set(M: np.ndarray) -> list[int]:
    """Smith set: smallest nonempty set whose members all strictly beat every non-member.

    It is always a prefix of the Copeland (wins - losses) ordering: a member's score is at least
    |rest| - |S| + 1 and a non-member's is at most |rest| - |S| - 1.
    """
    m = M.shape[0]
    score = (M > 0).sum(1) - (M < 0).sum(1)
    order = list(np.argsort(-score, kind="stable"))
    for k in range(1, m + 1):
        S, rest = order[:k], order[k:]
        if all(M[a, b] > 0 for a in S for b in rest):
            return sorted(int(x) for x in S)
    return list(range(m))


def all_winners(p: Profile) -> dict[str, int]:
    M = p.margins()
    return {name: f(p, M) for name, f in RULES.items()}


def condorcet_summary(p: Profile) -> dict:
    M = p.margins()
    cw = condorcet_winner(M)
    smith = smith_set(M)
    return {
        "condorcet_winner": cw,
        "smith_size": len(smith),
        # a top cycle: no Condorcet winner and the Smith set has >= 3 members
        "top_cycle": cw is None and len(smith) >= 3,
    }
