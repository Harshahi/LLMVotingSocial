"""Anonymous profiles of truncated strict rankings (RCV ballots).

A ballot is a tuple of candidate indices, most preferred first. Candidates not on the ballot are
unranked (the ballot is truncated). A Profile stores unique ballots with their counts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Profile:
    candidates: list[str]
    ballots: list[tuple[int, ...]]
    counts: np.ndarray  # int, same length as ballots
    title: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.counts = np.asarray(self.counts, dtype=np.int64)
        assert len(self.ballots) == len(self.counts)

    @property
    def m(self) -> int:
        return len(self.candidates)

    @property
    def n(self) -> int:
        return int(self.counts.sum())

    @classmethod
    def from_counter(cls, candidates, counter: Counter, **kw) -> "Profile":
        items = [(b, c) for b, c in counter.items() if len(b) > 0 and c > 0]
        ballots = [b for b, _ in items]
        counts = np.array([c for _, c in items], dtype=np.int64)
        return cls(list(candidates), ballots, counts, **kw)

    def to_counter(self) -> Counter:
        c: Counter = Counter()
        for b, k in zip(self.ballots, self.counts):
            if k > 0 and len(b) > 0:
                c[b] += int(k)
        return c

    def restrict(self, keep: list[int]) -> "Profile":
        """Keep only candidates in `keep` (in that order); drop others from every ballot.

        Ballots that become empty are removed (they would be exhausted immediately).
        """
        idx = {c: i for i, c in enumerate(keep)}
        out: Counter = Counter()
        for b, k in zip(self.ballots, self.counts):
            nb = tuple(idx[c] for c in b if c in idx)
            if nb:
                out[nb] += int(k)
        return Profile.from_counter(
            [self.candidates[c] for c in keep], out, title=self.title, meta=dict(self.meta)
        )

    def top_k(self, k: int) -> "Profile":
        """Restrict to the k candidates with the most first-choice votes."""
        fc = self.first_choice_counts()
        keep = [int(c) for c in np.argsort(-fc, kind="stable")[:k]]
        return self.restrict(keep)

    # ---- basic statistics -------------------------------------------------------------------

    def first_choice_counts(self) -> np.ndarray:
        fc = np.zeros(self.m, dtype=np.int64)
        for b, k in zip(self.ballots, self.counts):
            fc[b[0]] += k
        return fc

    def lengths(self) -> np.ndarray:
        return np.array([len(b) for b in self.ballots], dtype=np.int64)

    def rank_matrix(self) -> np.ndarray:
        """(num_unique_ballots, m) array of positions; unranked = m (i.e. below everything)."""
        R = np.full((len(self.ballots), self.m), self.m, dtype=np.int64)
        for i, b in enumerate(self.ballots):
            R[i, list(b)] = np.arange(len(b))
        return R

    def pairwise(self) -> np.ndarray:
        """P[a, b] = number of voters who strictly prefer a to b.

        A ranked candidate beats an unranked one; two unranked candidates are incomparable.
        """
        R = self.rank_matrix()
        # prefer[i, a, b] = R[i, a] < R[i, b]; unranked-vs-unranked are equal so not counted.
        prefer = R[:, :, None] < R[:, None, :]
        return np.einsum("i,iab->ab", self.counts, prefer.astype(np.int64))

    def margins(self) -> np.ndarray:
        P = self.pairwise()
        return P - P.T
