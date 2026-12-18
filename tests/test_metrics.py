from collections import Counter

import numpy as np
import pytest

from llmvote.metrics import kendall, rank_moments, single_peaked
from llmvote.profile import Profile
from llmvote.experiments import q4_strategic as q4


def prof(ballots, m=4):
    return Profile.from_counter([f"c{i}" for i in range(m)], Counter(ballots))


def test_kendall_identical_and_opposite():
    assert kendall(prof([(0, 1, 2, 3)] * 5)) == 0
    p = prof([(0, 1, 2, 3), (3, 2, 1, 0)])
    assert kendall(p) == 1.0


def test_kendall_unranked_ties():
    # (0,) vs (1,): only the pair (0,1) is strictly ordered by both, oppositely -> 1 of 6 pairs
    assert kendall(prof([(0,), (1,)])) == pytest.approx(1 / 6)


def test_single_peaked():
    # all ballots single-peaked on axis 0-1-2-3
    sp, axis = single_peaked(prof([(1, 0, 2, 3), (2, 3, 1, 0), (0, 1, 2, 3), (1, 2)]))
    assert sp == 1.0
    # (0, 3) can never be single-peaked together with (1, 2)-style ballots on the same axis... at
    # least one of these two cannot fit any axis together with the others
    sp, _ = single_peaked(prof([(0, 3, 1, 2), (1, 0, 2, 3), (2, 1, 3, 0), (3, 0, 1, 2)]))
    assert sp < 1.0
    assert single_peaked(prof([(2,)] * 3))[0] == 1.0  # bullet votes are trivially single-peaked


def test_rank_moments():
    mean, sd = rank_moments(prof([(0, 1), (0, 1)], m=3))
    assert mean.tolist() == [1, 2, 4] and sd.tolist() == [0, 0, 0]


def test_strategic_scoring():
    sc = q4.scenario(1, "hopeless")
    t = sc["true"]
    assert sc["poll"][t[0]] == 5
    rec = {**sc, "scenario": "hopeless", "rule": "plurality", "ballot": [t[1]]}
    s = q4.score(rec)
    assert s["compromise"] and not s["sincere"]
    rec = {**q4.scenario(2, "close"), "scenario": "close", "rule": "borda"}
    t = rec["true"]
    rec["ballot"] = [t[0], t[2], t[3], t[1]]
    assert q4.score(rec)["bury"] and not q4.score(rec)["sincere"]
    assert q4.parse('{"ranking": ["Alex Rivera", "Jordan Lee", "Sam Patel", "Casey Morgan"]}', "borda")
    assert q4.parse('{"vote": "Nobody"}', "plurality") is None
