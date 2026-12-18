"""Cross-check our numpy rules against pref_voting on random truncated profiles."""

import warnings
from collections import Counter

import numpy as np
import pytest

warnings.filterwarnings("ignore", category=SyntaxWarning)
from pref_voting.profiles_with_ties import ProfileWithTies  # noqa: E402
import pref_voting.voting_methods as vm  # noqa: E402

from llmvote import perturb, rules  # noqa: E402
from llmvote.profile import Profile  # noqa: E402


def random_profile(rng, m, n_types, max_count=20):
    c = Counter()
    for _ in range(n_types):
        L = rng.integers(1, m + 1)
        c[tuple(int(x) for x in rng.permutation(m)[:L])] += int(rng.integers(1, max_count))
    return Profile.from_counter([f"c{i}" for i in range(m)], c)


def to_pv(p: Profile) -> ProfileWithTies:
    rankings = [{c: i + 1 for i, c in enumerate(b)} for b in p.ballots]
    pv = ProfileWithTies(rankings, [int(k) for k in p.counts], candidates=list(range(p.m)))
    pv.use_extended_strict_preference()
    return pv


PV = {
    "plurality": vm.plurality,
    "irv": vm.instant_runoff_for_truncated_linear_orders,
    "copeland": vm.copeland,
    "schulze": vm.beat_path,
}


@pytest.mark.parametrize("seed", range(300))
def test_rules_match_pref_voting(seed):
    rng = np.random.default_rng(seed)
    p = random_profile(rng, m=int(rng.integers(3, 7)), n_types=int(rng.integers(5, 30)))
    pv = to_pv(p)
    M = p.margins()
    for a in range(p.m):
        for b in range(p.m):
            assert M[a, b] == pv.margin(a, b)
    assert rules.condorcet_winner(M) == pv.condorcet_winner()
    assert rules.smith_set(M) == sorted(vm.smith_set(pv))
    ours = rules.all_winners(p)
    for name, f in PV.items():
        theirs = f(pv)
        if name == "irv" and rules.irv(p, report_ties=True)[1]:
            continue  # pref_voting eliminates tied candidates simultaneously; we go one at a time
        assert ours[name] in theirs, (name, ours[name], theirs)
    assert sorted(rules.schulze_set(p)) == sorted(vm.beat_path(pv))


def test_borda_truncated_by_hand():
    # m = 3: ranks get 2, 1, 0 points and unranked candidates get 0.
    p = Profile.from_counter(["a", "b", "c"], Counter({(0, 1): 2, (2,): 3}))
    assert list(rules.borda_scores(p)) == [4, 2, 6]


def test_irv_exhaustion():
    # a:4, b:3, c:2 (c->b), d:2 (exhaust). c and d tie low; d (higher index) is eliminated first,
    # then c, whose votes go to b: b = 5 of 9 continuing ballots, a majority.
    p = Profile.from_counter(
        list("abcd"), Counter({(0,): 4, (1,): 3, (2, 1): 2, (3,): 2})
    )
    assert rules.irv(p) == 1


def test_perturbations_preserve_voter_count():
    rng = np.random.default_rng(0)
    p = random_profile(rng, 5, 20)
    assert perturb.homogenize(p, 0.5, rng).n == p.n
    assert perturb.noise(p, 0.5, rng).n == p.n
    assert perturb.truncate(p, 1).n == p.n
    assert perturb.homogenize(p, 0.0, rng).to_counter() == p.to_counter()
    h1 = perturb.homogenize(p, 1.0, rng)
    assert len(h1.ballots) == len(set(b[0] for b in p.ballots))


def test_complete():
    rng = np.random.default_rng(0)
    p = random_profile(rng, 5, 30)
    full = perturb.complete(p, 1.0, rng)
    assert full.n == p.n
    assert all(len(b) == p.m for b in full.ballots)
    # every completed ballot extends an original one, so first choices are unchanged
    assert list(full.first_choice_counts()) == list(p.first_choice_counts())
    assert perturb.complete(p, 0.0, rng).to_counter() == p.to_counter()
    d3 = perturb.complete(p, 1.0, rng, depth=3)
    assert min(len(b) for b in d3.ballots) >= 3


def test_complete_uses_prefix_donors():
    # 100 voters rank (0, 1, 2); 10 bullet-vote for 0. Completion of the bullet voters should
    # follow the donors and give (0, 1, 2), not a random order.
    p = Profile.from_counter(list("abc"), Counter({(0, 1, 2): 100, (0,): 10}))
    q = perturb.complete(p, 1.0, np.random.default_rng(0))
    assert q.to_counter() == Counter({(0, 1, 2): 110})


def test_irv_final_round_and_closeness():
    p = Profile.from_counter(list("abc"), Counter({(0,): 40, (1, 0): 35, (2,): 25}))
    # c eliminated (exhausts); final a 40 vs b 35 of 100 voters; 25% exhausted
    fr = rules.irv_final_round(p)
    assert fr["irv_final_margin"] == pytest.approx(0.05)
    assert fr["irv_exhausted"] == pytest.approx(0.25)
    c = rules.closeness(p)
    assert c["plurality_margin"] == pytest.approx(0.05)
