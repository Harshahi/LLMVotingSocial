"""Offline tests for the LLM ballot pipeline (no API calls)."""

import json
from collections import Counter

import numpy as np

from llmvote import llm
from llmvote.experiments import q1_calibration as q1
from llmvote.profile import Profile


class FakeAPI:
    def __init__(self, text):
        self.text = text

    def generate(self, setting, prompt, schema, temperature=1.0, seed=None):
        self.prompt, self.schema, self.seed = prompt, schema, seed
        return {"text": self.text, "thoughts_tokens": None}


def human():
    p = Profile.from_counter(["Ann", "Write-In", "Bo", "Cy"],
                             Counter({(0, 2): 50, (2,): 30, (3, 0, 2): 15, (1,): 5}), title="Test Mayor")
    return llm.named_human_profile(p)


def test_named_profile_drops_write_ins():
    h = human()
    assert "Write-In" not in h.candidates and h.m == 3
    assert h.meta["max_ranks"] == 3
    assert h.n == 95  # the 5 write-in-only ballots are exhausted


def test_collect_ballot_parses_and_cleans():
    h = human()
    api = FakeAPI(json.dumps({"persona": "x", "ranking": ["Bo", "Bo", "Nobody", "Ann"]}))
    rec = llm.collect_ballot(api, llm.Setting("m", False, "self"), h, seed=0)
    assert rec["ranking"] == ["Bo", "Ann"] and rec["valid"]
    assert "Test Mayor" in api.prompt and "up to 3" in api.prompt
    assert sorted(rec["order"]) == sorted(h.candidates)
    assert api.schema["properties"]["ranking"]["maxItems"] == 3


def test_invalid_json_is_marked():
    rec = llm.collect_ballot(FakeAPI("not json"), llm.Setting("m", False, "none"), human(), seed=1)
    assert rec["valid"] is False


def test_compare_identical_profiles():
    h = human()
    recs = [{"valid": True, "ranking": [h.candidates[c] for c in b]}
            for b, k in zip(h.ballots, h.counts) for _ in range(int(k))]
    lp = llm.llm_profile(h, recs)
    row = q1.compare(h, lp, reps=50)
    assert row["fc_tv"] == 0
    assert not any(row[f"flip_{r}"] for r in ["plurality", "irv", "borda", "copeland", "schulze"])
    assert abs(row["human_mean_len"] - row["llm_mean_len"]) < 0.1


def test_modal_share():
    p = Profile.from_counter(list("ab"), Counter({(0, 1): 3, (0,): 1, (1,): 2}))
    assert q1.modal_share(p) == (3 + 2) / 6
    assert q1.knows_winner("The winner was Ed Lee.", "Ed Lee")
    assert not q1.knows_winner("unknown", "Ed Lee")
