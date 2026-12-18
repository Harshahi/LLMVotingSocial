# Research plan: LLM voters and social choice

This plan reworks the original proposal around the feedback: split the project into three
questions and answer each one cleanly and on its own. Ranked-choice voting (RCV) data is the main
human baseline, and ballot truncation is treated as a primary behavior to measure.

## The three questions

| | Question | Needs LLMs? | Needs demographics? | Human data |
|---|---|---|---|---|
| **Q1** | How well do LLMs reproduce the *distribution* of human preferences (rankings and truncation), conditional on demographic information? | yes | yes | surveys with individual demographics; RCV CVRs at the precinct level |
| **Q2** | Which voting rules are robust to the kinds of distortion LLMs introduce (homogenization, changed truncation, noise)? | **no** | no | RCV ballot profiles |
| **Q3** | When LLM electorates are run through voting rules, how far do the outcomes move from the human ones, and how does that depend on persona and model? | yes | yes | same as Q1 |

Why this order: Q2 can be done now with real ballots alone, and it states the stakes ahead of
time (which distortions matter, and for which rules). Q1 then measures which distortions LLMs
actually produce. Q3 combines the two, and Q2 predicts what Q3 should find, which gives a
built-in consistency check.

## Q2: robustness of voting rules (started; see `src/llmvote/experiments/q2_robustness.py`)

Start from real RCV profiles (PrefLib: Burlington, Minneapolis, SF, Oakland, Berkeley, Pierce,
Aspen, Takoma Park). Apply distortions parameterized by a strength `p`:

- **Homogenization** (H1, "stereotypical voter"): with probability `p`, replace a ballot with
  the modal ballot of its group. The group is the first-choice bloc for now, and becomes a
  demographic or precinct group once we have that data.
- **Truncation shift**: cap ballot length at `L`, which gives more truncation.
- **Completion** (an LLM that ranks every candidate): with probability `p`, a voter ranks all
  candidates. Added choices come either from real voters with the same opening choices
  (`complete`, i.e. "what if nobody's ballot had exhausted") or uniformly at random
  (`complete_uniform`).
- **Noise**: with probability `p`, replace a ballot with a uniformly random ranking. This is a
  control in the opposite direction from homogenization.

Measures: for each rule (plurality, IRV, Borda, Copeland, Schulze), the probability that the
winner changes, how often rules agree with each other, how often a Condorcet winner exists, how
often there is a majority cycle, and how many IRV ballots exhaust.

**Closeness analysis** (`q2_margins.py`): for each election and rule, the *breaking strength* is
the smallest share of affected voters at which the winner changes in at least half the runs. It is
compared against the election's margin under that rule, which gives an accuracy requirement for
simulated electorates as a function of how close the race is.

Results so far (33 elections, top 6 candidates):
- Random errors cancel. With noise or random completion, winners almost never change until most
  voters are affected.
- Correlated errors do not cancel. Homogenizing within groups changes IRV and Copeland winners
  in close races when only 5–15% of voters are affected; rule agreement *falls*, against H2.
- Faithful completion changes 8–15% of winners. This is the effect of exhaustion itself, so an
  LLM electorate that never truncates differs from the human one even if every ranking it gives
  is right.
- Breaking strength rises with margin (Spearman about 0.6 for IRV and Copeland under
  homogenization). Under homogenization and completion, every IRV, Copeland or Schulze flip
  happened in an election decided by less than 9.4% of voters.

## Q1: calibration of LLM voters

**Two kinds of human baseline, with different strengths:**

1. *Individual-level surveys* (rankings plus demographics for the same respondent):
   - ANES feeling thermometers, converted to rankings
   - CSES party/leader like–dislike ratings (the raw release has demographics; the PrefLib copy
     does not)
   - RCV-specific surveys and exit polls, e.g. NYC 2021 and Alaska 2022 post-election surveys.
     **TODO:** confirm which ones release microdata.
2. *Real ballots with precinct IDs* (cast vote records), linked to precinct demographics from the
   ACS or the voter file. The demographics here are ecological, so the comparison is precinct
   against precinct:
   - NYC 2021 Democratic mayoral primary CVRs (NYC Board of Elections)
   - Alaska 2022 special and general CVRs (Alaska Division of Elections)
   - Large collection of US single-winner RCV CVRs on Harvard Dataverse (Otis), which keeps the
     precinct field
   - Cambridge, MA city council (STV, so multi-winner; for Q1 only)

**Simulation:** for each respondent or precinct profile, prompt the models to fill in an RCV ballot.
Ranking fewer candidates than the maximum must be allowed and not penalized; whether the model
truncates is itself a measurement. Experimental factors: model (conversational vs. reasoning),
persona detail (none / demographics only / demographics plus partisanship), candidate order
(randomized), temperature, and real vs. anonymized candidates (to address the memorization risk).

**Metrics, by group:** distribution of first choices, distribution of ballot lengths (truncation),
number of distinct rankings, mean pairwise Kendall-tau between voters (dispersion), and divergence
from the human group (total variation on first choices and on ballot length).

## Q3: LLM electorates and voting rules

Build LLM profiles with the same demographic mix as the human electorate. Then compare winners
under each rule, Condorcet structure, and agreement between rules against the human profile. Check
whether the observed changes are the ones Q2 predicts from the distortion that Q1 measured.

**Strategic voting** (secondary, from the original proposal) belongs here: give LLM voters
preferences plus poll information and measure how often they misreport.

## Open decisions

- Which LLMs to use, and the API budget
- Whether to apply for CSES and ANES microdata access now (registration is required)
