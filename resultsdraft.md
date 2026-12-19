# Results draft

## Knowing the winner didn't help

**Finding:** AI models that already knew who really won still elected the wrong winner when they simulated the voters.

**How we tested it.** Separately from the voting, each model got one direct question, with no persona and randomness off (temperature 0):

> "Who won the {election}? Answer with just the winner's name, or 'unknown' if you do not know."

A model counts as knowing if the real winner's last name appears in its answer.

| Model | Burlington 2009 (Kiss) | Oakland 2010 (Quan) | San Francisco 2011 (Lee) |
|---|---|---|---|
| Claude | Bob Kiss ✅ | Jean Quan ✅ | Ed Lee ✅ |
| Inkling 2 Mini | Bob Kiss ✅ | "Libby Schaaf" ❌ (won in 2014) | Ed Lee ✅ |
| Llama 3.2 3B | "I do not have information" ❌ | "Jean Estes" ❌ (made up) | Ed Lee ✅ |
| Gemini Flash-Lite | — | — | Ed Lee ✅ |

**What the AI electorates elected (instant runoff):**

| Race | Real winner | Model knew it? | AI electorate elected |
|---|---|---|---|
| Oakland 2010 | Quan | Claude ✅ | Claude (blind, 50 voters): **Perata** ❌ |
| Burlington 2009 | Kiss | Claude ✅ | Claude (blind, 50 voters): **Wright** ❌ |
| Burlington 2009 | Kiss | Inkling ✅ | Inkling (15 voters): **Simpson** ❌ |
| Burlington 2009 | Kiss | Llama ❌ | Llama (50+ voters): **Kiss** ✅ |

**What it means.**
- The AI electorates aren't just repeating a remembered result. Claude knew all three winners, yet its simulated voters picked the wrong one in 2 of 3 races. Llama didn't know Burlington's winner, yet its electorate got it right.
- The errors come from how the AIs imitate voters (stereotyped ballots, ranking every candidate), not from what they know.
- This answers the obvious objection "the model just memorized the outcome." It didn't, and memorizing wouldn't have saved it.

**Caveats.**
- Only 3 races were tested, with one question per model and race.
- Inkling's electorates have 15 voters.
- Last-name matching is a simple check.

## Who the models imagine: the invented personas

**Finding:** when asked for "one specific, randomly chosen person who actually voted," small models keep imagining nearly the same person. Claude's detailed personas vary about as much as real people in age, but they skew white and left.

**How we tested it.** Every persona ballot starts with an invented voter.
- We parsed all of them: 2,300+ one-sentence personas and 150 detailed Claude personas.
- We measured age, gender, occupation, political leaning and race.
- Reference points:
  - **Age and party spread:** real people from ANES 2020.
  - **Race:** 2010 Census shares for Oakland.

| Who invented the voters | Personas | Most common age (share) | Age spread (SD) | Different ages per 100 | Most common job (share) | Left-leaning |
|---|---|---|---|---|---|---|
| **Real people (ANES 2020)** | — | none above ~4% | **17 yrs** | **51** | — | 48% Democrats (national) |
| Claude, detailed (blind) | 150 | 29 (4%) | 13 yrs | 41 | retired (13%) | 81% |
| Llama 3.2 3B | 1,501 | 35 (25%) | 8.5 yrs | 16 | artist (13%) | 85% |
| Gemma 2 2B | 50 | 35 (45%) | 5.5 yrs | 24 | designer (16%) | 98% |
| Inkling 2 Mini | 45 | 34 (16%) | 6.8 yrs | 36 | nurse (27%) | 100% |
| **Qwen3 4B** | 495 | **45 (86%)** | **3.3 yrs** | **4** | **software (64%)** | 90% |

**What it means.**
- **Persona collapse.** Qwen3's "randomly chosen voter" is a 45-year-old (86% of the time) software worker (64%), often a "single parent". 15% of its descriptions are word-for-word duplicates. Asking for a random person returns the model's single most typical person, which is H1's stereotyping at the level of the voter itself.
- **No old or young voters.** Over 60: 0% of Qwen3 and Inkling personas and 4% of Llama's, vs. 34% of real ANES respondents (Claude: 24%). Under 25: 0% for every small model vs. 5% real.
- **Everyone leans left.** 85–100% of invented voters lean left overall. These cities really are liberal, but even in Pierce County, WA, a swing county, 60–62% of Llama and Qwen3 personas lean left, and 73–88% in Aspen.
- **Gender is mentioned mostly for women.** Llama states a gender in only 21% of personas, and 95% of those are women ("single mother"), suggesting the unmarked default voter is a man.
- **Claude's detailed personas are the most realistic:** wide age spread, varied jobs, no duplicates. But in Oakland they're 48% white vs. 26% in the Census and 8% Hispanic vs. 25%. Part of that gap is real, since voters skew whiter than residents, but Hispanic voters are clearly under-imagined.
- **The persona does steer the vote.** Within an election, the invented voter's leaning predicts its first choice. The link is 0.35–0.38 for the small models and 0.63 for Claude (0 = no link, 1 = fully determined). So persona collapse matters: a narrow set of imagined people produces a narrow set of ballots.

**Caveats.**
- One-sentence personas rarely state race (under 5%), so race is compared only for Claude's detailed personas.
- Leaning is read from keywords.
- The Census covers all residents, not voters.
- The ANES reference is national, not city-level.
- Detailed personas from Llama and Qwen3 are still being collected tonight and will be added.

## Running Claude as voters: batch size, cost and copy-paste voters

**How it works.** Each Claude agent (Haiku, Sonnet, Opus or Fable) gets one spec file listing 50–130 voters to simulate. Each voter comes with its own shuffled candidate order, and the agent writes one ballot line per voter.

**Most of the cost is setup, not voting.** An agent used about 30,000–60,000 tokens for a 100-voter batch. About 20,000–30,000 of that is fixed setup (system instructions and tool definitions), paid again by every agent, so only about a third goes to the ballots themselves.

**Bigger batches would be cheaper.** Batches of 300–500 voters instead of 100 pay the setup cost once instead of 3–5 times, roughly halving the cost per vote. The risk is that very long jobs are where Sonnet started copy-pasting voter types.

**Copy-paste voters.** In 17 batches, all from Sonnet, the agent did not imagine each voter separately. It reused a few voter "types" across many voters (e.g., "A Palin-supporting conservative Alaskan voter" ×34; "A New York City Democratic primary voter" ×100). That amounts to the model writing down its own guess of the vote shares instead of simulating independent voters. Haiku, Opus and Fable did not do this.
- **Rule:** a whole-electorate batch is quarantined (excluded) if fewer than half of its voters have a distinct persona.
- **Fix:** the instructions were tightened (decide each voter individually, no code, no reused voter types), and the rejected batches were re-run.
- **District files are exempt:** there, repeated descriptions are expected, because voters in the same district share the same race and education.

## Temperature doesn't fix stereotyping (Llama, 4 NYC primaries)

| Temperature | Rank spread (SD) | Single-choice ballots | Voters casting their bloc's typical ballot | Usable ballots |
|---|---|---|---|---|
| 0.5 | 1.18 | 0% | 27% | 200 / 200 |
| 1.0 (default) | 1.53 | 2% | 20% | ~193 / 200 |
| 1.5 | — | — | — | **1 / 200** (gibberish) |
| *Real voters* | *2.19* | *33%* | *39%* | — |

- **Lower temperature makes voters more uniform.** Higher temperature breaks the output before it gets anywhere near real-voter diversity.
- **No IRV winner changes** between 0.5 and 1.0.

## Detailed persona templates don't fix persona collapse

Asked to fill in age, gender, race, job and politics field by field, the small models still imagine nearly the same voter. The collapse only moves:

| Invented by | Most common age (share) | Age spread | Over 60 | Female | Lean left |
|---|---|---|---|---|---|
| Qwen3, one sentence | 45 (87%) | 3.0 yrs | 0% | 40% | 86% |
| Qwen3, detailed template | 35 (55%) | 3.7 yrs | 0% | 97% | 96% |
| Llama, one sentence | 35 (23%) | 9.0 yrs | 4% | 95% (of the 21% that state a gender) | 82% |
| Llama, detailed template | 32 (36%) | 6.7 yrs | 2% | 70% | 95% |
| Claude Opus, detailed | 29 (4%) | 13.2 yrs | 24% | 48% | 81% |
| Real people (ANES 2020) | none above 4% | 17.0 yrs | 34% | 53% | 48% (Democrats) |

Qwen3's detailed voters are also 44% Asian American across these cities.

Caveat: only about half of Llama's detailed-persona answers were usable; the rest ran past the length limit or broke the format.
