# LLM voters vs. real voters: results

## Key points (lead with these)

- **What we did:** we asked LLMs to vote as residents of real past ranked-choice elections, one ballot per request, and compared their electorates with the real ballots.
- **They never stop ranking:** the open models almost never cast a single-choice ballot (0–2%), while 17–29% of real voters do.
- **They vote as stereotypes:** asked for a random voter, LLMs return the same typical person again and again; 14 of 15 Inkling voters in Oakland picked the same candidate.
- **Matching the averages isn't enough:** Claude's electorates matched real first choices at 93–95% yet elected the wrong winner in Oakland and Burlington.
- **Close races are where it breaks:** Llama picked the right winner in about 7 of 10 races, and the misses were races decided by small margins.
- **Hypotheses:** H1 (stereotyped voters) is supported, H2 (rules agree more) is half right, and H3 (reasoning models differ) is not supported in this small test.
- **Caveats:** samples are small (50 ballots per race), candidates were given by name only, and some models remember these races.
- **Bottom line:** LLM-simulated electorates can look right on average and still elect the wrong person, exactly in the close races where an election simulation matters most.

---

## 1. What we did

- **The setup:** an LLM is told it is a voter in a real past election and fills in a ranked ballot. Each ballot is a separate request. The fake electorate is then compared with the real ballots from that race.
- **What the LLM sees:** only the race name, the candidate names in random order, and the rule "you may rank as many or as few candidates as you like." There is **no party or position information**, so the model relies on whatever it knows about the names.
- **Personas:** usually the LLM first invents a random voter (an "invented persona") and votes as that person. The Claude runs used detailed personas: age, neighborhood, party, income, education, ideology and more.
- **The models:**
  - Small chat models running on a laptop: **Llama 3.2 3B** (Meta) and **Gemma 2 2B** (Google)
  - A reasoning model: **Inkling 2 Mini** (Thinking Machines Lab), also running locally
  - **Claude**, run blind (separate agents that never saw the real results), with detailed personas
- **The real elections:** San Francisco Mayor 2011, Oakland Mayor 2010 and Burlington Mayor 2009 for all models, plus 21 close or mayoral races for Llama. All are from PrefLib, with every real ballot.

## 2. Finding 1: LLM voters never stop ranking

| Race | Real single-choice ballots | Llama | Gemma | Inkling | Claude |
| --- | --- | --- | --- | --- | --- |
| San Francisco 2011 | 29% | 2% | 0% | 0% | 16% |
| Oakland 2010 | 17% | 0% | — | 0% | 24% |
| Burlington 2009 | 18% | 0% | — | 0% | 18% |

Real voters often rank only one candidate; the open models almost never do. This matters because our no-LLM experiments showed that making every voter rank fully changes 8–15% of winners, even when the extra rankings are realistic.

## 3. Finding 2: LLM voters are stereotypes

- **Inkling, Oakland 2010:** 14 of 15 voters put Jean Quan first, and none ranked Don Perata at all, though he led the real first-choice count with 34%.
- **Qwen 2.5 3B (test ballots):** every "random Oakland voter" was a 45-year-old software engineer.
- **Gemini Flash-Lite, San Francisco 2011:** 4 of 4 "random voters" were the same 30-something progressive software engineer in the Mission District, casting the same ballot.

Ask an LLM for a random voter and you get the stereotypical one, over and over.

## 4. Finding 3 (headline): matching the averages isn't enough

| Race | Real winner | Claude's first-choice match | Claude's winner |
| --- | --- | --- | --- |
| Oakland 2010 | Jean Quan | 95% | Don Perata |
| Burlington 2009 | Bob Kiss | 93% | Kurt Wright |
| San Francisco 2011 | Ed Lee | 87% | Ed Lee |

Claude's fake electorates match real first choices almost perfectly, yet elect the wrong person in Oakland and Burlington. Those races were decided by second and third choices transferring under instant runoff, and that is exactly what the LLM gets wrong. San Francisco was not close, so it gets that one right.

## 5. Finding 4: close races are where it breaks

- **Llama across 21 races:** the right instant-runoff winner in about **7 of 10**.
- **Best simulated:** Aspen Mayor 2009, San Francisco Mayor 2011, Pierce County Executive 2008.
- **Worst simulated:** Oakland Mayor 2010 (it elects Rebecca Kaplan, who was third) and San Francisco District 2, 2010 (decided by 1.1%).

This matches the no-LLM result: winners only flip in races decided by under about 10% of voters.

## 6. The hypotheses

- **H1, LLM voters are stereotyped and low-variance:** supported (findings 1 and 2).
- **H2, voting rules agree more and cycles are rarer:** half right.
  - Rules all agree on **86%** of LLM electorates vs. **57%** with real voters in the same elections, because LLM voters crowd onto one candidate.
  - They often agree on the wrong winner: LLM electorates elect the real winner only **61%** of the time.
  - LLM electorates produced head-to-head cycles in **4%** of cases; the real elections had none.
  - In the no-LLM distortion experiments, stereotyping made rules agree *less* (76% down to 45%).
- **H3, reasoning models behave differently:** not supported here. Inkling, the reasoning model, was not better than Llama, a small chat model; in these three races it was worse. With 15 Inkling ballots per race this is only suggestive.

## 7. Caveats

- **Small samples:** 50 LLM ballots per race (15 for Inkling), so one ballot is about 2% of an electorate.
- **No candidate information:** a fairer test would give each candidate's party and positions.
- **Memorization:** Claude and Inkling partly remember these races. Llama does not: it said "Jean Estes" won Oakland in 2010, a made-up name.
- **No demographics:** we compare whole electorates, not groups of voters, because real ballots don't record who cast them.

## 8. Closing line

> LLM-simulated electorates can look right on average and still elect the wrong person, exactly in the close races where an election simulation matters most.

**Live demo:** the app's "LLM votes vs. real votes" page, Oakland 2010, compared by first choice. The real Perata bar next to the LLMs' near-zero Perata makes the point in seconds.
