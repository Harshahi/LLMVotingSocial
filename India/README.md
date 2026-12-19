# LLM voters and the Uttar Pradesh assembly election

Follow-up to the main project (../): do LLM "voters" reproduce how real voters in Uttar Pradesh vote,
and does it matter for who wins seats under first-past-the-post?

## Plan
1. **Data**: candidate-level results for all 403 UP assembly constituencies (2017, 2022), joined to
   Census 2011 demographics (SC share, religion, literacy, urbanization).
2. **Constituency electorates**: LLM voters given each constituency's demographics vote; compare vote
   shares, winners and the statewide seat total with the real results.
3. **Group-level comparison**: if Lokniti-CSDS post-poll survey data is available, LLM "twins" of
   respondents (caste, religion, region, age, gender, education) as with ANES in the main project.
4. **FPTP robustness (Q2 analogue)**: distort real vote shares the way LLMs do (homogenize groups,
   remove tactical voting) and count how many seats flip.
5. **Controls**: made-up party names (parties matter more than candidates in India); English vs. Hindi
   prompts; a pre-registered forecast for the 2027 UP election, which is after the models' training data.

## Layout
- `data/raw/`: downloaded source files (not committed if large)
- `data/processed/`: cleaned tables
- `src/`: loaders and experiments
- `results/`: outputs

## Data sources and terms
- **Election results:** Trivedi Centre for Political Data (TCPD), Lok Dhaba, `Uttar_Pradesh_AE.csv.gz`
  (archive: github.com/tcpd/tcpd-ld-data-archive, data as of June 2023). Free for non-commercial use;
  cite as Agarwal et al., "TCPD Indian Elections Data v2", Trivedi Centre for Political Data, Ashoka
  University. Cross-check: Election Commission of India statistical reports ("Detailed Results",
  `data/raw/eci/`).
- **Constituency demographics:** SHRUG v2.2, Census 2011 Primary Census Abstract by assembly
  constituency (Development Data Lab). License CC BY-NC-SA 4.0; cite Asher, Lunt, Matsuura and
  Novosad (2021). Covers 350 of 403 UP constituencies (most large-city seats are missing).
- **District religion shares:** Census of India 2011 district table (widely used Kaggle mirror).
- **Survey microdata:** Lokniti-CSDS post-poll surveys require registration with the CSDS Data Unit
  (csds.in/data-unit-register-for-access-0); not yet requested.

## First results (real data, no LLM)
`uv run --project .. python src/up_data.py` builds `data/processed/up_{2017,2022}_constituencies.csv`
(one row per constituency: vote share by party and alliance, winner, margin, turnout, Census
demographics). Seat totals match the official results (2017: BJP 312, SP 47, BSP 19; 2022: BJP 255,
SP 111, Apna Dal 12, RLD 8, SBSP 6, Nishad 6).

- BSP vote share rises with a constituency's SC population share (correlation +0.32 in 2017, +0.28
  in 2022), the clearest demographic pattern in these data.
- Many seats are close: in 2022, 131 of 403 seats were won by less than 5 points and 50 by less than
  2 points. Hence, small systematic errors in simulated vote shares could change many seats.
