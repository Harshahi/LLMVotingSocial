# Calibration of LLM Voters and Its Effect on Social Choice Outcomes

Do LLM "voters" reproduce how real people rank candidates, and does it matter for who wins? This
repository has the code, data, results, paper and an interactive app for the project.

- **Paper:** [paper/main.pdf](paper/main.pdf)
- **Plain-language report:** [LLM_REPORT.md](LLM_REPORT.md) and [resultsdraft.md](resultsdraft.md)

## Quick start (run the app)

You need git and an internet connection. Everything else is installed automatically.

```bash
git clone https://github.com/Harshahi/LLMVotingSocial.git && cd LLMVotingSocial
./run.sh
```

`run.sh` installs [uv](https://docs.astral.sh/uv/) if you don't have it, creates the virtual
environment with all dependencies (`uv sync`), and opens the app in your browser at
http://localhost:8501. To use another port: `PORT=8502 ./run.sh`.

If you already have uv, the same thing is two commands:

```bash
uv sync
uv run streamlit run app.py
```

The app works out of the box with the data and results in this repository. It does not need any
API keys or model downloads.

## What is included

| Folder | Contents |
|---|---|
| `data/preflib/` | 33 U.S. ranked-choice elections from PrefLib (2006 to 2012) |
| `data/cvr/*.pkl` | Processed ballots for the NYC 2021/2025 Mayor and Comptroller primaries and four Alaska races, with each ballot's district |
| `data/cvr/acs_*.json`, `data/census/` | District demographics (American Community Survey 2020 to 2024) and 2010 Census city figures |
| `data/anes/` | ANES 2020 survey (feeling thermometers and demographics) |
| `results/` | All LLM ballots (local models and Claude), analysis tables and figures |
| `paper/` | LaTeX source, tables, figures, bibliography and PDF |
| `src/llmvote/` | Voting rules, data loaders, distortions, LLM runners and analyses |
| `app.py` | Interactive Streamlit app |

Not included because of size: local model weights (about 23 GB) and the raw NYC/Alaska downloads
(over 100 MB per file). The raw downloads can be rebuilt with `scripts/download_data.sh`; they are
not needed for the app or the analyses.

## Reproducing the analyses

```bash
uv run pytest                                              # tests (rules checked against pref_voting)
uv run python -m llmvote.experiments.q2_robustness         # Q2: distortions of real ballots (~4 min)
uv run python -m llmvote.experiments.q2_margins            # Q2: robustness vs. election margin
uv run python -m llmvote.experiments.q1_calibration        # Q1/Q3: LLM vs. real electorates
uv run python -m llmvote.experiments.q4_strategic --analyze
uv run python -m llmvote.experiments.q5_anes --analyze     # ANES twins by group
uv run python -m llmvote.experiments.q6_personas           # who the models imagine
uv run python -m llmvote.experiments.q7_districts --analyze  # NYC districts: truncation vs. education
uv run python paper/make_tables.py                         # rebuild the paper's tables and figures
cd paper && tectonic main.tex                              # rebuild the PDF
```

## Collecting new LLM ballots (optional)

Collecting new ballots needs either a local model (Apple Silicon Mac, via MLX) or an API key. The
existing ballots are already in `results/`, so this step is only needed for new experiments.

```bash
# local model (Mac): download e.g. mlx-community/Llama-3.2-3B-Instruct-4bit into data/models/, then
uv run python -m llmvote.experiments.q1_llm_ballots --backend mlx \
    --local-model data/models/Llama-3.2-3B-Instruct-4bit --models llama-3.2-3b \
    --think off --persona self --n 50 --batch 16
# made-up candidate names control: add --anonymize and use a new --models name, e.g. llama-3.2-3b-anon
# NYC voters with district demographics
uv run python -m llmvote.experiments.q7_districts --run --model llama-3.2-3b \
    --key nyc-2021-mayor.cvr --per-district 10 --batch 16
# strategic voting and ANES twins
uv run python -m llmvote.experiments.q4_strategic --model llama-3.2-3b --n 40
uv run python -m llmvote.experiments.q5_anes --model llama-3.2-3b --persona demo full --n 500
```

For Gemini, put the key in a `.env` file (`GEMINI_API_KEY=...`). `.env` is git-ignored.

## Code layout

- `src/llmvote/profile.py`: profiles of truncated rankings (RCV ballots) and pairwise margins
- `src/llmvote/rules.py`: plurality, IRV (with exhausted ballots), Borda, Copeland, Schulze, Condorcet winner
- `src/llmvote/preflib.py`, `src/llmvote/cvr.py`: loaders for PrefLib and NYC/Alaska ballots
- `src/llmvote/perturb.py`: LLM-like distortions of real ballots (stereotype, complete, noise, truncate)
- `src/llmvote/llm.py`: prompts and runners for Gemini, local MLX models and OpenAI-compatible servers
- `src/llmvote/metrics.py`: Kendall distance, single-peakedness, rank mean and spread
- `src/llmvote/experiments/`: one script per experiment; output goes to `results/`
