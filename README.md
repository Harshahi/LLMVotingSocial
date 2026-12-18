# llmvote: calibration of LLM voters and its effect on social choice outcomes

See [PLAN.md](PLAN.md) for the research plan: three separate questions, with RCV data as the
main human baseline.

```
uv sync
uv run pytest                                          # rules cross-checked against pref_voting
uv run python -m llmvote.experiments.q2_robustness     # Q2: rule robustness on real RCV ballots (~4 min)
uv run python -m llmvote.experiments.q2_margins        # Q2b: breaking strength vs. election margin
uv run python -m llmvote.experiments.q1_llm_ballots    # Q1: Gemini fills in ballots (needs a key in .env; resumes)
uv run python -m llmvote.experiments.q1_calibration    # Q1/Q3: compare LLM ballots with real ones
uv run streamlit run app.py                            # interactive app (run the experiments first)
```

The Gemini key goes in `.env`, either as `GEMINI_API_KEY=...` or as the bare key. `.env` is git-ignored.

Layout:

- `src/llmvote/profile.py`: profiles of truncated rankings (RCV ballots) and pairwise margins
- `src/llmvote/rules.py`: plurality, IRV (with exhaustion), truncated Borda, Copeland, Schulze;
  Condorcet winner and Smith set
- `src/llmvote/preflib.py`: downloads and parses PrefLib `.soi`/`.toi` files (cached in `data/`)
- `src/llmvote/perturb.py`: model-free distortions in the style of LLM errors (homogenize,
  truncate, complete, noise)
- `src/llmvote/experiments/`: one script per experiment; output goes to `results/`

## Proposal follow-ups (H3, strategic voting, demographics)

```bash
# long local runs: two queues; append shell commands to the .txt files while they run
scripts/run_tasklist.sh scripts/queue_b.txt >> results/llm/queue_b.log 2>&1 &   # fast models
scripts/run_tasklist.sh scripts/queue_a.txt >> results/llm/queue_a.log 2>&1 &   # Qwen3 thinking ON

# reasoning ON vs OFF (same model), temperature, persona detail
uv run python -m llmvote.experiments.q1_llm_ballots --backend mlx --local-model data/models/Qwen3-4B-4bit \
    --models qwen3-4b --think on --persona self --n 30
uv run python -m llmvote.experiments.q1_llm_ballots --backend mlx --local-model data/models/Llama-3.2-3B-Instruct-4bit \
    --models llama-3.2-3b-t0.5 --temperature 0.5 --persona self
uv run python -m llmvote.experiments.q1_llm_ballots ... --persona detailed --max-tokens 700

# strategic voting (fictional candidates, poll scenarios, plurality and Borda)
uv run python -m llmvote.experiments.q4_strategic --model llama-3.2-3b --n 40

# LLM twins of ANES 2020 respondents (data: data/anes/, from the anesr package)
uv run python -m llmvote.experiments.q5_anes --model llama-3.2-3b --persona demo full --n 500

# analyses
uv run python -m llmvote.experiments.q1_calibration      # results/q1_calibration.csv
uv run python -m llmvote.experiments.q4_strategic --analyze   # results/q4_strategic.csv
uv run python -m llmvote.experiments.q5_anes --analyze        # results/q5_anes_groups.csv, q5_anes_twins.csv
```
