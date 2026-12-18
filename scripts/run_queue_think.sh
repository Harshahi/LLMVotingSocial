#!/bin/zsh
# Queue A: the slow reasoning-model runs (Qwen3 4B, thinking ON). Resumable. Log: results/llm/queue_think.log
cd "$(dirname "$0")/.."
ELECTIONS=(00005-00000001.toi 00005-00000002.toi 00016-00000002.toi 00018-00000002.soi
  00019-00000002.toi 00019-00000004.toi 00019-00000005.toi 00019-00000006.toi
  00020-00000003.toi 00020-00000004.toi 00021-00000001.toi 00021-00000002.toi
  00021-00000005.toi 00021-00000006.toi 00021-00000007.toi 00021-00000008.toi
  00021-00000011.toi 00021-00000012.toi 00021-00000013.toi 00021-00000014.toi
  00023-00000001.toi)
echo "=== $(date '+%H:%M') start qwen3-4b think=on persona=self n=30"
uv run python -m llmvote.experiments.q1_llm_ballots --backend mlx --local-model data/models/Qwen3-4B-4bit \
  --models qwen3-4b --think on --persona self --n 30 --workers 1 --elections $ELECTIONS 2>&1 | grep -v -i warning
echo "=== $(date '+%H:%M') done qwen3-4b think=on persona=self"
