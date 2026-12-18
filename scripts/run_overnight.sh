#!/bin/zsh
# Long unattended LLM ballot run (local models only, no API keys needed).
# Resumable: rerunning skips ballots that are already saved in results/llm/.
# Log: results/llm/overnight.log
cd "$(dirname "$0")/.."

ELECTIONS=(00005-00000001.toi 00005-00000002.toi 00016-00000002.toi 00018-00000002.soi
  00019-00000002.toi 00019-00000004.toi 00019-00000005.toi 00019-00000006.toi
  00020-00000003.toi 00020-00000004.toi 00021-00000001.toi 00021-00000002.toi
  00021-00000005.toi 00021-00000006.toi 00021-00000007.toi 00021-00000008.toi
  00021-00000011.toi 00021-00000012.toi 00021-00000013.toi 00021-00000014.toi
  00023-00000001.toi)

run() {  # run <model-name> <think on|off> <persona self|none>
  echo "=== $(date '+%H:%M') start $1 think=$2 persona=$3"
  uv run python -m llmvote.experiments.q1_llm_ballots --backend mlx \
    --local-model "data/models/$(uv run python -c "from llmvote.llm import LOCAL_MODELS; print(LOCAL_MODELS['$1']['dir'])")" \
    --models "$1" --think "$2" --persona "$3" --n 50 --workers 2 --elections $ELECTIONS 2>&1 \
    | grep -v -i "warning"
  echo "=== $(date '+%H:%M') done  $1 think=$2 persona=$3"
}

run qwen3-4b     off self
run qwen-2.5-3b  off self
run gemma-2-2b   off self
run llama-3.2-3b off none
run qwen3-4b     off none
run qwen3-4b     on  self
run qwen3-4b     on  none
echo "=== $(date '+%H:%M') ALL DONE"
