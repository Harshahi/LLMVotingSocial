#!/bin/zsh
# Runs the commands in a task list file one by one, re-reading the file after each task, so new
# tasks can be appended while it runs. Finished tasks are recorded in <list>.done.
# Usage: scripts/run_tasklist.sh scripts/queue_b.txt >> results/llm/queue_b.log 2>&1 &
cd "$(dirname "$0")/.."
LIST=$1; DONE=$LIST.done; touch $DONE
while true; do
  next=""
  while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    grep -qxF -- "$line" $DONE || { next=$line; break; }
  done < $LIST
  [[ -z "$next" ]] && { echo "=== $(date '+%H:%M') queue empty"; break; }
  echo "=== $(date '+%H:%M') start: $next"
  eval "$next" 2>&1 | grep -v -i warning
  echo "$next" >> $DONE
  echo "=== $(date '+%H:%M') done: $next"
done
