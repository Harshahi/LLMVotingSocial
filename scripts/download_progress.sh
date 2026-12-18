#!/bin/bash
# Live progress bar for the Inkling 2 Mini download. Ctrl-C to quit.
#   bash scripts/download_progress.sh
DIR="$(cd "$(dirname "$0")/.." && pwd)/data/models/Inkling-2-Mini-MLX-4bit"
TOTAL=17300000000   # bytes (17.3 GB, from the Hugging Face file listing)
WIDTH=40
prev=""
while true; do
  bytes=$(( $(du -sk "$DIR" 2>/dev/null | cut -f1) * 1024 ))
  pct=$(( bytes * 100 / TOTAL )); (( pct > 100 )) && pct=100
  fill=$(( pct * WIDTH / 100 ))
  bar=$(printf "%${fill}s" | tr ' ' '#')$(printf "%$(( WIDTH - fill ))s" | tr ' ' '-')
  speed="" eta=""
  if [[ -n "$prev" ]]; then
    rate=$(( (bytes - prev) / 5 ))                       # bytes per second over the last 5 s
    (( rate > 0 )) && speed=$(awk -v r=$rate 'BEGIN{printf "%.1f MB/s", r/1e6}') \
                   && eta=$(awk -v s=$(( (TOTAL - bytes) / rate )) 'BEGIN{printf "ETA %dm%02ds", s/60, s%60}')
  fi
  printf "\r[%s] %3d%%  %s / 17.3 GB  %-10s %-12s" "$bar" "$pct" \
    "$(awk -v b=$bytes 'BEGIN{printf "%.1f GB", b/1e9}')" "$speed" "$eta"
  if ! pgrep -f "Inkling-2-Mini-MLX-4bit/resolve" >/dev/null; then
    echo; echo "Download process has finished."; break
  fi
  prev=$bytes
  sleep 5
done
