#!/bin/bash
# Check a downloaded model folder against the Hugging Face file listing; write .complete if all sizes match.
#   bash scripts/verify_model.sh mlx-community/gemma-2-2b-it-4bit data/models/gemma-2-2b-it-4bit
repo=$1; dir=$2
curl -s "https://huggingface.co/api/models/$repo?blobs=true" | python3 -c "
import json, os, sys
d = json.load(sys.stdin); bad = []
for s in d['siblings']:
    p = os.path.join('$dir', s['rfilename'])
    if not os.path.exists(p) or (s.get('size') is not None and os.path.getsize(p) != s['size']):
        bad.append(s['rfilename'])
if bad: print('INCOMPLETE:', bad); sys.exit(1)
open(os.path.join('$dir', '.complete'), 'w').write('ok\n'); print('verified', '$repo')
"
