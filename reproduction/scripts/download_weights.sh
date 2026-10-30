#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gdown --folder https://drive.google.com/drive/folders/12ZUGkCS7tEhFhWa2RKKtyB0tPjhH4d9s -O weights/tiny
gdown --folder https://drive.google.com/drive/folders/11u11ptDzQ4BF9RRsOYdZnXl6ell2h4jN -O weights/base
python - <<'PY'
import hashlib, json
from pathlib import Path
for item in json.loads(Path('reproduction/results/weight-manifest.json').read_text()):
    actual = hashlib.file_digest(open(item['path'], 'rb'), 'sha256').hexdigest()
    if actual != item['sha256']:
        raise ValueError(f'Official checkpoint/config changed: {item["path"]}')
print('Official weight/config SHA256 verified')
PY
