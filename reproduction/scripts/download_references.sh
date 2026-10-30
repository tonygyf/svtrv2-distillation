#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p reproduction/references
curl -fL --retry 5 https://raw.githubusercontent.com/zju-SWJ/RLD/d54578fd77cd669d6209be4d05ae773bca4109b5/mdistiller/distillers/RLD.py -o reproduction/references/RLD.py
curl -fL --retry 5 https://raw.githubusercontent.com/HyunJunSik/StreamLined/17f42c65020ae97d6bbb0b07c8427685ba393bbb/mdistiller/distillers/SKD.py -o reproduction/references/SKD.py
