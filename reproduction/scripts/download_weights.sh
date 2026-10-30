#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gdown --folder https://drive.google.com/drive/folders/12ZUGkCS7tEhFhWa2RKKtyB0tPjhH4d9s -O weights/tiny
gdown --folder https://drive.google.com/drive/folders/11u11ptDzQ4BF9RRsOYdZnXl6ell2h4jN -O weights/base
