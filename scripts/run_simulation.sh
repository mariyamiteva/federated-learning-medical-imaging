#!/usr/bin/env bash
set -euo pipefail

python scripts/create_demo_dataset.py --output-dir ./demo_data --num-studies 24
python app/build_manifest.py --data-dir ./demo_data --output ./data/manifests/demo_manifest.csv --num-sites 4
python -m fl.server --manifest ./data/manifests/demo_manifest.csv --num-clients 4 --rounds 3 --local-epochs 1 --batch-size 4 --num-workers 0
