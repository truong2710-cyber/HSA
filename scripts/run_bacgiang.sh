#!/usr/bin/env bash
# Reproduce the Bac Giang experiment. Run from the repository root.
set -euo pipefail
python -m hsa.run \
    --W 1000 --H 1000 --radius 50 100 \
    --hmv 100 --hms 50 --cellw 100 --cellh 100 \
    --numrun 10 --iter 60000 \
    --savedir "./results/bacgiang" --data bacgiang --typeinit default
