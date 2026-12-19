#!/bin/bash
# Generate the Hill-Tononi recordings (run in the `sim` conda env).
#   conda activate sim && bash run_ht_sims.sh configs/11_mismatch_ht.yaml data/ht20 10
set -euo pipefail
CONFIG=${1:-configs/11_mismatch_ht.yaml}; PREFIX=${2:-data/ht20}; N=${3:-20}
for s in $(seq 0 $((N-1))); do
  python sim_nest/nest_ht.py --config "$CONFIG" --seed "$s" --out "${PREFIX}_s${s}"
done
