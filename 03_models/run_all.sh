#!/bin/bash
# Train the 5 locked ensemble members (depth-2 coronal ctx4, seeds 42-46), then evaluate
# and calibrate the resulting artifacts.
# Usage:  bash run_all.sh           (needs the cse291g env active)
#         PY="conda run -n cse291g python" NGPU=4 bash run_all.sh
set -u
cd "$(dirname "$0")"
mkdir -p logs
export CUBLAS_WORKSPACE_CONFIG=:4096:8      # required by deterministic algorithms
PY=${PY:-python}
NGPU=${NGPU:-4}

seeds=(0 1 2 3 4)
i=0
for s in "${seeds[@]}"; do
  g=$((i % NGPU))
  echo "launch seed ${s} on gpu ${g}"
  CUDA_VISIBLE_DEVICES=$g $PY train.py --seed "$s" > "logs/s${s}.log" 2>&1 &
  i=$((i + 1))
  (( i % NGPU == 0 )) && wait
done
wait

echo "=== evaluating 5-member ensemble (spatial pattern, r) ==="
$PY evaluate.py
echo "=== leakage-free magnitude calibration (R2) ==="
$PY calibrate.py
