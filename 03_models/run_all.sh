#!/usr/bin/env bash
# Train the locked seed-0--4 ensemble, then evaluate its saved predictions.
set -euo pipefail
cd "$(dirname "$0")"

export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
NGPU=${NGPU:-1}
# Optional GPU_LIST="4 5 6 7" maps GPU slots to physical devices (default: 0..NGPU-1).
read -r -a GPUS <<< "${GPU_LIST:-$(seq -s ' ' 0 $((NGPU-1)))}"
if ! [[ "$NGPU" =~ ^[1-9][0-9]*$ ]]; then
  echo "NGPU must be a positive integer" >&2
  exit 2
fi
read -r -a PY_CMD <<< "${PY:-python}"
available_gpu=$("${PY_CMD[@]}" -c 'import torch; print(torch.cuda.device_count())')
if (( available_gpu < NGPU )); then
  echo "requested NGPU=${NGPU}, but PyTorch sees ${available_gpu} CUDA devices" >&2
  exit 2
fi
mkdir -p logs

seeds=(0 1 2 3 4)
pids=()
labels=()
wait_batch() {
  local failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "training failed for seed ${labels[$i]}; see logs/s${labels[$i]}.log" >&2
      failed=1
    fi
  done
  pids=()
  labels=()
  (( failed == 0 ))
}

for i in "${!seeds[@]}"; do
  s=${seeds[$i]}
  g=$((i % NGPU))
  echo "launch seed ${s} on GPU slot ${g}"
  CUDA_VISIBLE_DEVICES=${GPUS[g]} "${PY_CMD[@]}" train.py --seed "$s" > "logs/s${s}.log" 2>&1 &
  pids+=($!)
  labels+=("$s")
  if (( ${#pids[@]} == NGPU )); then
    wait_batch
  fi
done
if (( ${#pids[@]} > 0 )); then
  wait_batch
fi

echo "=== evaluating five-member ensemble ==="
"${PY_CMD[@]}" evaluate.py
if [[ "${PANEL:-pilot20}" == "pilot20" ]]; then
  echo "=== leakage-free magnitude calibration ==="
  "${PY_CMD[@]}" calibrate.py
fi
"${PY_CMD[@]}" verify.py
