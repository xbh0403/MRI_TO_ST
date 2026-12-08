#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
NGPU=${NGPU:-1}
# Optional GPU_LIST="4 5 6 7" maps GPU slots to physical devices (default: 0..NGPU-1).
# A device may repeat to pack several jobs per GPU; NGPU then defaults to the slot count.
read -r -a GPUS <<< "${GPU_LIST:-$(seq -s ' ' 0 $((NGPU-1)))}"
if [[ -n "${GPU_LIST:-}" ]]; then NGPU=${#GPUS[@]}; fi
FIELDS=${FIELDS:-"8 14 24 44 84 124"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
OUT_ROOT=${OUT_ROOT:-../data/artifacts/ablations/receptive_field_groupnorm_densecrop_eval}
read -r -a PY_CMD <<< "${PY:-python}"

available_gpu=$("${PY_CMD[@]}" -c 'import torch; print(torch.cuda.device_count())')
if ! [[ "$NGPU" =~ ^[1-9][0-9]*$ ]]; then
  echo "NGPU must be positive" >&2; exit 2
fi
for d in "${GPUS[@]}"; do
  if ! [[ "$d" =~ ^[0-9]+$ ]] || (( d >= available_gpu )); then
    echo "GPU ${d} is not a visible CUDA device (count ${available_gpu})" >&2; exit 2
  fi
done
# device_count() can succeed even when the wheel has no kernels for the GPU
# architecture (notably sm_120 Blackwell with pre-CUDA-13 wheels). Execute a
# real kernel once before launching a large batch of jobs.
if ! CUDA_VISIBLE_DEVICES=0 "${PY_CMD[@]}" -c \
  'import torch; x=torch.ones(1, device="cuda"); assert x.add(1).item() == 2'; then
  echo "CUDA preflight failed: the PyTorch wheel/driver/GPU architecture combination is incompatible" >&2
  exit 2
fi
mkdir -p "$OUT_ROOT/logs"
if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
  echo "dynamic GPU scheduling requires Bash 5.1 or newer" >&2
  exit 2
fi

task_fields=(); task_seeds=()
for field in $FIELDS; do
  for seed in $SEEDS; do
    # metadata.json is written last by receptive_field_ablation.py, so it marks a finished run.
    if [[ -f "$OUT_ROOT/rf${field}/seed${seed}/metadata.json" ]]; then
      echo "skip completed rf${field} seed ${seed}"
    else
      task_fields+=("$field"); task_seeds+=("$seed")
    fi
  done
done

pids=(); next_task=0
declare -A pid_gpu pid_label
launch_next() {
  local gpu=$1 field=${task_fields[$next_task]} seed=${task_seeds[$next_task]}
  local label="rf${field}_s${seed}"
  echo "launch ${label} on GPU slot ${gpu}"
  CUDA_VISIBLE_DEVICES=${GPUS[gpu]} "${PY_CMD[@]}" receptive_field_ablation.py \
    --field "$field" --seed "$seed" --out-root "$OUT_ROOT" \
    --progress-position "$gpu" 2>&1 | tee "$OUT_ROOT/logs/${label}.log" &
  local pid=$!
  pids+=("$pid"); pid_gpu[$pid]=$gpu; pid_label[$pid]=$label
  next_task=$((next_task + 1))
}

for ((gpu=0; gpu<NGPU && next_task<${#task_fields[@]}; gpu++)); do
  launch_next "$gpu"
done

failed=0
while (( ${#pids[@]} )); do
  done_pid=""
  if wait -n -p done_pid "${pids[@]}"; then status=0; else status=$?; fi
  gpu=${pid_gpu[$done_pid]}; label=${pid_label[$done_pid]}
  remaining=()
  for pid in "${pids[@]}"; do
    if [[ "$pid" != "$done_pid" ]]; then remaining+=("$pid"); fi
  done
  pids=("${remaining[@]}")
  unset 'pid_gpu[$done_pid]' 'pid_label[$done_pid]'
  if (( status != 0 )); then
    echo "failed: ${label} (see ${OUT_ROOT}/logs/${label}.log)" >&2
    failed=1
  elif (( ! failed && next_task < ${#task_fields[@]} )); then
    launch_next "$gpu"
  fi
done
if (( failed )); then exit 1; fi

"${PY_CMD[@]}" evaluate_receptive_field_ablation.py --root "$OUT_ROOT" \
  --fields $FIELDS --seeds $SEEDS
