#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export PANEL=full500
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
NGPU=${NGPU:-1}
# Optional GPU_LIST="4 5 6 7" maps GPU slots to physical devices (default: 0..NGPU-1).
# A device may repeat to pack several small single-gene jobs per GPU, e.g.
# GPU_LIST="0 0 0 1 1 1" runs 6 concurrent jobs on 2 GPUs; NGPU then defaults to the slot count.
read -r -a GPUS <<< "${GPU_LIST:-$(seq -s ' ' 0 $((NGPU-1)))}"
if [[ -n "${GPU_LIST:-}" ]]; then NGPU=${#GPUS[@]}; fi
SEEDS=${SEEDS:-"0"}
OUT_ROOT=${OUT_ROOT:-../data/artifacts/ablations/single_gene_full500}
NO_SAVE_MODEL=${NO_SAVE_MODEL:-0}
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
if ! CUDA_VISIBLE_DEVICES=0 "${PY_CMD[@]}" -c \
  'import torch; x=torch.ones(1,device="cuda"); assert x.add(1).item()==2'; then
  echo "CUDA preflight failed" >&2; exit 2
fi
mkdir -p "$OUT_ROOT/logs"

if [[ -n "${GENE_INDICES:-}" ]]; then
  read -r -a genes <<< "$GENE_INDICES"
else
  mapfile -t genes < <(seq 0 499)
fi
read -r -a seeds <<< "$SEEDS"
task_genes=(); task_seeds=()
for gene in "${genes[@]}"; do
  for seed in "${seeds[@]}"; do
    if compgen -G "$OUT_ROOT/gene$(printf '%03d' "$gene")_*/seed${seed}/results.csv" >/dev/null; then
      echo "skip completed gene ${gene} seed ${seed}"
    else
      task_genes+=("$gene"); task_seeds+=("$seed")
    fi
  done
done

pids=(); next_task=0
declare -A pid_gpu pid_label
launch_next() {
  local gpu=$1 gene=${task_genes[$next_task]} seed=${task_seeds[$next_task]}
  local label="g$(printf '%03d' "$gene")_s${seed}" extra=()
  if [[ "$NO_SAVE_MODEL" == "1" ]]; then extra+=(--no-save-model); fi
  echo "launch ${label} on GPU slot ${gpu}"
  CUDA_VISIBLE_DEVICES=${GPUS[gpu]} "${PY_CMD[@]}" train_single_gene_ablation.py \
    --gene-index "$gene" --seed "$seed" --out-root "$OUT_ROOT" \
    --progress-position "$gpu" "${extra[@]}" 2>&1 | tee "$OUT_ROOT/logs/${label}.log" &
  local pid=$!; pids+=("$pid"); pid_gpu[$pid]=$gpu; pid_label[$pid]=$label
  next_task=$((next_task+1))
}

for ((gpu=0; gpu<NGPU && next_task<${#task_genes[@]}; gpu++)); do launch_next "$gpu"; done
failed=0
while (( ${#pids[@]} )); do
  done_pid=""
  if wait -n -p done_pid "${pids[@]}"; then status=0; else status=$?; fi
  gpu=${pid_gpu[$done_pid]}; label=${pid_label[$done_pid]}; remaining=()
  for pid in "${pids[@]}"; do [[ "$pid" == "$done_pid" ]] || remaining+=("$pid"); done
  pids=("${remaining[@]}"); unset 'pid_gpu[$done_pid]' 'pid_label[$done_pid]'
  if (( status != 0 )); then echo "failed: ${label}" >&2; failed=1
  elif (( ! failed && next_task < ${#task_genes[@]} )); then launch_next "$gpu"; fi
done
if (( failed )); then exit 1; fi

"${PY_CMD[@]}" evaluate_single_gene_ablation.py --root "$OUT_ROOT" \
  --seeds "${seeds[@]}" --gene-indices "${genes[@]}"
