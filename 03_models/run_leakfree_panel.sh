#!/usr/bin/env bash
# Single-fold 5-seed ensembles for the panel-selection check (see leakfree.py): 2 folds x 5 seeds
# = 10 trainings with the locked recipe, then each fold's ensemble is evaluated.
#   leakfree (default): L2R uses the left-hemisphere panel and trains on left only; R2L uses the
#                       right-hemisphere panel and trains on right only.
#   control:            the locked panel/store through the same single-fold path.
#
#   NGPU=4 PY=/path/to/python bash run_leakfree_panel.sh [leakfree|control]
#   GPU_LIST="4 5 6 7" PY=... bash run_leakfree_panel.sh       # pin slots to devices (may repeat)
#   FOLD_LIST="L2R" ...                                         # one fold only
# The recipe is the locked one: BATCH, EPOCHS and PATIENCE must be unset.
set -euo pipefail
cd "$(dirname "$0")"

ARM=${1:-leakfree}
if [[ "$ARM" != "leakfree" && "$ARM" != "control" ]]; then
  echo "usage: run_leakfree_panel.sh [leakfree|control]" >&2
  exit 2
fi
for v in BATCH EPOCHS PATIENCE; do
  if [[ -n "${!v:-}" ]]; then
    echo "unset $v: the leakage-free and control members must use the locked recipe" >&2
    exit 2
  fi
done

export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
NGPU=${NGPU:-1}
# Optional GPU_LIST="4 5 6 7" maps GPU slots to physical devices (default: 0..NGPU-1); a device
# may repeat to run several jobs on one GPU. NGPU then defaults to the slot count.
if ! [[ "$NGPU" =~ ^[1-9][0-9]*$ ]]; then
  echo "NGPU must be a positive integer" >&2
  exit 2
fi
read -r -a GPUS <<< "${GPU_LIST:-$(seq -s ' ' 0 $((NGPU-1)))}"
if [[ -n "${GPU_LIST:-}" ]]; then NGPU=${#GPUS[@]}; fi
if (( NGPU < 1 )); then
  echo "GPU_LIST is empty" >&2
  exit 2
fi
read -r -a PY_CMD <<< "${PY:-python}"
if ! command -v "${PY_CMD[0]}" > /dev/null 2>&1; then
  echo "python interpreter '${PY_CMD[0]}' not found; set PY=/path/to/env/python" \
       "(make leakfree-train passes PY=\$(PYTHON))" >&2
  exit 2
fi
if ! available_gpu=$("${PY_CMD[@]}" -c 'import torch; print(torch.cuda.device_count())'); then
  echo "PY=${PY:-python} cannot import torch; set PY to the training environment's python" >&2
  exit 2
fi
for d in "${GPUS[@]}"; do
  if ! [[ "$d" =~ ^[0-9]+$ ]] || (( d >= available_gpu )); then
    echo "GPU ${d} is not a visible CUDA device (count ${available_gpu})" >&2
    exit 2
  fi
done

read -r -a folds <<< "${FOLD_LIST:-L2R R2L}"
seeds=(0 1 2 3 4)

# Per-fold environment from leakfree.py (the only place the paths live); a failure stops here
# instead of letting the jobs inherit the caller's PANEL_FILE/TARGET_STORE/RUNS_DIR.
declare -A ENV_LINES
for f in "${folds[@]}"; do
  if ! ENV_LINES[$f]=$("${PY_CMD[@]}" leakfree.py shell-env "$f" --arm "$ARM"); then
    echo "leakfree.py shell-env $f --arm $ARM failed" >&2
    exit 2
  fi
  # Preflight: panel file and target store exist; config.py/data.py then check the gene order.
  ( eval "${ENV_LINES[$f]}"
    for p in "$PANEL_FILE" "$TARGET_STORE"; do
      [[ -f "$p" ]] || { echo "missing $p; run make rank-genes-hemi leakfree-targets" >&2; exit 2; }
    done
    mkdir -p "$RUNS_DIR/logs" )
done

pids=()
labels=()
wait_batch() {
  local failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "training failed for ${labels[$i]}; see its log under its RUNS_DIR/logs" >&2
      failed=1
    fi
  done
  pids=()
  labels=()
  (( failed == 0 ))
}

slot=0
for f in "${folds[@]}"; do
  for s in "${seeds[@]}"; do
    g=$((slot % NGPU))
    echo "launch ${ARM} fold ${f} seed ${s} on GPU ${GPUS[g]}"
    (
      eval "${ENV_LINES[$f]}"
      CUDA_VISIBLE_DEVICES=${GPUS[g]} exec "${PY_CMD[@]}" train.py --seed "$s" \
        > "$RUNS_DIR/logs/s${s}.log" 2>&1
    ) &
    pids+=($!)
    labels+=("${ARM}/${f}/s${s}")
    slot=$((slot + 1))
    if (( ${#pids[@]} == NGPU )); then
      wait_batch
    fi
  done
done
if (( ${#pids[@]} > 0 )); then
  wait_batch
fi

for f in "${folds[@]}"; do
  echo "=== evaluating ${ARM} ${f} five-member ensemble ==="
  "${PY_CMD[@]}" evaluate_leakfree.py --fold "$f" --arm "$ARM"
done
