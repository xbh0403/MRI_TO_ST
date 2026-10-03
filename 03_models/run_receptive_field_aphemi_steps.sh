#!/usr/bin/env bash
# Step-matched variant of run_receptive_field_aphemi.sh: identical, except that EPOCHS and PATIENCE
# MUST be set (e.g. EPOCHS=250 PATIENCE=62, the step match to the hemisphere-transfer crop members).
# Receptive-field ablation on the combined hemisphere x AP split (SPLIT=aphemi): one process per
# (field, seed, fold), dense-tiling outputs under OUT_ROOT/densecrop_eval and centre-output
# evaluation of the same checkpoints under OUT_ROOT/center_eval. Finished tasks (both
# metadata_fold<fid>.json present) are skipped.
#   OUT_ROOT=... GPU_LIST="0 0 1 1" PY=... FIELDS="8 44" SEEDS="0 1 2 3 4" bash run_receptive_field_aphemi.sh
set -euo pipefail
cd "$(dirname "$0")"
: "${EPOCHS:?set EPOCHS}" "${PATIENCE:?set PATIENCE}"; export EPOCHS PATIENCE
for v in BATCH TRAIN_FOLDS PANEL_FILE AP_FOLDS SPLIT_FOLDS; do
  [[ -z "${!v:-}" ]] || { echo "unset $v (locked recipe)" >&2; exit 2; }
done
export SPLIT=aphemi PANEL=${PANEL:-pilot20}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
: "${OUT_ROOT:?set OUT_ROOT (a new directory)}"
export RUNS_DIR=$OUT_ROOT                 # config requires an explicit RUNS_DIR for aphemi
read -r -a GPUS <<< "${GPU_LIST:?set GPU_LIST}"
NGPU=${#GPUS[@]}
FIELDS=${FIELDS:-"8 44"}; SEEDS=${SEEDS:-"0 1 2 3 4"}; FOLD_LIST=${FOLD_LIST:-"LH RH"}
read -r -a PY_CMD <<< "${PY:-python}"
DENSE=$OUT_ROOT/densecrop_eval; CENTER=$OUT_ROOT/center_eval
mkdir -p "$DENSE" "$CENTER" "$OUT_ROOT/logs"
tasks=()
for field in $FIELDS; do for seed in $SEEDS; do for fid in $FOLD_LIST; do
  if [[ -f "$DENSE/rf$field/seed$seed/metadata_fold$fid.json" && -f "$CENTER/rf$field/seed$seed/metadata_fold$fid.json" ]]; then
    echo "skip rf$field seed $seed $fid"
  else tasks+=("$field:$seed:$fid"); fi
done; done; done
echo "${#tasks[@]} task(s) over $NGPU slot(s): GPUs ${GPUS[*]}"
worker() {
  local slot=$1 failed=0 j field seed fid
  for ((j = slot; j < ${#tasks[@]}; j += NGPU)); do
    IFS=: read -r field seed fid <<< "${tasks[j]}"
    echo "launch rf$field seed $seed $fid on GPU ${GPUS[slot]}"
    if CUDA_VISIBLE_DEVICES=${GPUS[slot]} "${PY_CMD[@]}" receptive_field_ablation.py --field "$field" \
         --seed "$seed" --folds "$fid" --out-root "$DENSE" --center-out-root "$CENTER" \
         --progress-position "$slot" > "$OUT_ROOT/logs/rf${field}_s${seed}_${fid}.log" 2>&1; then
      echo "done rf$field seed $seed $fid"
    else
      echo "failed rf$field seed $seed $fid (logs/rf${field}_s${seed}_${fid}.log)" >&2; failed=1
    fi
  done
  return $failed
}
pids=()
for ((slot = 0; slot < NGPU && slot < ${#tasks[@]}; slot++)); do worker "$slot" & pids+=($!); done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
(( failed == 0 )) || { echo "some tasks failed" >&2; exit 1; }
echo "all receptive-field tasks done"
