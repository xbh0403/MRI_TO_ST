#!/usr/bin/env bash
# Single-gene U-Nets on the combined hemisphere x AP split (train_single_gene_aphemi.py), dynamic
# GPU-slot scheduling (one process per gene, both folds; finished folds are skipped).
#   OUT_ROOT=<new dir> EPOCHS=250 PATIENCE=62 GPU_LIST="0 0 1 1 ..." PY=... [GENE_INDICES="..."] \
#   [SEEDS=0] bash run_single_gene_aphemi.sh
set -euo pipefail
cd "$(dirname "$0")"
: "${OUT_ROOT:?set OUT_ROOT}" "${EPOCHS:?set EPOCHS}" "${PATIENCE:?set PATIENCE}" "${GPU_LIST:?set GPU_LIST}"
for v in BATCH TRAIN_FOLDS PANEL_FILE AP_FOLDS SPLIT_FOLDS; do
  [[ -z "${!v:-}" ]] || { echo "unset $v" >&2; exit 2; }
done
export SPLIT=aphemi PANEL=full500 RUNS_DIR=$OUT_ROOT EPOCHS PATIENCE
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
read -r -a GPUS <<< "$GPU_LIST"; NGPU=${#GPUS[@]}
read -r -a PY_CMD <<< "${PY:-python}"
read -r -a seeds <<< "${SEEDS:-0}"
if [[ -n "${GENE_INDICES:-}" ]]; then read -r -a genes <<< "$GENE_INDICES"; else mapfile -t genes < <(seq 0 499); fi
mkdir -p "$OUT_ROOT/logs"
if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
  echo "needs Bash >= 5.1" >&2; exit 2
fi
task_genes=(); task_seeds=()
for g in "${genes[@]}"; do for s in "${seeds[@]}"; do
  d=$(compgen -G "$OUT_ROOT/gene$(printf '%03d' "$g")_*/seed$s" || true)
  if [[ -n "$d" && -f "$d/metadata_foldLH.json" && -f "$d/preds_foldLH.npz" && -f "$d/metadata_foldRH.json" && -f "$d/preds_foldRH.npz" ]]; then
    echo "skip gene $g seed $s"
  else task_genes+=("$g"); task_seeds+=("$s"); fi
done; done
echo "${#task_genes[@]} task(s) over $NGPU slot(s): GPUs ${GPUS[*]}"
pids=(); next=0; declare -A pid_slot pid_label
launch() {
  local slot=$1 g=${task_genes[$next]} s=${task_seeds[$next]}
  local label="g$(printf '%03d' "$g")_s$s"
  echo "launch $label on GPU ${GPUS[slot]} $(date +%T)"
  CUDA_VISIBLE_DEVICES=${GPUS[slot]} "${PY_CMD[@]}" train_single_gene_aphemi.py --gene-index "$g" \
    --seed "$s" --out-root "$OUT_ROOT" --progress-position "$slot" > "$OUT_ROOT/logs/$label.log" 2>&1 &
  local pid=$!; pids+=("$pid"); pid_slot[$pid]=$slot; pid_label[$pid]=$label; next=$((next + 1))
}
for ((slot = 0; slot < NGPU && next < ${#task_genes[@]}; slot++)); do launch "$slot"; done
failed=0
while (( ${#pids[@]} )); do
  done_pid=""
  if wait -n -p done_pid "${pids[@]}"; then st=0; else st=$?; fi
  slot=${pid_slot[$done_pid]}; label=${pid_label[$done_pid]}; rest=()
  for p in "${pids[@]}"; do [[ "$p" == "$done_pid" ]] || rest+=("$p"); done
  pids=("${rest[@]}"); unset 'pid_slot[$done_pid]' 'pid_label[$done_pid]'
  if (( st != 0 )); then echo "failed: $label (logs/$label.log)" >&2; failed=1
  else echo "done $label $(date +%T)"; fi
  if (( next < ${#task_genes[@]} )); then launch "$slot"; fi     # keep going past failures
done
(( failed == 0 )) || { echo "some genes failed; rerun to resume" >&2; exit 1; }
echo "all single-gene tasks done"
