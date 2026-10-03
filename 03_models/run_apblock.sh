#!/usr/bin/env bash
# Opt-in AP-block hold-out of the locked model: 5 AP folds x 5 seeds = 25 trainings with the
# locked recipe (one (fold, seed) per process, SPLIT=apblock AP_FOLDS=<f>), then
# evaluate_apblock.py. Finished jobs (metadata_foldAP<f>.json + preds_foldAP<f>.npz present)
# are skipped, so the script can be re-run after an interruption or to extend a staged run.
#
#   GPU_LIST="4 5 6 7" PY=/path/to/python bash run_apblock.sh        # one slot per listed device
#   GPU_LIST="4 4 5 5" ...                                           # a device may repeat
#   SEEDS="0" GPU_LIST="..." ...        # staged first read: seed 0 only (5 jobs), evaluated as a
#                                       # 1-member ensemble; re-run without SEEDS for all 25
#   AP_FOLD_LIST="0 2" ...                                           # subset of folds
#   ARM=foldpanel ...    # fold-internal panels (apblock_panels.py): fold i uses its own panel,
#                        # store and run dir; needs rank_genes.py --ap-fold and build-targets
#   RUNS_DIR=...  (ARM=locked only; default ../data/artifacts/model_runs/apblock/pilot20)
#   SPLIT=apmid ...      # middle-held-out sub-block split: one fold MID (5 jobs = 5 seeds);
#                        # default RUNS_DIR ../data/artifacts/model_runs/apblock_mid/pilot20
#                        # (APMID_PARTS / APMID_BUFFER pass through to config.py)
#   SPLIT=aphemi ...     # combined hemisphere x AP split: folds LH, RH (10 jobs = 2 x 5 seeds);
#                        # default RUNS_DIR ../data/artifacts/model_runs/apblock_hemi/pilot20;
#                        # HEMI_FOLD_LIST="LH" restricts the folds
#   PANEL=full500 RUNS_DIR=... SPLIT=aphemi|apmid ...   # 500-gene panel (explicit RUNS_DIR)
# The recipe is the locked one: BATCH, EPOCHS and PATIENCE must be unset.
set -euo pipefail
cd "$(dirname "$0")"

ARM=${ARM:-locked}
SPLIT=${SPLIT:-apblock}
if [[ "$SPLIT" != "apblock" && "$SPLIT" != "apmid" && "$SPLIT" != "aphemi" ]]; then
  echo "SPLIT must be apblock, apmid or aphemi" >&2
  exit 2
fi
if [[ "$SPLIT" != "apblock" && ( "$ARM" != "locked" || -n "${AP_FOLD_LIST:-}" ) ]]; then
  echo "SPLIT=$SPLIT: locked panel only, no ARM/AP_FOLD_LIST" >&2
  exit 2
fi
if [[ -n "${SPLIT_FOLDS:-}" ]]; then
  echo "unset SPLIT_FOLDS (use HEMI_FOLD_LIST)" >&2
  exit 2
fi
if [[ "$ARM" != "locked" && "$ARM" != "foldpanel" ]]; then
  echo "ARM must be locked or foldpanel" >&2
  exit 2
fi
# Opt-in longer-training variant: EPOCHS/PATIENCE may be set only together with an explicit
# RUNS_DIR (so a non-locked recipe never writes into the default run directories).
RECIPE_VARS="BATCH EPOCHS PATIENCE"
if [[ -n "${RUNS_DIR:-}" && "$ARM" == "locked" ]]; then RECIPE_VARS="BATCH"; fi
for v in $RECIPE_VARS TRAIN_FOLDS PANEL_FILE TARGET_STORE AP_FOLDS; do
  if [[ -n "${!v:-}" ]]; then
    echo "unset $v: AP-block members use the locked recipe; panels/stores come from ARM" >&2
    exit 2
  fi
done
# PANEL: pilot20 by default; full500 is allowed for SPLIT=apmid/aphemi with an explicit RUNS_DIR
# (the default run directories are pilot20 ones). The panel's own store/gene list come from config.
PANEL=${PANEL:-pilot20}
if [[ "$PANEL" != "pilot20" ]] && ! [[ "$PANEL" == "full500" && "$SPLIT" != "apblock" && -n "${RUNS_DIR:-}" ]]; then
  echo "run_apblock.sh: PANEL=${PANEL} needs PANEL=full500, SPLIT=apmid|aphemi and an explicit RUNS_DIR" >&2
  exit 2
fi
if [[ "$ARM" == "foldpanel" && -n "${RUNS_DIR:-}" ]]; then
  echo "ARM=foldpanel: RUNS_DIR comes from apblock_panels.py; unset it" >&2
  exit 2
fi
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}

NGPU=${NGPU:-1}
if ! [[ "$NGPU" =~ ^[1-9][0-9]*$ ]]; then
  echo "NGPU must be a positive integer" >&2
  exit 2
fi
# Optional GPU_LIST="4 5 6 7" maps GPU slots to physical devices (default: 0..NGPU-1); a device
# may repeat to run several jobs on one GPU. NGPU then defaults to the slot count.
read -r -a GPUS <<< "${GPU_LIST:-$(seq -s ' ' 0 $((NGPU-1)))}"
if [[ -n "${GPU_LIST:-}" ]]; then NGPU=${#GPUS[@]}; fi
if (( NGPU < 1 )); then
  echo "GPU_LIST is empty" >&2
  exit 2
fi
read -r -a PY_CMD <<< "${PY:-python}"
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

if [[ "$SPLIT" == "apmid" ]]; then
  folds=(MID)
elif [[ "$SPLIT" == "aphemi" ]]; then
  read -r -a folds <<< "${HEMI_FOLD_LIST:-LH RH}"
else
  read -r -a folds <<< "${AP_FOLD_LIST:-0 1 2 3 4}"
fi
read -r -a seeds <<< "${SEEDS:-0 1 2 3 4}"

# Per-fold environment: locked arm = one shared run dir; foldpanel = apblock_panels.py shell-env.
declare -A ENV_LINES
for f in "${folds[@]}"; do
  if [[ "$SPLIT" == "apmid" ]]; then
    rd=${RUNS_DIR:-$(cd .. && pwd)/data/artifacts/model_runs/apblock_mid/pilot20}
    ENV_LINES[$f]="export SPLIT=apmid PANEL=$PANEL RUNS_DIR=$(printf %q "$rd")"
  elif [[ "$SPLIT" == "aphemi" ]]; then
    rd=${RUNS_DIR:-$(cd .. && pwd)/data/artifacts/model_runs/apblock_hemi/pilot20}
    ENV_LINES[$f]="export SPLIT=aphemi PANEL=$PANEL RUNS_DIR=$(printf %q "$rd") SPLIT_FOLDS=$f"
  elif [[ "$ARM" == "locked" ]]; then
    rd=${RUNS_DIR:-$(cd .. && pwd)/data/artifacts/model_runs/apblock/pilot20}
    ENV_LINES[$f]="export SPLIT=apblock PANEL=pilot20 RUNS_DIR=$(printf %q "$rd") AP_FOLDS=$f"
  elif ! ENV_LINES[$f]=$("${PY_CMD[@]}" apblock_panels.py shell-env "$f"); then
    echo "apblock_panels.py shell-env $f failed" >&2
    exit 2
  fi
  # Preflight: config accepts the environment and the store carries the locked AP-block folds.
  ( eval "${ENV_LINES[$f]}"
    "${PY_CMD[@]}" -c 'import config as C, data; d = data.split_fold_definitions(); f = C.SPLIT_FOLD_IDS[0]; print(f"{f}: {len(d[f].test_k_set)} test slices in {min(d[f].test_k_set)}..{max(d[f].test_k_set)}, {len(d[f].train_k_set)} train slices, panel {C.PANEL}, store {C.TARGET_STORE.name} -> {C.RUNS}")'
    mkdir -p "$RUNS_DIR/logs" )
done

fid() { if [[ "$1" =~ ^[0-9]+$ ]]; then echo "AP$1"; else echo "$1"; fi; }
jobs=()
for s in "${seeds[@]}"; do
  for f in "${folds[@]}"; do
    d=$(eval "${ENV_LINES[$f]}"; echo "$RUNS_DIR/coronal_ctx4_d2_s${s}")
    if [[ -f "$d/metadata_fold$(fid "$f").json" && -f "$d/preds_fold$(fid "$f").npz" ]]; then
      echo "skip $(fid "$f") seed ${s} (done)"
    else
      jobs+=("${f}:${s}")
    fi
  done
done
echo "${ARM}: ${#jobs[@]} job(s) over ${NGPU} slot(s): GPUs ${GPUS[*]}"

# One worker per slot runs its share of the jobs back to back; a failed job is reported and the
# worker moves on, and the script fails at the end if any job failed.
worker() {
  local slot=$1 failed=0 j f s
  for ((j = slot; j < ${#jobs[@]}; j += NGPU)); do
    f=${jobs[j]%%:*}; s=${jobs[j]##*:}
    echo "launch $(fid "$f") seed ${s} on GPU ${GPUS[slot]}"
    if ! ( eval "${ENV_LINES[$f]}"
           CUDA_VISIBLE_DEVICES=${GPUS[slot]} exec "${PY_CMD[@]}" train.py --seed "$s" \
             > "$RUNS_DIR/logs/$(fid "$f")_s${s}.log" 2>&1 ); then
      echo "training failed for $(fid "$f") seed ${s}; see logs/$(fid "$f")_s${s}.log in its run dir" >&2
      failed=1
    else
      echo "done $(fid "$f") seed ${s}"
    fi
  done
  return $failed
}
pids=()
for ((slot = 0; slot < NGPU && slot < ${#jobs[@]}; slot++)); do
  worker "$slot" &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do
  wait "$p" || failed=1
done
(( failed == 0 )) || { echo "some AP-block jobs failed" >&2; exit 1; }

if [[ "$SPLIT" == "apmid" ]]; then
  echo "=== evaluating middle-held-out (MID) ensemble (seeds ${seeds[*]}) ==="
  ( eval "${ENV_LINES[MID]}"; exec "${PY_CMD[@]}" evaluate_apblock.py --seeds "${seeds[@]}" )
elif [[ "$SPLIT" == "aphemi" ]]; then
  echo "=== evaluating hemisphere x AP ensembles (${folds[*]}; seeds ${seeds[*]}) ==="
  ( eval "${ENV_LINES[${folds[0]}]}"
    SPLIT_FOLDS=$(IFS=,; echo "${folds[*]}") exec "${PY_CMD[@]}" evaluate_apblock.py --seeds "${seeds[@]}" )
elif [[ "$ARM" == "locked" ]]; then
  echo "=== evaluating AP-block ensembles (seeds ${seeds[*]}) ==="
  ( eval "${ENV_LINES[${folds[0]}]}"
    AP_FOLDS=$(IFS=,; echo "${folds[*]}") exec "${PY_CMD[@]}" evaluate_apblock.py --seeds "${seeds[@]}" )
else
  for f in "${folds[@]}"; do
    echo "=== evaluating fold-panel AP${f} ensemble (seeds ${seeds[*]}) ==="
    ( eval "${ENV_LINES[$f]}"; exec "${PY_CMD[@]}" evaluate_apblock.py --seeds "${seeds[@]}" )
  done
  "${PY_CMD[@]}" apblock_panels.py summary
fi
