#!/bin/bash
# Our method with Sonata and Concerto segmentation, next to Utonia (scripts/run_pred_seg.sh). Same protocol for every
# encoder: only the encoder changes (scripts/encoders.py); grouping, graphs, Steps 1-3, pairs and timing are the same.
#
#   bash scripts/run_encoders.sh tune   # train rooms only: predict the train scans (vertices and 2 cm face sampling),
#                                       # grouping-threshold grid on the 78 tune_moved pairs -> results/tune_seg/grid_*.csv
#   ... then freeze each choice in configs/seg/<encoder>.yaml (same rule as Utonia) ...
#   bash scripts/run_encoders.sh val    # validation (110 pairs), steps one after another on an otherwise idle node:
#                                       # Utonia timing drift check, predict, segmentation quality, Steps 1-3,
#                                       # evaluate (adds rows to results/full_val_pred), paired tests
# Run in tmux, e.g.  tmux new -d -s encoders 'bash scripts/run_encoders.sh val'
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE=${1:?usage: run_encoders.sh tune|val}
ENCODERS=${ENCODERS:-"sonata concerto"}
MRPROJ=${MRPROJ_PY:-$HOME/miniconda3/envs/mrproj/bin/python}
UTONIA=${UTONIA_PY:-$HOME/venvs/utonia/bin/python}
OUT=results/full_val_pred

step() {  # step <name> <command...>: run, log to $LOG/<name>.log, record status and duration in $PROG
  local name=$1; shift
  local t0=$SECONDS
  echo "[$(date '+%F %T')] start $name ($(hostname))" | tee -a "$PROG"
  if "$@" > "$LOG/$name.log" 2>&1; then s=ok; else s="FAILED (exit $?)"; fi
  echo "[$(date '+%F %T')] $s $name ($(( SECONDS - t0 )) s)" | tee -a "$PROG"
}

if [ "$STAGE" = tune ]; then
  LOG=results/tune_seg/logs; PROG=$LOG/progress_encoders.txt; mkdir -p "$LOG"
  for e in $ENCODERS; do
    step "predict_train_$e"    "$UTONIA" scripts/predict_utonia.py --encoder "$e" --roots data/3RScan_train \
                                 --out "data/pred_seg/$e" --spacing 0
    step "predict_train_${e}_d2" "$UTONIA" scripts/predict_utonia.py --encoder "$e" --roots data/3RScan_train \
                                 --out "data/pred_seg/${e}_d2" --spacing 0.02
  done
  for e in $ENCODERS; do
    for v in "$e" "${e}_d2"; do
      step "tune_$v" "$MRPROJ" scripts/tune_segmentation.py --pred-dir "data/pred_seg/$v" --out results/tune_seg
    done
  done
  echo "[$(date '+%F %T')] done tune" | tee -a "$PROG"

elif [ "$STAGE" = val ]; then
  LOG=$OUT/logs; PROG=$LOG/progress_encoders.txt; mkdir -p "$LOG"
  for e in $ENCODERS; do   # thresholds must be frozen (from the train grid) before anything touches validation
    [ -f "configs/seg/$e.yaml" ] || { echo "configs/seg/$e.yaml missing: freeze the tuned thresholds first" >&2; exit 1; }
  done
  echo "[$(date '+%F %T')] config: encoders=$ENCODERS $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); load $(cut -d' ' -f1-3 /proc/loadavg)" \
    | tee -a "$PROG"
  # Utonia was timed in an earlier session (run_pred_seg.sh): re-time 20 of its val scans now and compare
  DRIFT=data/pred_seg/_drift_utonia_d2
  FIRST20=$(ls data/3RScan | head -20)
  step drift_utonia "$UTONIA" scripts/predict_utonia.py --encoder utonia --roots data/3RScan --out $DRIFT \
                      --spacing 0.02 --overwrite --only $FIRST20
  "$MRPROJ" - "$DRIFT" data/pred_seg/utonia_d2 <<'EOF' | tee -a "$PROG"
import glob, os, sys
import numpy as np
new = {os.path.basename(f): float(np.load(f)["time_s"]) for f in glob.glob(os.path.join(sys.argv[1], "*.npz"))}
old = {k: float(np.load(os.path.join(sys.argv[2], k))["time_s"]) for k in new}
r = sum(new.values()) / sum(old.values())
print(f"[drift] Utonia stage time on {len(new)} val scans: now {sum(new.values()):.2f} s vs cached {sum(old.values()):.2f} s "
      f"(ratio {r:.3f}){'  -> MORE THAN 5%: re-time Utonia' if abs(r - 1) > 0.05 else ''}")
EOF
  rm -rf "$DRIFT"
  for e in $ENCODERS; do
    read -r PRED_DIR SPACING < <("$MRPROJ" -c "
import sys; sys.path.insert(0, '.')
from lifelong.config import load_config
s = load_config('configs/seg/$e.yaml')['segmentation']; print(s['pred_dir'], s.get('spacing', 0.0))")
    step "predict_$e"  "$UTONIA" scripts/predict_utonia.py --encoder "$e" --roots data/3RScan --out "$PRED_DIR" \
                         --spacing "$SPACING" --overwrite
    step "seg_eval_$e" "$MRPROJ" scripts/eval_segmentation.py --config "configs/seg/$e.yaml" --out "$OUT/seg_$e"
    step "ours_pred_$e" "$MRPROJ" scripts/run_ours.py --config "configs/seg/$e.yaml" --out-dir $OUT --seg pred \
                         --name "_pred_$e"
  done
  step evaluate_encoders "$MRPROJ" scripts/evaluate.py --config configs/full_val.yaml --results $OUT
  EXTRA=(ours_pred_anyclass:ours_pred ours_gtinst_predlbl:ours_gtseg ours_gtseg:fpfh_ransac ours_gtseg:fpfh_teaser)
  for e in $ENCODERS; do
    EXTRA+=("ours_pred_$e:ours_pred" "ours_pred_$e:ours_gtseg" "ours_pred_$e:fpfh_ransac" "ours_pred_$e:fpfh_teaser")
  done
  step paired_encoders "$MRPROJ" scripts/compare_pairs.py --results $OUT --main ours_pred \
                         --against ours_gtseg fpfh_ransac fpfh_teaser --extra "${EXTRA[@]}"
  echo "[$(date '+%F %T')] done val" | tee -a "$PROG"
else
  echo "unknown stage $STAGE (tune|val)" >&2; exit 1
fi
