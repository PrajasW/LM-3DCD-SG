#!/bin/bash
# Our method with Utonia segmentation (Steps 1-3) on the full validation split (110 pairs), with every method timed
# on this node. Writes only new paths: data/pred_seg/<variant>/ (Utonia cache) and results/full_val_pred/ (+ logs);
# results/full_val is left as it is. Grouping thresholds, pred_dir and spacing come from configs/default.yaml and were
# chosen on train rooms (scripts/tune_segmentation.py) before this is run.
# Steps run one after another, on an otherwise idle node, so that the runtimes are clean:
#   tmux new -d -s predseg 'bash scripts/run_pred_seg.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
MRPROJ=${MRPROJ_PY:-$HOME/miniconda3/envs/mrproj/bin/python}
UTONIA=${UTONIA_PY:-$HOME/venvs/utonia/bin/python}
CFG=configs/full_val.yaml
OUT=results/full_val_pred
LOG=$OUT/logs
mkdir -p "$LOG"
read -r PRED_DIR SPACING < <("$MRPROJ" -c "
import sys; sys.path.insert(0, '.')
from lifelong.config import load_config
s = load_config('$CFG')['segmentation']; print(s['pred_dir'], s.get('spacing', 0.0))")

step() {  # step <name> <command...>: run, log to $LOG/<name>.log, record status and duration
  local name=$1; shift
  local t0=$SECONDS
  echo "[$(date '+%F %T')] start $name ($(hostname))" | tee -a "$LOG/progress.txt"
  if "$@" > "$LOG/$name.log" 2>&1; then s=ok; else s="FAILED (exit $?)"; fi
  echo "[$(date '+%F %T')] $s $name ($(( SECONDS - t0 )) s)" | tee -a "$LOG/progress.txt"
}

echo "[$(date '+%F %T')] config: pred_dir=$PRED_DIR spacing=$SPACING $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" \
  | tee -a "$LOG/progress.txt"
step predict       "$UTONIA" scripts/predict_utonia.py --roots data/3RScan --out "$PRED_DIR" --spacing "$SPACING" --overwrite
step seg_eval      "$MRPROJ" scripts/eval_segmentation.py --config $CFG --out $OUT
step ours_pred     "$MRPROJ" scripts/run_ours.py --config $CFG --out-dir $OUT --seg pred --name _pred
step ours_pred_any "$MRPROJ" scripts/run_ours.py --config $CFG --out-dir $OUT --seg pred --any-class --name _pred_anyclass
step ours_gtinst   "$MRPROJ" scripts/run_ours.py --config $CFG --out-dir $OUT --seg gt_inst_pred_label --name _gtinst_predlbl
step ours_gt       "$MRPROJ" scripts/run_ours.py --config $CFG --out-dir $OUT --seg gt --name _gtseg
step classical     "$MRPROJ" scripts/run_classical.py --config $CFG --out-dir $OUT
# learned baselines consume ground-truth 3DSSG graphs; their rows are reused (timed on gnode067, no segmentation)
for m in sgaligner sgpgm; do ln -sfn "../full_val/$m.jsonl" "$OUT/$m.jsonl"; done
step evaluate      "$MRPROJ" scripts/evaluate.py --config $CFG --results $OUT
step paired        "$MRPROJ" scripts/compare_pairs.py --results $OUT --main ours_pred \
                     --against ours_gtseg fpfh_ransac fpfh_teaser \
                     --extra ours_pred_anyclass:ours_pred ours_gtinst_predlbl:ours_gtseg
echo "[$(date '+%F %T')] done" | tee -a "$LOG/progress.txt"
