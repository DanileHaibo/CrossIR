#!/usr/bin/env bash
# DAMap ETA multi-point ablation (independent top-k, k=1..5).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"

DEVICE_ID="${DEVICE_ID:-0}"
CFG="./external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py"
CKPT="./external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth"
ATTACK_CFG="./attack_toolkit/configs/attack_cfg.yaml"
LOG="logs/damap_multipoint.log"

mkdir -p logs
exec > >(tee -a "$LOG") 2>&1

echo "===== DAMAP MULTIPOINT START $(date) ====="
for k in 1 2 3 4 5; do
  tag="req_multipoint_v2_k${k}"
  exp="dataset/damap/train_invisible_dual_eta_asymmetric_${tag}"
  runtime="${exp}/results/runtime_attack_only.json"

  if [[ -f "${exp}/results/map/attack/mAPs.json" ]]; then
    echo "[skip] already complete: k=${k} ${exp}"
    continue
  fi

  echo "============================================================"
  echo "[RUN] DAMap multipoint k=${k} $(date)"
  echo "============================================================"
  start_ts="$(date +%s)"
  python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
    --attack_config_file "$ATTACK_CFG" \
    --attack-options \
      attack.type=invisible_dual \
      attack.loss=eta \
      attack.dataset=asymmetric \
      "attack.tag=${tag}" \
      attack.invisible_dual.ablation_mode=independent_topk \
      "attack.invisible_dual.ablation_num_points=${k}" \
      attack.invisible_dual.force_fill_topk=True \
      attack.invisible_dual.stage1_from_baseline=False \
      attack.invisible_dual.require_beat_baseline=False \
    --show-dir dataset/damap \
    --device-id "$DEVICE_ID" \
    --eval chamfer \
    --show
  end_ts="$(date +%s)"

  mkdir -p "$(dirname "$runtime")"
  python - "$runtime" "$start_ts" "$end_ts" "$k" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
start, end, k = map(int, sys.argv[2:])
path.write_text(json.dumps({
    "k": k,
    "duration_seconds": end - start,
    "duration_minutes": (end - start) / 60.0,
}, indent=2) + "\n")
PY
  echo "[done] DAMap multipoint k=${k} $(( (end_ts - start_ts) / 60 ))m"
done

python -u tools/analysis_tools/plot_multipoint_3models_v2.py
echo "===== DAMAP MULTIPOINT DONE $(date) ====="
