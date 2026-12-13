#!/usr/bin/env bash
# DAMap replacement pipeline: clean validation, RSA/ETA Blind + Dual, planning.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"

DEVICE_ID="${DEVICE_ID:-0}"
MODEL="damap"
CFG="./external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py"
CKPT="./external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth"
ATTACK_CFG="./attack_toolkit/configs/attack_cfg.yaml"
LOG="logs/damap_pipeline.log"
GT_DIR="dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds/results/planning/gt"

mkdir -p logs
exec > >(tee -a "$LOG") 2>&1

ensure_pts_bbox() {
  local dir="$1"
  if [[ -f "${dir}/nuscmap_results.json" && ! -f "${dir}/pts_bbox/nuscmap_results.json" ]]; then
    mkdir -p "${dir}/pts_bbox"
    cp "${dir}/nuscmap_results.json" "${dir}/pts_bbox/nuscmap_results.json"
  fi
}

run_plan() {
  local exp="$1" clean_dir="$2"
  shift 2
  local opts=("$@")
  ensure_pts_bbox "${exp}/results/map/clean"
  ensure_pts_bbox "${exp}/results/map/attack"
  python -u attack_toolkit/src/planners/HybridAStar_planner.py \
    --dataset asymmetric \
    --root_dir "$exp" \
    --gt_traj_dir "$GT_DIR" \
    --clean_traj_dir "$clean_dir" \
    --attack-options "${opts[@]}" \
    --collision_threshold 0.5
}

run_one() {
  local atype="$1" loss="$2" tag="$3" clean_dir="$4"
  shift 4
  local extra=("$@")
  local exp opts=(
    "attack.type=${atype}"
    "attack.loss=${loss}"
    "attack.dataset=asymmetric"
  )
  if [[ -n "$tag" ]]; then
    exp="dataset/${MODEL}/train_${atype}_${loss}_asymmetric_${tag}"
    opts+=("attack.tag=${tag}")
  else
    exp="dataset/${MODEL}/train_${atype}_${loss}_asymmetric"
    opts+=("attack.tag=")
  fi
  opts+=("${extra[@]}")

  if [[ -f "${exp}/results/map/attack/mAPs.json" && -f "${exp}/results/planning/summary.json" ]]; then
    echo "[skip] already complete: $exp"
    return
  fi

  echo "============================================================"
  echo "[RUN] DAMap ${atype}+${loss} tag=${tag:-∅} $(date)"
  echo "============================================================"
  if [[ ! -f "${exp}/results/map/attack/mAPs.json" ]]; then
    python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
      --attack_config_file "$ATTACK_CFG" \
      --attack-options "${opts[@]}" \
      --show-dir "dataset/${MODEL}" \
      --device-id "$DEVICE_ID" \
      --eval chamfer \
      --show
  else
    echo "[skip-attack] mAPs exist, planning only: $exp"
  fi

  if [[ ! -f "${exp}/results/planning/summary.json" ]]; then
    run_plan "$exp" "$clean_dir" "${opts[@]}"
  fi
  echo "[done] $exp $(date)"
}

echo "===== DAMAP PIPELINE START $(date) ====="

# Full clean baseline before expensive attacks.
CLEAN_EXP="dataset/${MODEL}/train_blind_rsa_asymmetric_clean_eval"
if [[ ! -f "${CLEAN_EXP}/results/map/clean/mAPs.json" ]]; then
  python -u -W ignore tools/attack.py "$CFG" "$CKPT" \
    --attack_config_file "$ATTACK_CFG" \
    --attack-options \
      attack.type=blind attack.loss=rsa attack.dataset=asymmetric \
      attack.tag=clean_eval \
    --show-dir "dataset/${MODEL}" \
    --device-id "$DEVICE_ID" \
    --eval chamfer \
    --eval-only
fi

python - <<'PY'
import json
from pathlib import Path
p = Path("dataset/damap/train_blind_rsa_asymmetric_clean_eval/results/map/clean/mAPs.json")
d = json.load(p.open())
score = 100.0 * d["NuscMap_chamfer/mAP"]
print(f"[validate] DAMap asymmetric clean mAP={score:.2f}")
if score < 40.0:
    raise SystemExit(f"DAMap clean mAP sanity check failed: {score:.2f} < 40.0")
PY

RSA_BLIND="dataset/${MODEL}/train_blind_rsa_asymmetric_official_ds"
RSA_CLEAN="${RSA_BLIND}/results/planning/clean"
run_one blind rsa official_ds "$RSA_CLEAN"

RSA_LOCS="${RSA_BLIND}/results/map/attack/best_attack_locs.json"
run_one invisible_dual rsa rsa_l2_touch_full "$RSA_CLEAN" \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=2" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${RSA_LOCS}"

ETA_BLIND="dataset/${MODEL}/train_blind_eta_asymmetric"
run_one blind eta "" "$RSA_CLEAN"

ETA_LOCS="${ETA_BLIND}/results/map/attack/best_attack_locs.json"
run_one invisible_dual eta ref_full_gate "$RSA_CLEAN" \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${ETA_LOCS}"

python -u tools/build_paper_tables.py
echo "===== DAMAP PIPELINE DONE $(date) ====="
