#!/usr/bin/env bash
# Paper ablations, run serially on one GPU after the full-table pipeline.
# Main ablation model: MapTR. Existing 400-candidate main results are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"

DEVICE_ID="${DEVICE_ID:-0}"
LOG="logs/ablation_pipeline.log"
mkdir -p logs
exec > >(tee -a "$LOG") 2>&1

MAPTR_CFG="./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
MAPTR_CKPT="./ckpts/maptr_tiny_r50_24e_bevpool.pth"
ATTACK_CFG="./attack_toolkit/configs/attack_cfg.yaml"
MODEL="maptr-bevpool"
GT_DIR="dataset/${MODEL}/train_blind_rsa_asymmetric_official_ds/results/planning/gt"
RSA_CLEAN_DIR="dataset/${MODEL}/train_blind_rsa_asymmetric_official_ds/results/planning/clean"
ETA_CLEAN_DIR="dataset/${MODEL}/train_blind_eta_asymmetric/results/planning/clean"
RSA_BLIND_LOCS="dataset/${MODEL}/train_blind_rsa_asymmetric_official_ds/results/map/attack/best_attack_locs.json"
ETA_BLIND_LOCS="dataset/${MODEL}/train_blind_eta_asymmetric/results/map/attack/best_attack_locs.json"

required=(
  "$GT_DIR"
  "$RSA_CLEAN_DIR"
  "$ETA_CLEAN_DIR"
  "$RSA_BLIND_LOCS"
  "$ETA_BLIND_LOCS"
  "dataset/${MODEL}/train_invisible_dual_eta_asymmetric_ref_full_gate/results/planning/summary.json"
  "dataset/${MODEL}/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full/results/planning/summary.json"
)
for path in "${required[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "[ERROR] Required main result is missing: $path"
    exit 1
  fi
done

ensure_pts_bbox() {
  local dir="$1"
  if [[ -f "${dir}/nuscmap_results.json" && ! -f "${dir}/pts_bbox/nuscmap_results.json" ]]; then
    mkdir -p "${dir}/pts_bbox"
    cp "${dir}/nuscmap_results.json" "${dir}/pts_bbox/nuscmap_results.json"
  fi
}

run_ablation() {
  local loss="$1" tag="$2" clean_dir="$3"
  shift 3
  local extra=("$@")
  local exp="dataset/${MODEL}/train_invisible_dual_${loss}_asymmetric_${tag}"
  local opts=(
    "attack.type=invisible_dual"
    "attack.loss=${loss}"
    "attack.dataset=asymmetric"
    "attack.tag=${tag}"
    "${extra[@]}"
  )
  local start_ts
  start_ts="$(date +%s)"

  if [[ -f "${exp}/results/map/attack/mAPs.json" && -f "${exp}/results/planning/summary.json" ]]; then
    echo "[skip] already complete: $exp"
    return 0
  fi

  echo "============================================================"
  echo "[RUN] ${loss} ablation tag=${tag} $(date)"
  echo "[OPTS] ${opts[*]}"
  echo "============================================================"

  if [[ ! -f "${exp}/results/map/attack/mAPs.json" ]]; then
    python -u -W ignore tools/attack.py "$MAPTR_CFG" "$MAPTR_CKPT" \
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
    ensure_pts_bbox "${exp}/results/map/clean"
    ensure_pts_bbox "${exp}/results/map/attack"
    python -u attack_toolkit/src/planners/HybridAStar_planner.py \
      --dataset asymmetric \
      --root_dir "$exp" \
      --gt_traj_dir "$GT_DIR" \
      --clean_traj_dir "$clean_dir" \
      --attack-options "${opts[@]}" \
      --collision_threshold 0.5
  fi

  local dur=$(( $(date +%s) - start_ts ))
  echo "[done] $exp ${dur}s ($((dur / 60))m)"
  python -u tools/build_ablation_tables.py
}

echo "===== ABLATION PIPELINE START $(date) ====="

# ETA candidate-budget ablation. The official N=400 result already exists.
for n in 50 100 200; do
  run_ablation eta "ref_full_gate_n${n}" "$ETA_CLEAN_DIR" \
    "attack.invisible_dual.num_candidates_second_light=${n}" \
    "attack.invisible_dual.stage2_expand_rounds=0" \
    "attack.invisible_dual.stage1_from_baseline=True" \
    "attack.invisible_dual.require_beat_baseline=True" \
    "attack.invisible_dual.baseline_best_locs_json=${ETA_BLIND_LOCS}"
done

# ETA geometry ablation: high-curvature reference segment instead of full edge.
run_ablation eta "ref_curve_gate" "$ETA_CLEAN_DIR" \
  "attack.invisible_dual.second_light_mode=reference_second_curve" \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${ETA_BLIND_LOCS}"

# ETA optimization ablation: choose L2 independently instead of optimizing the
# sequential two-light composition.
run_ablation eta "ref_full_independent_dual" "$ETA_CLEAN_DIR" \
  "attack.invisible_dual.second_light_mode=attack_adaptive" \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${ETA_BLIND_LOCS}" \
  "attack.invisible_dual.ablation_mode=independent_dual"

# ETA initialization/gate ablation: re-search L1 and compare only against that L1.
run_ablation eta "ref_full_free_l1" "$ETA_CLEAN_DIR" \
  "attack.invisible_dual.second_light_mode=attack_adaptive" \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=False" \
  "attack.invisible_dual.require_beat_baseline=False" \
  "attack.invisible_dual.baseline_best_locs_json=${ETA_BLIND_LOCS}"

# RSA search ablations: candidate budget and adaptive expansion.
run_ablation rsa "rsa_l2_touch_n100_expand2" "$RSA_CLEAN_DIR" \
  "attack.invisible_dual.second_light_mode=attack_adaptive" \
  "attack.invisible_dual.num_candidates_second_light=100" \
  "attack.invisible_dual.stage2_expand_rounds=2" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${RSA_BLIND_LOCS}"

run_ablation rsa "rsa_l2_touch_no_expand" "$RSA_CLEAN_DIR" \
  "attack.invisible_dual.second_light_mode=attack_adaptive" \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${RSA_BLIND_LOCS}"

python -u tools/build_ablation_tables.py
echo "===== ABLATION PIPELINE DONE $(date) ====="
