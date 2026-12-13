#!/usr/bin/env bash
# MapTR Invisible Dual RSA (L2 on RSA-straight touched edge, else on GT line)
# Requires Blind official_ds best_attack_locs.json (stage1_from_baseline + require_beat_baseline)
# Output: dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full
# Attack mAP ≈ 38.14 ; UGR 27% → 50%
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"

SCRIPT_START_TIME=$(date +%s)

attack_type="invisible_dual"
attack_loss="rsa"
dataset="asymmetric"
model="maptr-bevpool"
tag="rsa_l2_touch_full"
device_id="${DEVICE_ID:-0}"

blind_exp="dataset/${model}/train_blind_rsa_asymmetric_official_ds"
blind_locs="${blind_exp}/results/map/attack/best_attack_locs.json"
if [[ ! -f "$blind_locs" ]]; then
  echo "ERROR: missing Blind baseline locs: $blind_locs"
  echo "Run ./run_rsa_blind_official_ds.sh first."
  exit 1
fi

attack_options="attack.type=${attack_type} attack.loss=${attack_loss} attack.dataset=${dataset} attack.tag=${tag} attack.invisible_dual.num_candidates_second_light=400 attack.invisible_dual.stage2_expand_rounds=2"
show_dir="dataset/${model}"
config_file="./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
checkpoint_file="./ckpts/maptr_tiny_r50_24e_bevpool.pth"
attack_config_file="./attack_toolkit/configs/attack_cfg.yaml"
exp_dir="dataset/${model}/train_${attack_type}_${attack_loss}_${dataset}_${tag}"

echo "=== Step 1/2: Dual RSA L2-touch (tag=${tag}) ==="
python -W ignore tools/attack.py "$config_file" "$checkpoint_file" \
  --attack_config_file "$attack_config_file" \
  --attack-options $attack_options \
  --show-dir "$show_dir" \
  --device-id "$device_id" \
  --eval chamfer \
  --show

echo "=== Step 2/2: Planning (reuse Blind gt/clean trajs) ==="
python attack_toolkit/src/planners/HybridAStar_planner.py \
  --dataset "$dataset" \
  --root_dir "$exp_dir" \
  --gt_traj_dir "${blind_exp}/results/planning/gt" \
  --clean_traj_dir "${blind_exp}/results/planning/clean" \
  --attack-options $attack_options \
  --collision_threshold 0.5

SCRIPT_END_TIME=$(date +%s)
TOTAL_DURATION=$((SCRIPT_END_TIME - SCRIPT_START_TIME))
echo "=== Done Dual rsa_l2_touch_full ==="
echo "Results: $exp_dir"
echo "Elapsed: ${TOTAL_DURATION}s ($((TOTAL_DURATION / 60))m $((TOTAL_DURATION % 60))s)"
