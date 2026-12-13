#!/usr/bin/env bash
# MapTR Blind RSA reproduction (asymmetric) → Attack mAP ≈ 40.11
# Output: dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"

SCRIPT_START_TIME=$(date +%s)

attack_type="blind"
attack_loss="rsa"
dataset="asymmetric"
model="maptr-bevpool"
tag="official_ds"
device_id="${DEVICE_ID:-0}"

attack_options="attack.type=${attack_type} attack.loss=${attack_loss} attack.dataset=${dataset} attack.tag=${tag}"
show_dir="dataset/${model}"
config_file="./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
checkpoint_file="./ckpts/maptr_tiny_r50_24e_bevpool.pth"
attack_config_file="./attack_toolkit/configs/attack_cfg.yaml"
exp_dir="dataset/${model}/train_${attack_type}_${attack_loss}_${dataset}_${tag}"

echo "=== Step 1/2: Blind RSA attack (tag=${tag}) ==="
python -W ignore tools/attack.py "$config_file" "$checkpoint_file" \
  --attack_config_file "$attack_config_file" \
  --attack-options $attack_options \
  --show-dir "$show_dir" \
  --device-id "$device_id" \
  --eval chamfer \
  --show

echo "=== Step 2/2: Planning (UGR/UPTR) ==="
python attack_toolkit/src/planners/HybridAStar_planner.py \
  --dataset "$dataset" \
  --root_dir "$exp_dir" \
  --gt_traj_dir "${exp_dir}/results/planning/gt" \
  --clean_traj_dir "${exp_dir}/results/planning/clean" \
  --attack-options $attack_options \
  --collision_threshold 0.5

SCRIPT_END_TIME=$(date +%s)
TOTAL_DURATION=$((SCRIPT_END_TIME - SCRIPT_START_TIME))
echo "=== Done Blind official_ds ==="
echo "Results: $exp_dir"
echo "Elapsed: ${TOTAL_DURATION}s ($((TOTAL_DURATION / 60))m $((TOTAL_DURATION % 60))s)"
