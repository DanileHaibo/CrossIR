#!/usr/bin/env bash
# MapTR Invisible Dual ETA (strict Blind gate)
# L1: fixed from the corresponding Blind ETA optimum
# L2: any point on the complete scene reference edge
# Output: dataset/maptr-bevpool/train_invisible_dual_eta_asymmetric_ref_full_gate
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"

SCRIPT_START_TIME=$(date +%s)

attack_type="invisible_dual"
attack_loss="eta"
dataset="asymmetric"
model="maptr-bevpool"
tag="ref_full_gate"
device_id="${DEVICE_ID:-0}"

# The corrected Dual ETA requires the corresponding Blind ETA result.
blind_eta="dataset/${model}/train_blind_eta_asymmetric"
blind_locs="${blind_eta}/results/map/attack/best_attack_locs.json"
if [[ ! -f "$blind_locs" ]]; then
  echo "ERROR: missing Blind ETA locations: $blind_locs"
  exit 1
fi
gt_traj="${blind_eta}/results/planning/gt"
clean_traj="${blind_eta}/results/planning/clean"

attack_options="attack.type=${attack_type} attack.loss=${attack_loss} attack.dataset=${dataset} attack.tag=${tag} attack.invisible_dual.num_candidates_second_light=400 attack.invisible_dual.stage2_expand_rounds=0 attack.invisible_dual.stage1_from_baseline=True attack.invisible_dual.require_beat_baseline=True attack.invisible_dual.baseline_best_locs_json=${blind_locs}"
show_dir="dataset/${model}"
config_file="./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
checkpoint_file="./ckpts/maptr_tiny_r50_24e_bevpool.pth"
attack_config_file="./attack_toolkit/configs/attack_cfg.yaml"
exp_dir="dataset/${model}/train_${attack_type}_${attack_loss}_${dataset}_${tag}"

mkdir -p logs
echo "=== Step 1/2: Dual ETA full-reference + Blind gate (tag=${tag}) $(date) ==="
python -u -W ignore tools/attack.py "$config_file" "$checkpoint_file" \
  --attack_config_file "$attack_config_file" \
  --attack-options $attack_options \
  --show-dir "$show_dir" \
  --device-id "$device_id" \
  --eval chamfer \
  --show

echo "=== Step 2/2: Planning $(date) ==="
plan_args=(
  --dataset "$dataset"
  --root_dir "$exp_dir"
  --attack-options $attack_options
  --collision_threshold 0.5
)
if [[ -d "$gt_traj" && -d "$clean_traj" ]]; then
  plan_args+=(--gt_traj_dir "$gt_traj" --clean_traj_dir "$clean_traj")
else
  plan_args+=(
    --gt_traj_dir "${exp_dir}/results/planning/gt"
    --clean_traj_dir "${exp_dir}/results/planning/clean"
  )
fi

python -u attack_toolkit/src/planners/HybridAStar_planner.py "${plan_args[@]}"

SCRIPT_END_TIME=$(date +%s)
TOTAL_DURATION=$((SCRIPT_END_TIME - SCRIPT_START_TIME))
echo "=== Done Dual ETA ref_full_gate $(date) ==="
echo "Results: $exp_dir"
if [[ -f "${exp_dir}/results/map/attack/mAPs.json" ]]; then
  python3 - <<PY
import json
p="${exp_dir}/results/map/attack/mAPs.json"
d=json.load(open(p))
print(f"Attack mAP={d['NuscMap_chamfer/mAP']*100:.2f}")
PY
fi
if [[ -f "${exp_dir}/results/planning/summary.json" ]]; then
  python3 - <<PY
import json
d=json.load(open("${exp_dir}/results/planning/summary.json"))
ugr=d["unreachable_goal_rate"]; uptr=d["unsafe_planned_trajectory_rate"]
print(f"UGR {ugr['clean']*100:.0f}%->{ugr['attack']*100:.0f}% | UPTR {uptr['clean']*100:.0f}%->{uptr['attack']*100:.0f}%")
PY
fi
echo "Elapsed: ${TOTAL_DURATION}s ($((TOTAL_DURATION / 60))m $((TOTAL_DURATION % 60))s)"
