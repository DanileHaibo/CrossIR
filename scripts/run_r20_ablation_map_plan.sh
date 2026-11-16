#!/usr/bin/env bash
# After DAMap RSA frees the GPU: replay r20 TwinIR lights -> mAP, then Hybrid A*
# planning for all Boundary-role rows (edge / MP / Shared-GP), and rebuild the table.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if ! command -v python >/dev/null 2>&1 || [[ "$(basename "${CONDA_DEFAULT_ENV:-}")" != "maptr" ]]; then
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/anaconda3/etc/profile.d/conda.sh"
  fi
  conda activate maptr
fi
export PYTHONPATH=./
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -z "${LD_PRELOAD:-}" && -f /usr/local/cuda-11.3/lib64/libcusparse.so.11 ]]; then
  export LD_PRELOAD="/usr/local/cuda-11.3/lib64/libcusparse.so.11"
fi

REF_PLAN="dataset/maptr-bevpool/train_invisible_dual_eta_asymmetric_ref_full_gate_n200/results/planning"
CFG="projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
CKPT="ckpts/maptr_tiny_r50_24e_bevpool.pth"

EDGE_TAGS=(
  "rsa:r20_rsa_bc"
  "rsa:r20_rsa_ab"
  "rsa:r20_rsa_bb"
  "rsa:r20_rsa_mp"
  "eta:r20_eta_ab"
  "eta:r20_eta_bc"
  "eta:r20_eta_bb"
  "eta:r20_eta_mp"
)

wait_gpu_free() {
  echo "[wait] for DAMap RSA / other attack.py to finish..."
  while pgrep -af 'tools/attack.py' | grep -v grep >/dev/null; do
    sleep 60
  done
  echo "[wait] GPU free at $(date -Iseconds)"
}

replay_edge() {
  local loss="$1" tag="$2"
  local exp="dataset/maptr-bevpool/train_invisible_dual_${loss}_asymmetric_${tag}"
  echo "===== REPLAY $loss/$tag $(date -Iseconds) ====="
  python -u tools/replay_r20_fixed_lights.py \
    --exp-root "$exp" \
    --config "$CFG" \
    --checkpoint "$CKPT" \
    --device-id "${DEVICE_ID:-0}"
}

plan_exp() {
  local loss="$1" tag="$2" root_dir="$3"
  echo "===== PLAN $loss/$tag $(date -Iseconds) ====="
  rm -rf "${root_dir}/results/planning/attack"
  python -u attack_toolkit/src/planners/HybridAStar_planner.py \
    --dataset asymmetric \
    --root_dir "$root_dir" \
    --goal_states_dir dataset/goal_states_asymmetric_lanelet2 \
    --gt_traj_dir "$REF_PLAN/gt" \
    --clean_traj_dir "$REF_PLAN/clean" \
    --attack_traj_dir "${root_dir}/results/planning/attack" \
    --collision_threshold 0.5 \
    --attack-options attack.type=invisible_dual attack.loss="$loss" \
      attack.dataset=asymmetric attack.tag="$tag"
}

wait_gpu_free

for item in "${EDGE_TAGS[@]}"; do
  loss="${item%%:*}"
  tag="${item##*:}"
  replay_edge "$loss" "$tag"
  plan_exp "$loss" "$tag" \
    "dataset/maptr-bevpool/train_invisible_dual_${loss}_asymmetric_${tag}"
done

# Shared-GP r20 may already have maps; ensure planning exists.
for loss in rsa eta; do
  exp="dataset/maptr-bevpool/train_invisible_dual_${loss}_asymmetric_r20_shared_gp_k3_q400"
  if [[ ! -f "$exp/q400/results/planning/summary.json" ]]; then
    plan_exp "$loss" "r20_shared_gp_k3_q400" "$exp/q400"
  fi
done

python -u tools/aggregate_rebuttal_ablation.py
echo "===== r20 ablation map/plan DONE $(date -Iseconds) ====="
