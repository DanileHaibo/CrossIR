#!/usr/bin/env bash
# Planning for full-100 Boundary-role TwinIR tags + Shared-GP.
set -euo pipefail
cd "$(dirname "$0")/.."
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

REF="dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full/results/planning"

plan_root() {
  local loss="$1" tag="$2" root="$3"
  local nusc="${root}/results/map/attack/pts_bbox/nuscmap_results.json"
  local summary="${root}/results/planning/summary.json"
  [[ -f "$nusc" ]] || { echo "[skip] no map $root"; return 0; }
  if [[ -f "$summary" ]]; then echo "[skip] $summary"; return 0; fi
  echo "===== PLAN ${loss}/${tag} $(date -Iseconds) ====="
  rm -rf "${root}/results/planning/attack"
  python -u attack_toolkit/src/planners/HybridAStar_planner.py \
    --dataset asymmetric \
    --root_dir "$root" \
    --goal_states_dir dataset/goal_states_asymmetric_lanelet2 \
    --gt_traj_dir "$REF/gt" \
    --clean_traj_dir "$REF/clean" \
    --attack_traj_dir "${root}/results/planning/attack" \
    --collision_threshold 0.5 \
    --attack-options attack.type=invisible_dual attack.loss="$loss" \
      attack.dataset=asymmetric attack.tag="$tag"
}

for item in \
  "rsa:f100_rsa_bc" "rsa:f100_rsa_ab" "rsa:f100_rsa_bb" "rsa:f100_rsa_mp" \
  "eta:f100_eta_ab" "eta:f100_eta_bc" "eta:f100_eta_bb" "eta:f100_eta_mp"
do
  loss="${item%%:*}"; tag="${item##*:}"
  plan_root "$loss" "$tag" \
    "dataset/maptr-bevpool/train_invisible_dual_${loss}_asymmetric_${tag}"
done

for loss in rsa eta; do
  plan_root "$loss" "shared_gp_k3_q400" \
    "dataset/maptr-bevpool/train_invisible_dual_${loss}_asymmetric_shared_gp_k3_q400/q400"
done
