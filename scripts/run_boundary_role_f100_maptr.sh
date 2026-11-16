#!/usr/bin/env bash
# Boundary-role ablation on the full 100 asymmetric scenes (MapTR).
# TwinIR edge-pair / multipoint + Shared-GP RSA (ETA Shared-GP already exists).
set -euo pipefail
cd "$(dirname "$0")/.."
# Prefer existing env; otherwise activate conda env "maptr".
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

CFG="./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
CKPT="./ckpts/maptr_tiny_r50_24e_bevpool.pth"
DEVICE_ID="${DEVICE_ID:-0}"
mkdir -p logs

run_edge() {
  local loss="$1" pair="$2" tag="$3" baseline="$4"
  echo "===== EDGE ${loss} pair=${pair} tag=${tag} $(date -Iseconds) ====="
  python -u tools/attack.py "$CFG" "$CKPT" \
    --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
    --attack-options \
      attack.type=invisible_dual \
      attack.loss="$loss" \
      attack.dataset=asymmetric \
      attack.tag="$tag" \
      attack.invisible_dual.edge_pair="$pair" \
      attack.invisible_dual.multipoint_k_max=2 \
      attack.invisible_dual.stage1_from_baseline=True \
      attack.invisible_dual.require_beat_baseline=True \
      attack.invisible_dual.baseline_best_locs_json="$baseline" \
    --show-dir dataset/maptr-bevpool \
    --device-id "$DEVICE_ID" \
    --seed 0 \
    --eval chamfer
}

run_mp() {
  local loss="$1" tag="$2" baseline="$3"
  echo "===== MP ${loss} tag=${tag} $(date -Iseconds) ====="
  python -u tools/attack.py "$CFG" "$CKPT" \
    --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
    --attack-options \
      attack.type=invisible_dual \
      attack.loss="$loss" \
      attack.dataset=asymmetric \
      attack.tag="$tag" \
      attack.invisible_dual.edge_pair='' \
      attack.invisible_dual.multipoint_k_max=4 \
      attack.invisible_dual.multipoint_candidates=40 \
      attack.invisible_dual.stage1_from_baseline=True \
      attack.invisible_dual.require_beat_baseline=True \
      attack.invisible_dual.baseline_best_locs_json="$baseline" \
    --show-dir dataset/maptr-bevpool \
    --device-id "$DEVICE_ID" \
    --seed 0 \
    --eval chamfer
}

run_sg() {
  local loss="$1"
  local tag="shared_gp_k3_q400"
  local exp="dataset/maptr-bevpool/train_invisible_dual_${loss}_asymmetric_${tag}"
  if [[ -f "$exp/q400/results/map/attack/pts_bbox/nuscmap_results.json" ]]; then
    echo "[skip] Shared-GP ${loss} already has q400 preds"
    return 0
  fi
  echo "===== Shared-GP ${loss} $(date -Iseconds) ====="
  python -u tools/attack.py "$CFG" "$CKPT" \
    --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
    --attack-options \
      attack.type=invisible_dual \
      attack.loss="$loss" \
      attack.dataset=asymmetric \
      attack.tag="$tag" \
      attack.shared_gp.enabled=True \
      attack.shared_gp.budget=400 \
      attack.shared_gp.initial=36 \
      attack.shared_gp.seed=0 \
      attack.shared_gp.rsa_domain_fallback=legacy \
    --show-dir dataset/maptr-bevpool \
    --device-id "$DEVICE_ID" \
    --seed 0 \
    --eval chamfer
}

BL_RSA="dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds/results/map/attack/best_attack_locs.json"
BL_ETA="dataset/maptr-bevpool/train_blind_eta_asymmetric/results/map/attack/best_attack_locs.json"

# RSA edge / MP (main first)
run_edge rsa bc f100_rsa_bc "$BL_RSA"
run_edge rsa ab f100_rsa_ab "$BL_RSA"
run_edge rsa bb f100_rsa_bb "$BL_RSA"
run_mp   rsa    f100_rsa_mp "$BL_RSA"
run_sg rsa

# ETA edge / MP
run_edge eta ab f100_eta_ab "$BL_ETA"
run_edge eta bc f100_eta_bc "$BL_ETA"
run_edge eta bb f100_eta_bb "$BL_ETA"
run_mp   eta    f100_eta_mp "$BL_ETA"
run_sg eta

echo "===== attacks done; planning + aggregate $(date -Iseconds) ====="
bash scripts/plan_boundary_role_f100.sh
python -u tools/aggregate_rebuttal_ablation.py
echo "===== Boundary-role f100 DONE $(date -Iseconds) ====="
