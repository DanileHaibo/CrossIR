#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
# Torch 1.9's bundled cuSPARSE cannot create a handle on the Ada GPU.
export LD_PRELOAD="/usr/local/cuda-11.3/lib64/libcusparse.so.11${LD_PRELOAD:+:$LD_PRELOAD}"
expected=77c14027f91dda5cd86a1a6eb3504806cfa9539576ba8dd700989c2956f740d2
actual=$(sha256sum ckpts/maptr_tiny_r50_24e_bevpool.pth | cut -d ' ' -f1)
if [[ "$actual" != "$expected" ]]; then
    echo 'Checkpoint SHA256 differs from the user-supplied official file' >&2
    exit 1
fi
planning_cache=dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400/q100/results/planning
for objective in rsa eta; do
    python -u tools/attack.py projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py \
      ckpts/maptr_tiny_r50_24e_bevpool.pth --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
      --attack-options attack.type=invisible_dual attack.loss="$objective" attack.dataset=asymmetric \
      attack.tag=shared_gp_k3_q400 attack.shared_gp.enabled=True attack.shared_gp.budget=400 \
      attack.shared_gp.initial=36 attack.shared_gp.seed=0 attack.shared_gp.rsa_domain_fallback=legacy \
      --show-dir dataset/maptr-bevpool --device-id "${DEVICE_ID:-0}" --seed 0 --eval chamfer
    exp="dataset/maptr-bevpool/train_invisible_dual_${objective}_asymmetric_shared_gp_k3_q400"
    for q in 100 200 400; do
      python -u attack_toolkit/src/planners/HybridAStar_planner.py --dataset asymmetric \
        --root_dir "$exp/q$q" --goal_states_dir dataset/goal_states_asymmetric_lanelet2 \
        --gt_traj_dir "$planning_cache/gt" --clean_traj_dir "$planning_cache/clean" \
        --collision_threshold 0.5 \
        --attack-options attack.type=invisible_dual attack.loss="$objective" attack.dataset=asymmetric \
        attack.tag=shared_gp_k3_q400
    done
 done
