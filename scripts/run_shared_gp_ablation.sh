#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
objective=$1
cap=$2
tag=$3
output=$4
export PYTHONPATH="${PYTHONPATH:-}:./"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_PRELOAD="/usr/local/cuda-11.3/lib64/libcusparse.so.11${LD_PRELOAD:+:$LD_PRELOAD}"
extras=()
if [[ "$objective" == rsa ]]; then
  extras+=(attack.shared_gp.rsa_loss=ego_connectivity_v1
    attack.shared_gp.rsa_clean_reference=dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400)
fi
python -u tools/attack.py projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py \
 ckpts/maptr_tiny_r50_24e_bevpool.pth --attack_config_file attack_toolkit/configs/attack_cfg.yaml \
 --attack-options attack.type=invisible_dual attack.loss="$objective" attack.dataset=asymmetric \
 attack.tag="$tag" attack.shared_gp.enabled=True attack.shared_gp.budget=400 \
 attack.shared_gp.initial=36 attack.shared_gp.seed=0 attack.shared_gp.max_points="$cap" \
 attack.shared_gp.rsa_domain_fallback=legacy attack.shared_gp.integration_probe=True "${extras[@]}" \
 --show-dir "$output" --device-id 0 --seed 0 --eval chamfer
