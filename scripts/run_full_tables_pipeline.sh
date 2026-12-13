#!/usr/bin/env bash
# Full paper-table pipeline (serial on one GPU):
#   1) MapTR: Blind/Dual RSA → Blind/Dual ETA
#   2) MGMap: Blind/Dual RSA → Blind/Dual ETA
#   3) DAMap: Blind/Dual RSA → Blind/Dual ETA
# Then emit LaTeX tables via tools/build_paper_tables.py
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:./"
DEVICE_ID="${DEVICE_ID:-0}"
LOG="logs/full_tables_pipeline.log"
mkdir -p logs

exec > >(tee -a "$LOG") 2>&1
echo "===== FULL TABLES PIPELINE START $(date) ====="

wait_pid_gone() {
  local pid="$1" name="$2"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi
  echo "[wait] $name pid=$pid ..."
  while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  echo "[wait] $name finished $(date)"
}

# A previous pipeline may have been stopped while its current attack was allowed
# to finish. Never duplicate that GPU job.
ACTIVE_ATTACK_PID="$(pgrep -f 'tools/attack.py' | head -1 || true)"
wait_pid_gone "${ACTIVE_ATTACK_PID:-}" "existing attack"

ensure_pts_bbox() {
  local dir="$1"
  if [[ -f "${dir}/nuscmap_results.json" && ! -f "${dir}/pts_bbox/nuscmap_results.json" ]]; then
    mkdir -p "${dir}/pts_bbox"
    cp "${dir}/nuscmap_results.json" "${dir}/pts_bbox/nuscmap_results.json"
  fi
}

run_plan() {
  local exp="$1"
  shift
  local opts=("$@")
  ensure_pts_bbox "${exp}/results/map/clean"
  ensure_pts_bbox "${exp}/results/map/attack"

  # GT trajectories are scene/goal based → reuse MapTR Blind RSA GT when available.
  # Clean trajectories depend on each model's clean map preds → keep per-exp (or sibling).
  local gt_dir clean_dir
  if [[ -d dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds/results/planning/gt ]]; then
    gt_dir="dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds/results/planning/gt"
  else
    gt_dir="${exp}/results/planning/gt"
  fi

  if [[ -d "${exp}/results/planning/clean" ]] && [[ "$(ls -A "${exp}/results/planning/clean" 2>/dev/null | wc -l)" -gt 0 ]]; then
    clean_dir="${exp}/results/planning/clean"
  else
    # Prefer any completed clean trajs under the same model root
    local model_root
    model_root="$(dirname "$exp")"
    clean_dir=""
    for cand in \
      "${model_root}/train_invisible_dual_eta_asymmetric_ref_l2/results/planning/clean" \
      "${model_root}/train_blind_eta_asymmetric/results/planning/clean" \
      "${model_root}/train_blind_rsa_asymmetric_official_ds/results/planning/clean" \
      "${model_root}/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full/results/planning/clean"
    do
      if [[ -d "$cand" ]] && [[ "$(ls -A "$cand" 2>/dev/null | wc -l)" -gt 0 ]]; then
        clean_dir="$cand"
        break
      fi
    done
    if [[ -z "$clean_dir" ]]; then
      clean_dir="${exp}/results/planning/clean"
    fi
  fi

  echo "[plan] $exp  gt=$gt_dir  clean=$clean_dir"
  python -u attack_toolkit/src/planners/HybridAStar_planner.py \
    --dataset asymmetric \
    --root_dir "$exp" \
    --gt_traj_dir "$gt_dir" \
    --clean_traj_dir "$clean_dir" \
    --attack-options "${opts[@]}" \
    --collision_threshold 0.5
}

run_one() {
  local model="$1" config="$2" ckpt="$3" atype="$4" aloss="$5" tag="$6"
  shift 6
  local extra=("$@")
  local start_ts exp opts=()
  start_ts=$(date +%s)

  opts=("attack.type=${atype}" "attack.loss=${aloss}" "attack.dataset=asymmetric")
  if [[ -n "$tag" ]]; then
    opts+=("attack.tag=${tag}")
    exp="dataset/${model}/train_${atype}_${aloss}_asymmetric_${tag}"
  else
    opts+=("attack.tag=")
    exp="dataset/${model}/train_${atype}_${aloss}_asymmetric"
  fi
  opts+=("${extra[@]}")

  if [[ -f "${exp}/results/map/attack/mAPs.json" && -f "${exp}/results/planning/summary.json" ]]; then
    echo "[skip] already complete: $exp"
    return 0
  fi

  echo "============================================================"
  echo "[RUN] model=$model ${atype}+${aloss} tag=${tag:-∅} $(date)"
  echo "============================================================"

  if [[ ! -f "${exp}/results/map/attack/mAPs.json" ]]; then
    python -u -W ignore tools/attack.py "$config" "$ckpt" \
      --attack_config_file ./attack_toolkit/configs/attack_cfg.yaml \
      --attack-options "${opts[@]}" \
      --show-dir "dataset/${model}" \
      --device-id "$DEVICE_ID" \
      --eval chamfer \
      --show
  else
    echo "[skip-attack] mAPs exist, planning only: $exp"
  fi

  if [[ ! -f "${exp}/results/planning/summary.json" ]]; then
    run_plan "$exp" "${opts[@]}"
  fi

  local dur=$(( $(date +%s) - start_ts ))
  echo "[done] $exp  ${dur}s ($((dur/60))m)"
}

# ---------- 0) wait current MapTR Dual ETA ----------
DUAL_ETA_PID="$(pgrep -f 'run_dual_eta_ref_l2.sh' | head -1 || true)"
wait_pid_gone "${DUAL_ETA_PID:-}" "MapTR Dual ETA shell"
# also wait any leftover planner/attack from that run
while pgrep -f 'train_invisible_dual_eta_asymmetric_ref_l2' >/dev/null 2>&1; do
  echo "[wait] leftover Dual ETA worker ..."; sleep 30
done
# if attack done but planning incomplete, finish planning
MAPTR_DUAL_ETA="dataset/maptr-bevpool/train_invisible_dual_eta_asymmetric_ref_l2"
if [[ -f "${MAPTR_DUAL_ETA}/results/map/attack/mAPs.json" && ! -f "${MAPTR_DUAL_ETA}/results/planning/summary.json" ]]; then
  echo "[resume] MapTR Dual ETA planning"
  run_plan "$MAPTR_DUAL_ETA" \
    attack.type=invisible_dual attack.loss=eta attack.dataset=asymmetric attack.tag=ref_l2 \
    attack.invisible_dual.stage1_from_baseline=False \
    attack.invisible_dual.require_beat_baseline=False \
    attack.invisible_dual.baseline_best_locs_json=
fi

# ---------- MapTR ----------
MAPTR_CFG="./projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py"
MAPTR_CKPT="./ckpts/maptr_tiny_r50_24e_bevpool.pth"

run_one maptr-bevpool "$MAPTR_CFG" "$MAPTR_CKPT" blind rsa official_ds
MAPTR_RSA_BLIND_LOCS="dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds/results/map/attack/best_attack_locs.json"
run_one maptr-bevpool "$MAPTR_CFG" "$MAPTR_CKPT" invisible_dual rsa rsa_l2_touch_full \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=2" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${MAPTR_RSA_BLIND_LOCS}"

# Correct ETA order: Blind first, then fix L1 to that exact Blind result and
# accept L2 only when the dual ETA loss is strictly lower.
run_one maptr-bevpool "$MAPTR_CFG" "$MAPTR_CKPT" blind eta ""
MAPTR_ETA_BLIND_LOCS="dataset/maptr-bevpool/train_blind_eta_asymmetric/results/map/attack/best_attack_locs.json"
run_one maptr-bevpool "$MAPTR_CFG" "$MAPTR_CKPT" invisible_dual eta ref_full_gate \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${MAPTR_ETA_BLIND_LOCS}"

# ---------- MGMap ----------
MG_CFG="./external_models/MGMap/projects/configs/mgmap/mgmap_cam_r50_30e.py"
MG_CKPT="./external_models/MGMap/ckpts/mgmap_cam_r50_e30.pth"

run_one mgmap "$MG_CFG" "$MG_CKPT" blind rsa official_ds

MG_BLIND_LOCS="dataset/mgmap/train_blind_rsa_asymmetric_official_ds/results/map/attack/best_attack_locs.json"
run_one mgmap "$MG_CFG" "$MG_CKPT" invisible_dual rsa rsa_l2_touch_full \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=2" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${MG_BLIND_LOCS}"

run_one mgmap "$MG_CFG" "$MG_CKPT" blind eta ""

MG_ETA_BLIND_LOCS="dataset/mgmap/train_blind_eta_asymmetric/results/map/attack/best_attack_locs.json"
run_one mgmap "$MG_CFG" "$MG_CKPT" invisible_dual eta ref_full_gate \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${MG_ETA_BLIND_LOCS}"

# ---------- DAMap ----------
DA_CFG="./external_models/DAMap/projects/configs/damap/damap_tiny_r50_24ep_asymmetric.py"
DA_CKPT="./external_models/DAMap/ckpts/damap_tiny_r50_24ep.pth"

run_one damap "$DA_CFG" "$DA_CKPT" blind rsa official_ds

DA_BLIND_LOCS="dataset/damap/train_blind_rsa_asymmetric_official_ds/results/map/attack/best_attack_locs.json"
run_one damap "$DA_CFG" "$DA_CKPT" invisible_dual rsa rsa_l2_touch_full \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=2" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${DA_BLIND_LOCS}"

run_one damap "$DA_CFG" "$DA_CKPT" blind eta ""

DA_ETA_BLIND_LOCS="dataset/damap/train_blind_eta_asymmetric/results/map/attack/best_attack_locs.json"
run_one damap "$DA_CFG" "$DA_CKPT" invisible_dual eta ref_full_gate \
  "attack.invisible_dual.num_candidates_second_light=400" \
  "attack.invisible_dual.stage2_expand_rounds=0" \
  "attack.invisible_dual.stage1_from_baseline=True" \
  "attack.invisible_dual.require_beat_baseline=True" \
  "attack.invisible_dual.baseline_best_locs_json=${DA_ETA_BLIND_LOCS}"

echo "===== BUILD TABLES $(date) ====="
python -u tools/build_paper_tables.py

echo "===== FULL TABLES PIPELINE DONE $(date) ====="
