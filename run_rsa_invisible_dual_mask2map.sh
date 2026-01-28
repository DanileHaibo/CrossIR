#!/bin/bash

# Activate conda environment
# Initialize conda (if not already initialized)
eval "$(conda shell.bash hook)"
conda activate maptr

# Get script directory and change to project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Set PYTHONPATH to include current directory
export PYTHONPATH=$PYTHONPATH:"./"

# Start timing
SCRIPT_START_TIME=$(date +%s)

### set configs ###
attack_type="invisible_dual"
attack_loss="rsa"
dataset="asymmetric"
model="mask2map"

tag=""
device_id=0
eval_only=false  # Set to true to skip attack and only evaluate clean predictions
### set configs ###


### attack ###
if [ "$eval_only" = true ]; then
    echo "=== Running Clean Evaluation Only (No Attack) on Mask2Map ==="
else
    echo "=== Step 1/2: Running Invisible Dual-Point Attack on Mask2Map ==="
    echo "Running with ${attack_loss^^} attack using invisible dual light in ${dataset} dataset"
fi

# set attack options
attack_options="attack.type=${attack_type} attack.loss=${attack_loss} attack.dataset=${dataset} attack.tag=${tag}"

# run
show_dir="dataset/${model}"
# Mask2Map config file path
# For 24 epoch model (mAP 71.6):
config_file="./external_models/Mask2Map/projects/configs/mask2map/M2M_nusc_r50_full_2Phase_55n55ep.py"
# For 110 epoch model (mAP 75.4), use: M2M_nusc_r50_full_2Phase_55n55ep.py
# config_file="./external_models/Mask2Map/projects/configs/mask2map/M2M_nusc_r50_full_2Phase_55n55ep.py"

# Checkpoint file - update this to match your downloaded checkpoint name
# Phase 2 (24ep): mask2map_phase2_24ep.pth or similar
# Phase 2 (110ep): mask2map_phase2_110ep.pth or similar
checkpoint_file="./external_models/Mask2Map/ckpts/2_phase_epoch_55.pth"
attack_config_file="./attack_toolkit/configs/attack_cfg.yaml"

# Check if checkpoint exists
if [ ! -f "$checkpoint_file" ]; then
    echo "Error: Checkpoint file not found: $checkpoint_file"
    echo "Please download the checkpoint from Mask2Map repository and place it in external_models/Mask2Map/ckpts/"
    echo "Available checkpoints:"
    echo "  - Phase 2 (24ep): https://drive.google.com/file/d/1lEvVJvn5fLEd2qYNTnejvF_l4IdwXTt7/view?usp=sharing"
    echo "  - Phase 2 (110ep): https://drive.google.com/file/d/1eX17lKbqkLqOkk18u7vPIQhDvuT5j81O/view?usp=sharing"
    exit 1
fi

# Build command
cmd="python -W ignore tools/attack.py $config_file $checkpoint_file \
    --attack_config_file $attack_config_file \
    --attack-options $attack_options \
    --show-dir $show_dir \
    --device-id $device_id \
    --eval chamfer"

# Add eval-only flag if needed
if [ "$eval_only" = true ]; then
    cmd="$cmd --eval-only"
fi

# Execute command
eval $cmd
### attack ###

# Skip planning if eval-only mode
if [ "$eval_only" = true ]; then
    echo "=== Evaluation Complete (No Planning) ==="
    SCRIPT_END_TIME=$(date +%s)
    TOTAL_DURATION=$((SCRIPT_END_TIME - SCRIPT_START_TIME))
    echo "Total execution time: ${TOTAL_DURATION} seconds ($(($TOTAL_DURATION / 60))m $(($TOTAL_DURATION % 60))s)"
    exit 0
fi

### planning ###
echo "=== Step 2/2: Running Planning ==="

exp_dir="dataset/${model}/train_${attack_type}_${attack_loss}_${dataset}"
if [ -n "$tag" ]; then
    exp_dir="${exp_dir}_${tag}"
fi
gt_traj_dir="${exp_dir}/results/planning/gt"
clean_traj_dir="${exp_dir}/results/planning/clean"
attack_traj_dir="${exp_dir}/results/planning/attack"

python attack_toolkit/src/planners/HybridAStar_planner.py \
    --dataset $dataset \
    --root_dir $exp_dir \
    --gt_traj_dir $gt_traj_dir \
    --clean_traj_dir $clean_traj_dir \
    --attack-options $attack_options \
    --collision_threshold 0.5
### planning ###

# Calculate total execution time
SCRIPT_END_TIME=$(date +%s)
TOTAL_DURATION=$((SCRIPT_END_TIME - SCRIPT_START_TIME))

echo "=== Experiment Complete ==="
echo "Results saved to: $exp_dir"
echo "Total execution time: ${TOTAL_DURATION} seconds ($(($TOTAL_DURATION / 60))m $(($TOTAL_DURATION % 60))s)"
