#!/bin/bash

task_names=(
    "beat_block_hammer"
    "click_alarmclock"
    "handover_block"
    "move_playingcard_away"
    "open_laptop"
    "pick_diverse_bottles"
    "place_bread_skillet"
    "put_object_cabinet"
    "rotate_qrcode"
    "stack_blocks_two"
    "stamp_seal"
    "turn_switch"
)

DATASET_BUILDER_BASE="/data3/hj/rlds_dataset_builder"
DATA_DIR="/data3/embodied/robotwin/tensorflow_datasets"

MAX_JOBS=8

process_task() {
    local task=$1
    local gpu_id=$2
    
    echo "=========================================="
    echo "Processing task: $task on GPU $gpu_id"
    echo "=========================================="
    
    local dataset_dir="$DATASET_BUILDER_BASE/robotwin_${task}"
    
    if [ ! -d "$dataset_dir" ]; then
        echo "Warning: Dataset directory $dataset_dir does not exist, skipping..."
        return
    fi
    
    cd "$dataset_dir"
    
    CUDA_VISIBLE_DEVICES=$gpu_id tfds build \
        --data_dir="$DATA_DIR"
    
    echo "Completed task: $task on GPU $gpu_id"
    echo ""
}

current_gpu=0
for task in "${task_names[@]}"; do
    process_task "$task" $current_gpu &
    
    current_gpu=$(( (current_gpu + 1) % MAX_JOBS ))
    
    if [ $current_gpu -eq 0 ]; then
        echo "Waiting for current batch of $MAX_JOBS tasks to complete..."
        wait
        echo "Current batch completed, starting next batch..."
    fi
done

echo "Waiting for remaining tasks to complete..."
wait
echo "All tasks completed!"