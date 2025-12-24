#!/bin/bash

task_names=(
    "libero_object"
    "libero_spatial"
    "libero_goal"
    "libero_10"
)

input_base="/data3/embodied/robotwin2.0/preprocessed"
output_base="/data3/embodied/robotwin2.0/lapa"

MAX_JOBS=8

process_task() {
    local task=$1
    local gpu_id=$2
    
    echo "=========================================="
    echo "Processing task: $task on GPU $gpu_id"
    echo "=========================================="
    
    local input_path="$input_base/$task"
    local output_path="$output_base/$task"
    
    if [ ! -d "$input_path" ]; then
        echo "Warning: Input path $input_path does not exist, skipping..."
        return
    fi
    
    mkdir -p "$output_path"
    
    CUDA_VISIBLE_DEVICES=$gpu_id python lapa_libero.py \
        --input_base_path "$input_path" \
        --output_base_path "$output_path"
    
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