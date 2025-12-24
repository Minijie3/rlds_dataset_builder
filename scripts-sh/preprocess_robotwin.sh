!/bin/bash

task_names=(
    "dump_bin_bigbin"
)

base_dataset_path="/data3/embodied/robotwin2.0/dataset"
base_out_dir="/data3/embodied/robotwin2.0/preprocessed"

for task in "${task_names[@]}"
do
    command="python experiments/robot/robotwin/preprocess_data.py \
        --dataset_path $base_dataset_path/$task/aloha-agilex_clean_50/data \
        --out_base_dir $base_out_dir/$task \
        --percent_val 0 \
        --instruction_dir $base_dataset_path/$task/aloha-agilex_clean_50/instructions"

    echo "Executing command: $command"

    eval $command

    if [ $? -eq 0 ]; then
        echo "Command for task $task executed successfully."
    else
        echo "Command for task $task failed."
        exit 1
    fi
done

echo "All tasks completed."