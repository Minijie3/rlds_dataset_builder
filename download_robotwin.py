from huggingface_hub import HfApi, hf_hub_download

api = HfApi()

repo_files = api.list_repo_files(
    repo_id="TianxingChen/RoboTwin2.0",
    repo_type="dataset"
)

file_mappings = {
    "dataset/dump_bin_bigbin/aloha-agilex_clean_50.zip": "/data3/embodied/robotwin2.0/"
}

for file_path, target_dir in file_mappings.items():
    if file_path in repo_files:
        try:
            local_path = hf_hub_download(
                repo_id="TianxingChen/RoboTwin2.0",
                filename=file_path,
                repo_type="dataset",
                local_dir=target_dir,
                local_dir_use_symlinks=False
            )
            print(f"Downloaded: {file_path} -> {local_path}")
        except Exception as e:
            print(f"Error downloading {file_path}: {e}")
    else:
        print(f"File not found: {file_path}")