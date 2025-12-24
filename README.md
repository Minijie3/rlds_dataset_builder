# Preparation

## Dynamic Region Extraction
Install [CoTracker](https://github.com/facebookresearch/co-tracker.git). Then, download the [CoTracker checkpoint](https://huggingface.co/facebook/cotracker3/blob/main/scaled_offline.pth) and place it in `./co-tracker/checkpoints/`.

## Depth Features
Install [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). Download the [Depth Anything V2 checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth) and place it in `./segment-anything/ckpts/`.

## SAM Features
Install [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything). Download the [SAM checkpoint](https://huggingface.co/datasets/Gourieff/ReActor/blob/main/models/sams/sam_vit_b_01ec64.pth) and place it in `./`.

## World Knowledge Variation Codebook
Install [LAPA](https://github.com/LatentActionPretraining/LAPA). Then, replace the `laq` folder in the LAPA repository with the [`laq` folder](./laq) from this repository.

# Installation
First create a conda environment using the provided `environment_ubuntu.yml` file:

```bash
conda env create -f environment_ubuntu.yml
```

If you want to manually create an environment, the key packages to install are `tensorflow`, `tensorflow_datasets`, `tensorflow_hub`, `apache_beam`, `matplotlib`, `plotly` and `wandb`.

Install the same versions of `torch` and `torchvision` as used in the main model training environment. Note that this may upgrade the `numpy` version, which could cause compatibility issues. To prevent this, downgrade **numpy to version 1.24.3** after installing PyTorch and TorchVision.

Additionally, install the LAQ package in development mode:

```bash
cd LAPA/laq
pip install -e .
```

# LIBERO Processing

We assume you have already downloaded the original LIBERO dataset in HDF5 format from the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/README.md?plain=1#Dataset). We recommend running the provided [script](experiments/robot/libero/regenerate_libero_dataset.py) to generate the modified datasets in raw HDF5 format.

## LAQ Training

The raw LIBERO data needs to be converted into the format required for LAQ training. For example, for the LIBERO Goal subset:

```bash
CUDA_VISIBLE_DEVICES=0 python lapa_data_process.py \
 --input_base_path /data3/embodied/libero_hdf5/libero_10 \
 --output_base_path /data3/embodied/libero_hdf5/lapa/libero_10
```
You can also use this [script](./scripts-sh/laq_libero.sh) to process all four subsets of LIBERO simultaneously.

Next, modify the training settings in ```./LAPA/laq/train_sthv2.py```. For LIBERO, we use the following configuration:

```python
laq = LatentActionQuantization(
    dim = 1024,
    quant_dim=32,
    codebook_size = 8,
    image_size = 256, # 224 for depth
    patch_size = 32,
    spatial_depth = 8, #8
    temporal_depth = 8, #8
    dim_head = 64,
    heads = 16,
    code_seq_len=4,
).cuda()

trainer = LAQTrainer(
    laq,
    folder = "/data3/embodied/libero_hdf5/lapa",
    offsets = 8,
    batch_size = 64,
    grad_accum_every = 1,
    train_on_images = False, 
    use_ema = False,          
    num_train_steps = 100005,
    results_folder='libero',
    # results_folder='libero_depth',
    # results_folder='libero_sam',
    lr=1e-4,
    save_model_every=5000,
    save_results_every=5000,
)
```

Note: Modify line 34 in ```./LAPA/laq/laq_model/data.py``` to include the LIBERO subsets you used for training. Optionally, you can also modify the ```feature_names``` on line 131 to specify which world knowledge features to use for training (We recommend training separate LAQ models for each of the three world knowledge types). During training, we visualize one type of world knowledge at each checkpoint save to help monitor the training progress.

After completing the above preparations, start the LAQ training:

```bash
accelerate launch train_sthv2.py
```

## Data Processing
Ensure that the model checkpoint path in ```utils.py``` matches your local path, and that the LAQ model settings align with your training configuration. For LIBERO, all input images need to be flipped (the [::-1, ::-1]  in the code — this is due to an inherent issue in the original LIBERO dataset). If you want to verify your settings, you can use a random image(e.g., ```./random_image.png```) from the original dataset and run ```visualize.py``` to to check.

Then, convert the LIBERO data to RLDS format. For the LIBERO Goal subset:

```bash
cd /data3/hj/rlds_dataset_builder/LIBERO_Goal
CUDA_VISIBLE_DEVICES=0 tfds build --data_dir /data3/embodied/modified_libero_rlds_feats/tensorflow_datasets
```

You can also use this [script](./scripts-sh/libero_build.sh) to process all four subsets of LIBERO simultaneously. You can run `verify.py` to verify the correctness of the data transformation.

# RoboTwin2.0 Processing
Run `./download_robotwin.py` to download the desired tasks. Use the script `preprocess_robotwin.sh` to preprocess the downloaded data. The processed dataset will be organized as follows:

```text
/PATH/TO/PREPROCESSED_DATASETS/dataset_name/
    - train/
        - episode_0.hdf5
        - episode_1.hdf5
        - ...
        - episode_M.hdf5
    - val/
        - episode_0.hdf5
        - episode_1.hdf5
        - ...
        - episode_K.hdf5
```

The steps for LAQ training and conversion to RLDS format are similar to those for LIBERO. Also remember to check that your model settings, paths, etc., are correct.
**Important:** For RoboTwin2.0, remember to **remove the image flipping** (i.e., the `[::-1, ::-1]` operation) in `utils.py`, as it is not required for this dataset.

The configuration we used to train LAQ of RoboTwin:

```python
laq = LatentActionQuantization(
    dim = 1024,
    quant_dim=32,
    codebook_size = 8,
    image_size = 224, # 256 for sam
    patch_size = 32,
    spatial_depth = 8, #8
    temporal_depth = 8, #8
    dim_head = 64,
    heads = 16,
    code_seq_len=4,
).cuda()

trainer = LAQTrainer(
    laq,
    folder = "/data3/embodied/robotwin2.0/lapa",
    offsets = 25,
    batch_size = 64,
    grad_accum_every = 1,
    train_on_images = False, 
    use_ema = False,          
    num_train_steps = 100005,
    results_folder='robotwin',
    # results_folder='robotwin_depth',
    # results_folder='robotwin_sam',
    lr=1e-4,
    save_model_every=5000,
    save_results_every=5000,
)
```