from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader as PytorchDataLoader
from torchvision import transforms as T
import os
import random
import numpy as np

def exists(val):
    return val is not None

def identity(t, *args, **kwargs):
    return t

def pair(val):
    return val if isinstance(val, tuple) else (val, val)

class FeatureDataset(Dataset):
    def __init__(
        self,
        root_folder,
        feature_name,
        image_size,
        offset=5,
    ):
        super().__init__()
        
        self.root_folder = root_folder
        self.feature_name = feature_name
        self.image_size = image_size
        self.offset = offset
        
        # Define four subsets
        self.subsets = [
            "your subsets"
        ]
        
        # Collect all available video paths
        self.video_paths = []
        for subset in self.subsets:
            subset_path = os.path.join(root_folder, subset)
            if os.path.exists(subset_path):
                for video_folder in os.listdir(subset_path):
                    video_path = os.path.join(subset_path, video_folder)
                    if os.path.isdir(video_path):
                        self.video_paths.append(video_path)
        
        # Determine file extension and transformation based on feature name
        if feature_name.startswith('image'):
            self.file_extension = '.jpg'
            self.transform = T.Compose([
                T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
                T.Resize(image_size),
                T.ToTensor(),
            ])
            self.load_fn = lambda path: Image.open(path)
        else:
            self.file_extension = '.npy'
            self.transform = T.Compose([
                T.Lambda(lambda x: torch.from_numpy(x).float()),
                T.Lambda(lambda x: x.unsqueeze(0) if x.dim() == 2 else x),  # Add channel dimension if 2D
            ])
            self.load_fn = lambda path: np.load(path)
        
        print(f"Initialized {feature_name} dataset with {len(self.video_paths)} videos")

    def __len__(self):
        # Return a large number to ensure multiple sampling
        return 100000
    
    def __getitem__(self, index):
        try:
            # Randomly select a video
            video_path = random.choice(self.video_paths)
            
            # Get all files of this feature in the video
            feature_files = []
            for file in os.listdir(video_path):
                if "wrist" in self.feature_name:
                    if file.startswith(self.feature_name) and file.endswith(self.file_extension):
                        feature_files.append(file)
                else:
                    if file.startswith(self.feature_name) and not "wrist" in file and file.endswith(self.file_extension):
                        feature_files.append(file)
            
            if len(feature_files) < 2:
                return self.__getitem__(index + 1)
            
            # Sort by frame number
            feature_files = sorted(feature_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))
            
            # Randomly select starting frame
            first_frame_idx = random.randint(0, len(feature_files) - self.offset - 1)
            second_frame_idx = first_frame_idx + self.offset
            
            # Build file paths
            first_file = feature_files[first_frame_idx]
            second_file = feature_files[second_frame_idx]
            
            first_path = os.path.join(video_path, first_file)
            second_path = os.path.join(video_path, second_file)
            
            # Load data
            first_data = self.load_fn(first_path)
            second_data = self.load_fn(second_path)
            
            # Apply transformation
            first_tensor = self.transform(first_data)
            second_tensor = self.transform(second_data)
            
            # Combine into sequence (C, 2, H, W) or similar format
            if first_tensor.dim() == 3:  # Image data (C, H, W)
                first_tensor = first_tensor.unsqueeze(1)  # (C, 1, H, W)
                second_tensor = second_tensor.unsqueeze(1)  # (C, 1, H, W)
                sequence = torch.cat([first_tensor, second_tensor], dim=1)  # (C, 2, H, W)
            else:  # Other data
                sequence = torch.stack([first_tensor, second_tensor], dim=1)
            
            return sequence
            
        except Exception as e:
            print(f"Error in {self.feature_name} dataset at index {index}: {e}")
            return self.__getitem__((index + 1) % len(self.video_paths))

class MultiFeatureDataLoader:
    def __init__(self, root_folder, image_size, batch_size, offset=5, num_workers=0):
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Create feature datasets
        feature_names = ['image', 'depth', 'sam', 'image_wrist', 'image_wrist', 'depth_wrist', 'depth_wrist', 'sam_wrist', 'sam_wrist']
        # feature_names = ['image', 'depth', 'sam', 'image_left_wrist', 'image_right_wrist', 'depth_left_wrist', 'depth_right_wrist', 'sam_left_wrist', 'sam_right_wrist']
        self.datasets = {
            feature: FeatureDataset(root_folder, feature, image_size, offset)
            for feature in feature_names
        }
        
        # Create DataLoader for each dataset
        self.dataloaders = {
            feature: PytorchDataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                drop_last=True
            )
            for feature, dataset in self.datasets.items()
        }
        
        # Create iterators for data loaders
        self.iterators = {
            feature: iter(dataloader)
            for feature, dataloader in self.dataloaders.items()
        }
    
    def __iter__(self):
        return self
    
    def __next__(self):
        feature = random.choice(list(self.datasets.keys()))
        
        try:
            batch = next(self.iterators[feature])
            return feature, batch
        except StopIteration:
            self.iterators[feature] = iter(self.dataloaders[feature])
            batch = next(self.iterators[feature])
            return feature, batch
    
    def __len__(self):
        return sum(len(dataloader) for dataloader in self.dataloaders.values()) // len(self.dataloaders)


if __name__ == "__main__":
    dataloader = MultiFeatureDataLoader(
        root_folder="/data3/embodied/libero_hdf5/lapa",
        image_size=(256, 256),
        batch_size=16,
        offset=8,
        num_workers=4
    )
    
    for i, (feature_name, batch) in enumerate(dataloader):
        print(f"Batch {i}: Feature={feature_name}, Shape={batch.shape}")
        
        if i >= 50:
            break