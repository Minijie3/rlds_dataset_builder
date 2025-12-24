import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Import feature extraction functions
from LIBERO_Goal.LIBERO_Goal_dataset_builder import extract_tracks_for_episode, extract_sam_features, extract_depth_features, extract_laq_features

def generate_masks(tracks_tensor):
    """Generate masks from tracks tensor"""
    tracks_tensor = torch.from_numpy(tracks_tensor)
    B, HW, C = tracks_tensor.shape
    H = W = int(HW ** 0.5)
    
    # Reshape and pool
    tracks_reshaped = tracks_tensor.reshape(B, H, W, C).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(tracks_reshaped, kernel_size=2, stride=2)
    
    # Calculate mask
    norm = torch.norm(pooled, dim=1)
    mask = (norm > 1.0).unsqueeze(1).float()
    dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    
    # Reshape to appropriate shape
    h2, w2 = pooled.shape[2], pooled.shape[3]
    return dilated.reshape(B, 1, h2 * w2, 1)

def apply_track_mask_to_image(image, tracks):
    """Apply track-based mask to image"""
    # Generate mask from tracks
    mask_tensor = generate_masks(tracks)
    
    # Convert mask to numpy and resize to match image
    B, _, HW, _ = mask_tensor.shape
    H_mask = W_mask = int(HW ** 0.5)
    mask_np = mask_tensor[0, 0, :, 0].reshape(H_mask, W_mask).detach().cpu().numpy()
    
    # Resize mask to match original image size
    h_orig, w_orig = image.shape[:2]
    mask_resized = cv2.resize(mask_np, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    
    # Apply mask to image - set non-masked areas to gray instead of black
    mask_bool = mask_resized > 0.5
    masked_image = image.copy()
    gray_value = 128  # Medium gray
    masked_image[~mask_bool] = gray_value  # Set non-masked areas to gray
    
    return masked_image, mask_resized

def apply_sam_mask_to_image(image, masks_list):
    """Apply SAM mask to image"""
    if len(masks_list) == 0:
        return image, np.zeros(image.shape[:2])
    
    # Use the first mask for simplicity
    sam_mask = masks_list['segmentation']
    
    # Resize SAM mask to match image if needed
    if sam_mask.shape != image.shape[:2]:
        sam_mask = cv2.resize(sam_mask.astype(np.uint8), 
                             (image.shape[1], image.shape[0]), 
                             interpolation=cv2.INTER_NEAREST)
        sam_mask = sam_mask.astype(bool)
    
    # Apply SAM mask to image
    sam_masked_image = image.copy()
    sam_masked_image[~sam_mask] = 0  # Set non-masked areas to black
    
    return sam_masked_image, sam_mask

def test_feature_extraction(image_path1, image_path2):
    """Test feature extraction with two different images"""
    
    # Read both images
    image1 = cv2.imread(image_path1)
    image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    
    image2 = cv2.imread(image_path2)
    image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)
    
    print(f"First image size: {image1.shape}")
    print(f"Second image size: {image2.shape}")
    
    # Create sequence: first 7 frames are image1, last 3 frames are image2
    images = [image1] * 7 + [image2] * 3
    
    # Test track extraction
    print("Extracting track features...")
    tracks, visibility = extract_tracks_for_episode(images, frame_gap=8, patch_size=8)
    print(f"Track feature shape: {tracks.shape}")
    print(f"Visibility feature shape: {visibility.shape}")
    
    # Apply track mask to first image
    track_masked_image1, track_mask1 = apply_track_mask_to_image(image1, tracks[0:1])  # Use first frame tracks
    
    # Test SAM features on first image
    print("Extracting SAM features...")
    sam_features, masks_list = extract_sam_features([image1])  # Single image
    print(f"SAM feature shape: {sam_features.shape}")
    print(f"Number of masks generated: {len(masks_list[0])}")
    
    # Apply SAM mask to first image
    sam_masked_image1, sam_mask1 = apply_sam_mask_to_image(image1, masks_list[0])
    
    # Test depth features on first image
    print("Extracting depth features...")
    depth_features = extract_depth_features([image1])  # Single image
    print(f"Depth feature shape: {depth_features.shape}")
    
    # Test LAQ features for different modalities
    print("\nExtracting LAQ features...")
    
    # LAQ for image features
    print("Extracting LAQ image features...")
    laq_image_features = extract_laq_features(images, feature_type='image')
    print(f"LAQ image features shape: {laq_image_features.shape}")
    
    # LAQ for depth features
    print("Extracting LAQ depth features...")
    depth_features_all = extract_depth_features(images)
    laq_depth_features = extract_laq_features(depth_features_all, feature_type='depth')
    print(f"LAQ depth features shape: {laq_depth_features.shape}")
    
    # LAQ for SAM features
    print("Extracting LAQ SAM features...")
    sam_features_all, _ = extract_sam_features(images)
    laq_sam_features = extract_laq_features(sam_features_all, feature_type='sam')
    print(f"LAQ SAM features shape: {laq_sam_features.shape}")
    
    return {
        'image1': image1,
        'image2': image2,
        'track_masked_image': track_masked_image1,
        'track_mask': track_mask1,
        'sam_masked_image': sam_masked_image1,
        'sam_mask': sam_mask1,
        'depth_features': depth_features,
        'tracks': tracks,
        'visibility': visibility,
        'sam_features': sam_features,
        'masks': masks_list,
        'laq_image_features': laq_image_features,
        'laq_depth_features': laq_depth_features,
        'laq_sam_features': laq_sam_features
    }

def save_individual_images(results, save_prefix):
    """Save individual images for each visualization component"""
    
    image1 = results['image1']
    track_masked_image = results['track_masked_image']
    sam_masked_image = results['sam_masked_image']
    tracks = results['tracks']
    visibility = results['visibility']
    masks = results['masks']
    depth_features = results['depth_features']
    
    # 1. Original Image
    original_path = f"{save_prefix}_original.jpg"
    noise_level = 0.1 * np.std(image1)
    image1_uint8 = image1 + noise_level * np.random.normal(0, 1, image1.shape)

    image1_uint8 = np.clip(image1_uint8, 0, 255).astype(np.uint8)
    cv2.imwrite(original_path, cv2.cvtColor(image1_uint8, cv2.COLOR_RGB2BGR))
    print(f"Saved original image: {original_path}")
    
    # 2. Optical Flow Tracks
    tracks_image = Image.fromarray(image1).resize((224, 224), resample=Image.BICUBIC)
    tracks_image = np.array(tracks_image)
    
    # Convert to RGB for drawing
    if len(tracks_image.shape) == 2:
        tracks_image = cv2.cvtColor(tracks_image, cv2.COLOR_GRAY2RGB)
    elif tracks_image.shape[2] == 1:
        tracks_image = cv2.cvtColor(tracks_image, cv2.COLOR_GRAY2RGB)
    
    last_frame_tracks = tracks[0]
    for i, (dx, dy) in enumerate(last_frame_tracks):
        if i % 5 == 0:
            x = (i % 28) * 8 + 4
            y = (i // 28) * 8 + 4
            cv2.arrowedLine(tracks_image, 
                           (int(x), int(y)), 
                           (int(x + dx), int(y + dy)), 
                           (255, 0, 0), 2, tipLength=0.3)
    
    tracks_path = f"{save_prefix}_optical_flow_tracks.jpg"
    cv2.imwrite(tracks_path, cv2.cvtColor(tracks_image, cv2.COLOR_RGB2BGR))
    print(f"Saved optical flow tracks: {tracks_path}")
    
    # 3. Track-Masked Image
    track_masked_path = f"{save_prefix}_track_masked.jpg"
    cv2.imwrite(track_masked_path, cv2.cvtColor(track_masked_image, cv2.COLOR_RGB2BGR))
    print(f"Saved track-masked image: {track_masked_path}")
    
    # 4. Track Mask
    track_mask_path = f"{save_prefix}_track_mask.jpg"
    track_mask_uint8 = (results['track_mask'] * 255).astype(np.uint8)
    cv2.imwrite(track_mask_path, track_mask_uint8)
    print(f"Saved track mask: {track_mask_path}")
    
    # 5. Visibility Heatmap
    last_frame_visibility = visibility[-1].reshape(28, 28)
    visibility_normalized = cv2.normalize(last_frame_visibility, None, 0, 255, cv2.NORM_MINMAX)
    visibility_uint8 = visibility_normalized.astype(np.uint8)
    visibility_colored = cv2.applyColorMap(visibility_uint8, cv2.COLORMAP_HOT)
    visibility_resized = cv2.resize(visibility_colored, (256, 256), interpolation=cv2.INTER_NEAREST)
    
    visibility_path = f"{save_prefix}_visibility_heatmap.jpg"
    cv2.imwrite(visibility_path, visibility_resized)
    print(f"Saved visibility heatmap: {visibility_path}")
    
    # 6. SAM Masks
    # Create SAM masks visualization
    sam_masks_image = image1.copy()
    combined_mask = np.zeros(image1.shape[:2], dtype=bool)
    
    for i, mask_data in enumerate(masks):
        segmentation = mask_data['segmentation']
        combined_mask = np.logical_or(combined_mask, segmentation)
        
        # Draw contours
        from skimage import measure
        contours = measure.find_contours(segmentation, 0.5)
        for contour in contours:
            contour_int = np.round(contour).astype(int)
            for j in range(len(contour_int) - 1):
                cv2.line(sam_masks_image, 
                        (contour_int[j, 1], contour_int[j, 0]),
                        (contour_int[j+1, 1], contour_int[j+1, 0]),
                        (0, 255, 0), 2)
    
    # Apply semi-transparent mask
    mask_overlay = sam_masks_image.copy()
    mask_overlay[combined_mask] = [255, 0, 0]  # Red color for mask areas
    sam_masks_image = cv2.addWeighted(sam_masks_image, 0.7, mask_overlay, 0.3, 0)
    
    sam_masks_path = f"{save_prefix}_sam_masks.jpg"
    cv2.imwrite(sam_masks_path, cv2.cvtColor(sam_masks_image, cv2.COLOR_RGB2BGR))
    print(f"Saved SAM masks: {sam_masks_path}")

    # 7. Depth Features
    if len(depth_features[0].shape) == 2:
        depth_vis = depth_features[0]
    else:
        depth_vis = depth_features[0].mean(axis=0)

    def percentile_normalize(data, lower_percentile=2, upper_percentile=98):
        lower = np.percentile(data, lower_percentile)
        upper = np.percentile(data, upper_percentile)
        data_clipped = np.clip(data, lower, upper)
        normalized = (data_clipped - lower) / (upper - lower) * 255
        return normalized.astype(np.uint8)

    depth_uint8 = percentile_normalize(depth_vis, 2, 98)

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    depth_enhanced = clahe.apply(depth_uint8)

    depth_colored = cv2.applyColorMap(depth_enhanced, cv2.COLORMAP_JET)

    depth_path = f"{save_prefix}_depth_features.jpg"
    cv2.imwrite(depth_path, depth_colored)
    print(f"Saved depth features: {depth_path}")
    
    # 8. SAM-Masked Image
    sam_masked_path = f"{save_prefix}_sam_masked.jpg"
    cv2.imwrite(sam_masked_path, cv2.cvtColor(sam_masked_image, cv2.COLOR_RGB2BGR))
    print(f"Saved SAM-masked image: {sam_masked_path}")
    
    return {
        'original': original_path,
        'optical_flow_tracks': tracks_path,
        'track_masked': track_masked_path,
        'track_mask': track_mask_path,
        'visibility_heatmap': visibility_path,
        'sam_masks': sam_masks_path,
        'depth_features': depth_path,
        'sam_masked': sam_masked_path
    }

def visualize_features(results, save_path=None):
    """Visualize the extracted features with track mask application"""
    
    image1 = results['image1']
    track_masked_image = results['track_masked_image']
    sam_masked_image = results['sam_masked_image']
    tracks = results['tracks']
    visibility = results['visibility']
    sam_features = results['sam_features']
    masks = results['masks']
    depth_features = results['depth_features']
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Original image
    axes[0, 0].imshow(image1)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Track visualization
    last_frame_tracks = tracks[0]
    axes[0, 1].imshow(Image.fromarray(image1).resize((224, 224), resample=Image.BICUBIC))
    for i, (dx, dy) in enumerate(last_frame_tracks):
        if i % 5 == 0:
            x = (i % 28) * 8 + 4
            y = (i // 28) * 8 + 4
            axes[0, 1].arrow(x, y, dx, dy, head_width=3, head_length=2, fc='red', ec='red')
    axes[0, 1].set_title('Optical Flow Tracks')
    axes[0, 1].axis('off')
    
    # Track mask applied to image
    axes[0, 2].imshow(track_masked_image)
    axes[0, 2].set_title('Track-Masked Image')
    axes[0, 2].axis('off')
    
    # Track mask only
    axes[0, 3].imshow(results['track_mask'], cmap='gray')
    axes[0, 3].set_title('Track Mask')
    axes[0, 3].axis('off')
    
    # Visibility heatmap
    last_frame_visibility = visibility[-1].reshape(28, 28)
    im = axes[1, 0].imshow(last_frame_visibility, cmap='hot')
    axes[1, 0].set_title('Visibility Heatmap')
    axes[1, 0].axis('off')
    plt.colorbar(im, ax=axes[1, 0])
    
    # SAM Mask visualization
    axes[1, 1].imshow(image1, alpha=1.0)
    combined_mask = np.zeros(image1.shape[:2], dtype=bool)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(masks))) 

    for i, mask_data in enumerate(masks):
        segmentation = mask_data['segmentation']
        combined_mask = np.logical_or(combined_mask, segmentation)
        from skimage import measure
        contours = measure.find_contours(segmentation, 0.5)
        for contour in contours:
            axes[1, 1].plot(contour[:, 1], contour[:, 0], linewidth=3,
                            color=colors[i], label=f'Mask {i+1}' if i < 5 else "")

    axes[1, 1].imshow(combined_mask, alpha=0.8, cmap='Reds')
    
    # Depth feature visualization
    if len(depth_features[0].shape) == 2:
        axes[1, 2].imshow(depth_features[0], cmap='gray')
    else:
        depth_avg = depth_features[0].mean(axis=0)
        axes[1, 2].imshow(depth_avg, cmap='gray')
    axes[1, 2].set_title('Depth Features')
    axes[1, 2].axis('off')
    
    # SAM masked image
    axes[1, 3].imshow(sam_masked_image)
    axes[1, 3].set_title('SAM-Masked Image')
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization results saved to: {save_path}")
    
    plt.show()

def test_two_images(image_path1, image_path2, output_prefix="feature_results"):
    """Complete test process with two images"""
    
    print("Starting feature extraction test with two images...")
    print("=" * 50)
    
    try:
        # Extract features
        results = test_feature_extraction(image_path1, image_path2)
        
        print("\nFeature extraction completed!")
        print("=" * 50)
        
        # Save individual images
        saved_paths = save_individual_images(results, output_prefix)
        
        # Print detailed feature information
        print("\nFeature Details:")
        print("-" * 30)
        print(f"Track Features: shape={results['tracks'].shape}")
        print(f"SAM Features: shape={results['sam_features'].shape}")
        print(f"Depth Features: shape={results['depth_features'].shape}")
        # print(f"LAQ Image Features: shape={results['laq_image_features'].shape}")
        
        # Visualize the results
        visualize_features(results, f"{output_prefix}_visualization.png")
        
        return results, saved_paths
        
    except Exception as e:
        print(f"An error occurred during the test: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    # Test with two images
    # test_image_path1 = "/data3/embodied/libero_hdf5/lapa/libero_10/video_0376/image_0030.jpg"
    # test_image_path2 = "/data3/embodied/libero_hdf5/lapa/libero_10/video_0376/image_0038.jpg"
    test_image_path1 = "/data3/hj/rlds_dataset_builder_git/rlds_dataset_builder/random_image.png"
    test_image_path2 = "/data3/hj/rlds_dataset_builder_git/rlds_dataset_builder/random_image.png"
    
    import os
    # Create test images if they don't exist
    if not os.path.exists(test_image_path1):
        print("Creating first test image...")
        test_img1 = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        cv2.imwrite(test_image_path1, cv2.cvtColor(test_img1, cv2.COLOR_RGB2BGR))
        print(f"First test image created: {test_image_path1}")
    
    if not os.path.exists(test_image_path2):
        print("Creating second test image...")
        test_img2 = np.random.randint(100, 200, (256, 256, 3), dtype=np.uint8)  # Different range for variety
        cv2.imwrite(test_image_path2, cv2.cvtColor(test_img2, cv2.COLOR_RGB2BGR))
        print(f"Second test image created: {test_image_path2}")
    
    # Run the test
    results, saved_paths = test_two_images(test_image_path1, test_image_path2, "test_result")
    
    if results is not None:
        print("\nTest completed successfully!")
        print("Saved individual images:")
        for name, path in saved_paths.items():
            print(f"  {name}: {path}")
    else:
        print("\nTest failed!")