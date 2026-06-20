"""
Improved Dataset Handler for Brain Tumor Detection
- Validates dataset structure
- Implements proper class imbalance handling
- Applies comprehensive data augmentation
- Provides dataset statistics
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


class SimpleImageDataset(Dataset):
    """
    Simple dataset for binary classification (Tumor vs Normal)
    Expects directory structure:
        data/
        ├── tumor/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   ...
        └── normal/
            ├── image1.jpg
            ├── image2.jpg
            ...
    """
    
    def __init__(self, image_paths, labels, image_size=224, augment=True, 
                 enhance_contrast=True):
        """
        Args:
            image_paths: List of image file paths
            labels: List of binary labels (0=normal, 1=tumor)
            image_size: Target image size (square)
            augment: Whether to apply data augmentation
            enhance_contrast: Whether to apply CLAHE contrast enhancement
        """
        self.image_paths = image_paths
        self.labels = labels
        self.image_size = image_size
        self.augment = augment
        self.enhance_contrast = enhance_contrast
        
        # Verify paths exist
        for path in self.image_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Image not found: {path}")
        
        print(f"Dataset size: {len(self.image_paths)}")
        print(f"Class distribution: {Counter(self.labels)}")
    
    @staticmethod
    def apply_clahe(image):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        for MRI contrast enhancement
        
        Args:
            image: RGB image as numpy array
            
        Returns:
            Enhanced RGB image
        """
        # Convert to LAB color space
        img_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(img_lab)
        
        # Apply CLAHE only on L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        
        # Merge back
        img_enhanced = cv2.merge([l_clahe, a, b])
        img_enhanced = cv2.cvtColor(img_enhanced, cv2.COLOR_LAB2RGB)
        
        return img_enhanced
    
    @staticmethod
    def apply_gauss_blur(image, kernel_size=5, sigma=1.0):
        """
        Apply Gaussian blur for noise reduction
        
        Args:
            image: Image as numpy array
            kernel_size: Kernel size (must be odd)
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Blurred image
        """
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    
    def preprocess_image(self, image_path):
        """
        Preprocess image: load, resize, enhance
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image as numpy array (224, 224, 3)
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        image = cv2.resize(image, (self.image_size, self.image_size), 
                          interpolation=cv2.INTER_LANCZOS4)
        
        # Apply contrast enhancement for better tumor visibility
        if self.enhance_contrast:
            image = self.apply_clahe(image)
        
        # Apply light Gaussian blur for noise reduction
        image = self.apply_gauss_blur(image, kernel_size=3, sigma=0.5)
        
        return image
    
    def augment_image(self, image):
        """
        Apply data augmentation: rotation, flip, brightness, zoom
        
        Args:
            image: Image as numpy array
            
        Returns:
            Augmented image
        """
        if not self.augment or np.random.rand() > 0.5:
            return image
        
        # Random rotation (-15 to +15 degrees)
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, matrix, (w, h), 
                                  borderMode=cv2.BORDER_REFLECT)
        
        # Random horizontal flip
        if np.random.rand() > 0.5:
            image = cv2.flip(image, 1)
        
        # Random vertical flip (less likely for medical images)
        if np.random.rand() > 0.7:
            image = cv2.flip(image, 0)
        
        # Random brightness adjustment
        if np.random.rand() > 0.5:
            brightness = np.random.uniform(0.85, 1.15)
            image = np.clip(image * brightness, 0, 255).astype(np.uint8)
        
        # Random contrast adjustment
        if np.random.rand() > 0.5:
            contrast = np.random.uniform(0.85, 1.15)
            image = np.clip(image * contrast, 0, 255).astype(np.uint8)
        
        # Random zoom/crop (maintain aspect ratio)
        if np.random.rand() > 0.6:
            zoom = np.random.uniform(0.85, 1.0)
            h, w = image.shape[:2]
            new_h, new_w = int(h * zoom), int(w * zoom)
            y_start = (h - new_h) // 2
            x_start = (w - new_w) // 2
            image = image[y_start:y_start+new_h, x_start:x_start+new_w]
            # Resize back to original size
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LANCZOS4)
        
        return image
    
    def normalize_image(self, image):
        """
        Normalize image to [-1, 1] or [0, 1] range
        
        Args:
            image: Image as numpy array with uint8 values
            
        Returns:
            Normalized image as float32
        """
        image = image.astype(np.float32) / 255.0
        
        # Further normalize with ImageNet stats (or custom MRI stats)
        # ImageNet statistics
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        image = (image - mean) / std
        
        return image
    
    def __len__(self):
        """Return dataset size"""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get single sample
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image_tensor, label_tensor)
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load and preprocess
        image = self.preprocess_image(image_path)
        
        # Augment if training
        if self.augment:
            image = self.augment_image(image)
        
        # Normalize
        image = self.normalize_image(image)
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float()  # (3, H, W)
        label = torch.tensor(label, dtype=torch.long)
        
        return image, label


class DatasetValidator:
    """Validates dataset structure and provides statistics"""
    
    @staticmethod
    def validate_directory_structure(data_dir):
        """
        Validate that data directory has correct structure
        
        Args:
            data_dir: Root directory containing tumor/ and normal/ subdirectories
            
        Returns:
            Dictionary with validation results and statistics
        """
        data_dir = Path(data_dir)
        results = {
            'valid': True,
            'tumor_count': 0,
            'normal_count': 0,
            'total_images': 0,
            'class_imbalance_ratio': None,
            'issues': []
        }
        
        # Check directory structure
        tumor_dir = data_dir / "tumor"
        normal_dir = data_dir / "normal"
        
        if not tumor_dir.exists():
            results['issues'].append(f"Tumor directory not found: {tumor_dir}")
            results['valid'] = False
        
        if not normal_dir.exists():
            results['issues'].append(f"Normal directory not found: {normal_dir}")
            results['valid'] = False
        
        if not results['valid']:
            return results
        
        # Count images
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        tumor_files = [f for f in tumor_dir.iterdir() 
                      if f.suffix.lower() in valid_extensions]
        normal_files = [f for f in normal_dir.iterdir() 
                       if f.suffix.lower() in valid_extensions]
        
        results['tumor_count'] = len(tumor_files)
        results['normal_count'] = len(normal_files)
        results['total_images'] = results['tumor_count'] + results['normal_count']
        
        if results['total_images'] == 0:
            results['issues'].append("No valid images found in dataset directories")
            results['valid'] = False
            return results
        
        # Calculate imbalance ratio
        if results['normal_count'] > 0:
            results['class_imbalance_ratio'] = results['tumor_count'] / results['normal_count']
        
        # Check for images that might not load
        for img_path in tumor_files + normal_files:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    results['issues'].append(f"Cannot read image: {img_path}")
            except Exception as e:
                results['issues'].append(f"Error reading {img_path}: {e}")
        
        if results['issues']:
            results['valid'] = False
        
        return results
    
    @staticmethod
    def print_dataset_statistics(data_dir):
        """Print comprehensive dataset statistics"""
        validation = DatasetValidator.validate_directory_structure(data_dir)
        
        print("=" * 60)
        print("DATASET VALIDATION REPORT")
        print("=" * 60)
        print(f"Valid: {validation['valid']}")
        print(f"Total Images: {validation['total_images']}")
        print(f"Tumor Images: {validation['tumor_count']}")
        print(f"Normal Images: {validation['normal_count']}")
        
        if validation['class_imbalance_ratio'] is not None:
            ratio = validation['class_imbalance_ratio']
            print(f"Class Imbalance Ratio (Tumor:Normal): {ratio:.3f}")
            if ratio < 0.3:
                print(f"  ⚠ WARNING: Strong class imbalance detected!")
                print(f"  -> Consider using class weights: {1.0:.2f} for normal, {1/ratio:.2f} for tumor")
            elif ratio > 3.0:
                print(f"  ⚠ WARNING: Inverse class imbalance detected!")
                print(f"  -> Consider using class weights: {ratio:.2f} for normal, {1.0:.2f} for tumor")
        
        if validation['issues']:
            print("\nIssues Found:")
            for issue in validation['issues']:
                print(f"  - {issue}")
        
        print("=" * 60)
        
        return validation


def create_data_loaders(data_dir, image_size=224, batch_size=32, 
                       num_workers=4, train_ratio=0.8, val_ratio=0.1):
    """
    Create train, validation, and test data loaders
    
    Args:
        data_dir: Path to data directory (with tumor/ and normal/ subdirectories)
        image_size: Target image size
        batch_size: Batch size
        num_workers: Number of data loading workers
        train_ratio: Proportion for training
        val_ratio: Proportion for validation (rest goes to test)
        
    Returns:
        Dictionary with train_loader, val_loader, test_loader, and dataset info
    """
    
    # Validate dataset
    print("Validating dataset structure...")
    validation = DatasetValidator.validate_directory_structure(data_dir)
    
    if not validation['valid']:
        raise ValueError(f"Invalid dataset: {validation['issues']}")
    
    print(f"✓ Dataset is valid!")
    print(f"  • Tumor images: {validation['tumor_count']}")
    print(f"  • Normal images: {validation['normal_count']}")
    
    # Collect all image paths and labels
    data_dir = Path(data_dir)
    tumor_files = sorted(list((data_dir / "tumor").glob("*.*")))
    normal_files = sorted(list((data_dir / "normal").glob("*.*")))
    
    # Filter by valid extensions
    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    tumor_files = [f for f in tumor_files if f.suffix.lower() in valid_ext]
    normal_files = [f for f in normal_files if f.suffix.lower() in valid_ext]
    
    image_paths = tumor_files + normal_files
    labels = [1] * len(tumor_files) + [0] * len(normal_files)
    
    # Split into train (80%), val (10%), test (10%)
    test_ratio = 1.0 - train_ratio - val_ratio
    
    # First split: train vs (val+test)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels, test_size=(val_ratio + test_ratio),
        random_state=42, stratify=labels
    )
    
    # Second split: val vs test
    val_split_ratio = val_ratio / (val_ratio + test_ratio)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=(1 - val_split_ratio),
        random_state=42, stratify=temp_labels
    )
    
    print(f"\nData split:")
    print(f"  • Train: {len(train_paths)} images ({100*len(train_paths)/len(image_paths):.1f}%)")
    print(f"  • Val:   {len(val_paths)} images ({100*len(val_paths)/len(image_paths):.1f}%)")
    print(f"  • Test:  {len(test_paths)} images ({100*len(test_paths)/len(image_paths):.1f}%)")
    
    # Create datasets
    train_dataset = SimpleImageDataset(
        train_paths, train_labels, image_size=image_size, 
        augment=True, enhance_contrast=True
    )
    
    val_dataset = SimpleImageDataset(
        val_paths, val_labels, image_size=image_size, 
        augment=False, enhance_contrast=True
    )
    
    test_dataset = SimpleImageDataset(
        test_paths, test_labels, image_size=image_size, 
        augment=False, enhance_contrast=True
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    # Calculate class weights for handling imbalance
    unique, counts = np.unique(labels, return_counts=True)
    class_weights = {}
    total = len(labels)
    for u, c in zip(unique, counts):
        class_weights[u] = total / (c * len(unique))
    
    print(f"\nClass weights (for loss function):")
    print(f"  • Normal (0): {class_weights[0]:.4f}")
    print(f"  • Tumor  (1): {class_weights[1]:.4f}")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'class_weights': class_weights,
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'num_classes': 2,
        'class_names': ['Normal', 'Tumor']
    }
