"""
Configuration Module for Brain Tumor Detection System
Centralized configuration management for easy parameter tuning
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List
import json


@dataclass
class ImageConfig:
    """Image processing configuration"""
    
    # Image size
    image_size: int = 224  # 224x224 is standard for most models
    
    # Preprocessing
    apply_clahe: bool = True  # Contrast enhancement
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    
    apply_blur: bool = True  # Noise reduction
    blur_kernel_size: int = 3
    blur_sigma: float = 0.5
    
    # Normalization (ImageNet statistics)
    normalize_mean: List[float] = None
    normalize_std: List[float] = None
    
    def __post_init__(self):
        if self.normalize_mean is None:
            self.normalize_mean = [0.485, 0.456, 0.406]
        if self.normalize_std is None:
            self.normalize_std = [0.229, 0.224, 0.225]


@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    
    # Geometric augmentations
    rotation_range: tuple = (-15, 15)  # degrees
    flip_horizontal: bool = True
    flip_vertical: bool = False  # Less common for medical images
    zoom_range: tuple = (0.85, 1.0)  # For cropping/zooming
    
    # Color augmentations
    brightness_range: tuple = (0.85, 1.15)
    contrast_range: tuple = (0.85, 1.15)
    
    # Probability of applying each augmentation (0-1)
    augment_probability: float = 0.5


@dataclass
class DataConfig:
    """Data configuration"""
    
    # Paths
    data_dir: str = "./data"
    
    # Split ratios
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # DataLoader
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    
    # Augmentation
    augmentation: AugmentationConfig = None
    apply_augmentation: bool = True
    enhance_contrast: bool = True
    
    # Class imbalance handling
    use_class_weights: bool = True
    weight_normal: float = 1.0  # Will be computed from data
    weight_tumor: float = 1.0   # Will be computed from data
    
    def __post_init__(self):
        if self.augmentation is None:
            self.augmentation = AugmentationConfig()


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    
    # Model type
    model_type: str = "improved_unet"  # or "classifier_unet"
    
    # Input/Output
    in_channels: int = 3
    out_channels: int = 2  # Binary classification (normal vs tumor)
    
    # Architecture
    init_features: int = 32  # Initial number of filters
    max_features: int = 512
    
    # Regularization
    dropout_rate: float = 0.2  # Prevents overfitting
    use_batch_norm: bool = True
    
    # Initialization
    weight_init: str = "kaiming"  # "kaiming" or "normal"
    
    # Optional: Transfer learning
    use_pretrained: bool = False
    freeze_encoder: bool = True
    freeze_until_layer: int = None


@dataclass
class TrainingConfig:
    """Training configuration"""
    
    # Basic
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    
    # Optimizer
    optimizer_type: str = "adam"  # "adam", "sgd", "rmsprop"
    optimizer_params: Dict = None
    
    # Loss function
    loss_type: str = "crossentropy"  # "crossentropy", "focal", "dice"
    use_weighted_loss: bool = True  # Important for imbalanced data
    
    # Learning rate scheduling
    use_lr_scheduler: bool = True
    scheduler_type: str = "reduce_on_plateau"  # "reduce_on_plateau", "cosine", "step"
    lr_reduce_factor: float = 0.5
    lr_patience: int = 5
    min_lr: float = 1e-7
    
    # Early stopping
    use_early_stopping: bool = True
    early_stopping_patience: int = 15
    early_stopping_delta: float = 0.0001
    
    # Model checkpoint
    save_best_model: bool = True
    save_frequency: int = 5  # Save every N epochs
    
    # Mixed precision training (for faster training on GPUs with tensor cores)
    mixed_precision: bool = False
    
    def __post_init__(self):
        if self.optimizer_params is None:
            if self.optimizer_type == "adam":
                self.optimizer_params = {"betas": (0.9, 0.999), "eps": 1e-8}
            elif self.optimizer_type == "sgd":
                self.optimizer_params = {"momentum": 0.9}


@dataclass
class PredictionConfig:
    """Prediction configuration"""
    
    # Model path
    model_path: str = "./training_results/best_model.pt"
    
    # Confidence threshold for tumor detection
    confidence_threshold: float = 0.65
    
    # Uncertainty threshold (confidence < this triggers warning)
    uncertainty_threshold: float = 0.60
    
    # Post-processing
    apply_post_processing: bool = True
    min_tumor_pixels: int = 100  # Minimum pixels to consider as real tumor
    morphological_kernel_size: int = 5
    
    # Visualization
    show_heatmap: bool = False
    show_confidence_distribution: bool = False


@dataclass
class GUIConfig:
    """GUI configuration"""
    
    # Window
    window_width: int = 1400
    window_height: int = 900
    
    # Model
    model_path: str = "./training_results/best_model.pt"
    
    # Default threshold
    default_confidence_threshold: float = 0.65
    min_threshold: float = 0.40
    max_threshold: float = 0.90
    
    # Colors
    color_tumor: str = "#d32f2f"  # Red
    color_normal: str = "#2e8b57"  # Green
    color_uncertain: str = "#ff8533"  # Orange
    
    # PDF Report
    report_title: str = "Brain Tumor Detection Report"
    include_disclaimer: bool = True
    include_image: bool = True


@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    
    # Core configs
    image: ImageConfig = None
    data: DataConfig = None
    model: ModelConfig = None
    training: TrainingConfig = None
    prediction: PredictionConfig = None
    gui: GUIConfig = None
    
    # Experiment metadata
    name: str = "brain_tumor_detection"
    description: str = "Improved brain tumor detection system"
    version: str = "1.0"
    seed: int = 42
    
    # Output
    output_dir: str = "./training_results"
    log_dir: str = "./logs"
    
    def __post_init__(self):
        if self.image is None:
            self.image = ImageConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.prediction is None:
            self.prediction = PredictionConfig()
        if self.gui is None:
            self.gui = GUIConfig()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'image': self.image.__dict__,
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'prediction': self.prediction.__dict__,
            'gui': self.gui.__dict__,
            'name': self.name,
            'description': self.description,
            'version': self.version,
            'seed': self.seed,
            'output_dir': self.output_dir,
            'log_dir': self.log_dir
        }
    
    def save(self, path: str):
        """Save configuration to JSON file"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            # Convert nested dataclasses to dict
            config_dict = {
                'image': self.image.__dict__,
                'data': {
                    'data_dir': self.data.data_dir,
                    'train_ratio': self.data.train_ratio,
                    'val_ratio': self.data.val_ratio,
                    'test_ratio': self.data.test_ratio,
                    'batch_size': self.data.batch_size,
                    'num_workers': self.data.num_workers,
                    'use_class_weights': self.data.use_class_weights,
                },
                'model': self.model.__dict__,
                'training': self.training.__dict__,
                'prediction': self.prediction.__dict__,
                'gui': self.gui.__dict__,
                'name': self.name,
                'description': self.description,
                'version': self.version,
                'seed': self.seed,
                'output_dir': self.output_dir,
                'log_dir': self.log_dir
            }
            json.dump(config_dict, f, indent=2)
        
        print(f"✓ Configuration saved to {path}")
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from JSON file"""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        # Reconstruct dataclasses
        image = ImageConfig(**config_dict.get('image', {}))
        data = DataConfig(**config_dict.get('data', {}))
        model = ModelConfig(**config_dict.get('model', {}))
        training = TrainingConfig(**config_dict.get('training', {}))
        prediction = PredictionConfig(**config_dict.get('prediction', {}))
        gui = GUIConfig(**config_dict.get('gui', {}))
        
        config = cls(
            image=image,
            data=data,
            model=model,
            training=training,
            prediction=prediction,
            gui=gui,
            name=config_dict.get('name', 'brain_tumor_detection'),
            description=config_dict.get('description', ''),
            version=config_dict.get('version', '1.0'),
            seed=config_dict.get('seed', 42),
            output_dir=config_dict.get('output_dir', './training_results'),
            log_dir=config_dict.get('log_dir', './logs')
        )
        
        print(f"✓ Configuration loaded from {path}")
        return config
    
    def print_summary(self):
        """Print configuration summary"""
        print("\n" + "="*70)
        print("EXPERIMENT CONFIGURATION")
        print("="*70)
        
        print(f"\nExperiment: {self.name}")
        print(f"Description: {self.description}")
        print(f"Version: {self.version}")
        
        print(f"\n--- Image Processing ---")
        print(f"Image Size: {self.image.image_size}x{self.image.image_size}")
        print(f"CLAHE Enhancement: {self.image.apply_clahe}")
        print(f"Gaussian Blur: {self.image.apply_blur}")
        
        print(f"\n--- Data ---")
        print(f"Data Dir: {self.data.data_dir}")
        print(f"Split: {self.data.train_ratio*100:.0f}% train, {self.data.val_ratio*100:.0f}% val, {self.data.test_ratio*100:.0f}% test")
        print(f"Batch Size: {self.data.batch_size}")
        print(f"Use Class Weights: {self.data.use_class_weights}")
        
        print(f"\n--- Model ---")
        print(f"Type: {self.model.model_type}")
        print(f"Initial Features: {self.model.init_features}")
        print(f"Dropout Rate: {self.model.dropout_rate}")
        
        print(f"\n--- Training ---")
        print(f"Epochs: {self.training.epochs}")
        print(f"Learning Rate: {self.training.learning_rate}")
        print(f"Optimizer: {self.training.optimizer_type}")
        print(f"Use Early Stopping: {self.training.use_early_stopping}")
        print(f"Early Stopping Patience: {self.training.early_stopping_patience}")
        print(f"Use LR Scheduler: {self.training.use_lr_scheduler}")
        print(f"Weighted Loss: {self.training.use_weighted_loss}")
        
        print(f"\n--- Prediction ---")
        print(f"Model Path: {self.prediction.model_path}")
        print(f"Confidence Threshold: {self.prediction.confidence_threshold}")
        print(f"Uncertainty Threshold: {self.prediction.uncertainty_threshold}")
        
        print(f"\n--- Output ---")
        print(f"Output Dir: {self.output_dir}")
        print(f"Log Dir: {self.log_dir}")
        print(f"Random Seed: {self.seed}")
        
        print("="*70 + "\n")


# ===== PRESET CONFIGURATIONS =====

def get_conservative_config() -> ExperimentConfig:
    """
    Conservative configuration: minimizes false positives
    (may miss some tumors)
    """
    config = ExperimentConfig()
    config.prediction.confidence_threshold = 0.75  # Strict
    config.model.dropout_rate = 0.3  # More regularization
    config.training.early_stopping_patience = 20  # More patient
    config.data.use_class_weights = True
    config.name = "brain_tumor_conservative"
    return config


def get_balanced_config() -> ExperimentConfig:
    """Balanced configuration: good for general use"""
    config = ExperimentConfig()
    config.prediction.confidence_threshold = 0.65  # Balanced
    config.model.dropout_rate = 0.2
    config.data.use_class_weights = True
    config.name = "brain_tumor_balanced"
    return config


def get_sensitive_config() -> ExperimentConfig:
    """
    Sensitive configuration: detects more tumors
    (but more false positives)
    """
    config = ExperimentConfig()
    config.prediction.confidence_threshold = 0.50  # Sensitive
    config.model.dropout_rate = 0.1  # Less regularization
    config.training.learning_rate = 0.0005  # Finer tuning
    config.data.use_class_weights = True
    config.name = "brain_tumor_sensitive"
    return config


# ===== EXAMPLE USAGE =====

if __name__ == "__main__":
    # Create default config
    config = ExperimentConfig()
    config.data.data_dir = "./data"
    config.image.image_size = 224
    
    # Print summary
    config.print_summary()
    
    # Save to file
    config.save("./config.json")
    
    # Load from file
    loaded_config = ExperimentConfig.load("./config.json")
    
    # Use preset configurations
    conservative = get_conservative_config()
    balanced = get_balanced_config()
    sensitive = get_sensitive_config()
    
    print("\nPreset Configurations:")
    print(f"  - Conservative (FP~1-2%): threshold={conservative.prediction.confidence_threshold}")
    print(f"  - Balanced (FP~2-3%): threshold={balanced.prediction.confidence_threshold}")
    print(f"  - Sensitive (FP~5-7%): threshold={sensitive.prediction.confidence_threshold}")
