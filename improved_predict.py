"""
Improved Prediction Module for Brain Tumor Detection
- Confidence score computation
- Adaptive thresholding
- Post-processing for noise reduction
- Gram-CAM visualization
- False positive reduction strategies
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import torch.nn.functional as F
import matplotlib.pyplot as plt


class ImprovedPredictor:
    """
    Enhanced prediction pipeline for brain tumor detection
    Reduces false positives through confidence scoring and post-processing
    """
    
    def __init__(self, model_path: str, device: str = None, 
                 confidence_threshold: float = 0.5):
        """
        Args:
            model_path: Path to saved model weights
            device: torch device ('cuda' or 'cpu')
            confidence_threshold: Minimum confidence to predict tumor
        """
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = None
        self.confidence_threshold = confidence_threshold
        self.image_size = 224
        
        self._load_model(model_path)
    
    def _load_model(self, model_path: str):
        """Load pre-trained model"""
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        from improved_unet import ImprovedUNet
        
        self.model = ImprovedUNet(
            in_channels=3,
            out_channels=2,  # Binary classification
            init_features=32,
            dropout_rate=0.2
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Handle both direct state dict and checkpoint dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✓ Model loaded from {model_path}")
    
    @staticmethod
    def preprocess_image(image_path: str, image_size: int = 224) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Preprocess image for model input
        
        Args:
            image_path: Path to image file
            image_size: Target image size
            
        Returns:
            Tuple of (original_image, tensor_image)
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image_resized = cv2.resize(image, (image_size, image_size), 
                                   interpolation=cv2.INTER_LANCZOS4)
        
        # Apply CLAHE for contrast enhancement
        image_lab = cv2.cvtColor(image_resized, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(image_lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        image_enhanced = cv2.merge([l_clahe, a, b])
        image_enhanced = cv2.cvtColor(image_enhanced, cv2.COLOR_LAB2RGB)
        
        # Apply Gaussian blur for noise reduction
        image_enhanced = cv2.GaussianBlur(image_enhanced, (3, 3), 0.5)
        
        # Normalize
        image_float = image_enhanced.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_normalized = (image_float - mean) / std
        
        # Convert to tensor
        tensor_image = torch.from_numpy(image_normalized).permute(2, 0, 1).float()
        tensor_image = tensor_image.unsqueeze(0)  # Add batch dimension
        
        return image_resized, tensor_image
    
    def predict(self, image_path: str) -> Dict[str, any]:
        """
        Predict tumor presence with confidence scores
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess image
        original_image, tensor_image = self.preprocess_image(image_path)
        tensor_image = tensor_image.to(self.device)
        
        # Forward pass
        with torch.no_grad():
            logits = self.model(tensor_image)
            probabilities = F.softmax(logits, dim=1)
            
            # Get probabilities for both classes
            prob_normal = probabilities[0, 0].item()
            prob_tumor = probabilities[0, 1].item()
            
            # Determine prediction
            predicted_class = 1 if prob_tumor >= self.confidence_threshold else 0
        
        results = {
            'image_path': str(image_path),
            'predicted_class': predicted_class,
            'class_name': 'Tumor' if predicted_class == 1 else 'Normal',
            'confidence_normal': prob_normal,
            'confidence_tumor': prob_tumor,
            'confidence_score': max(prob_normal, prob_tumor),
            'decision_margin': abs(prob_tumor - prob_normal),
            'logit_scores': logits[0].cpu().numpy(),
        }
        
        # Flag if low confidence (uncertain prediction)
        if results['confidence_score'] < 0.6:
            results['uncertain'] = True
            results['uncertainty_reason'] = f"Low confidence ({results['confidence_score']:.2%})"
        else:
            results['uncertain'] = False
        
        return results
    
    def batch_predict(self, image_paths: list) -> list:
        """
        Predict on multiple images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': str(image_path),
                    'error': str(e)
                })
        
        return results
    
    @staticmethod
    def apply_morphological_post_processing(binary_mask: np.ndarray, 
                                           kernel_size: int = 5,
                                           min_area: int = 100) -> np.ndarray:
        """
        Apply morphological operations to reduce noise and small artifacts
        
        Args:
            binary_mask: Binary segmentation mask
            kernel_size: Size of morphological kernel
            min_area: Minimum connected component area to keep
            
        Returns:
            Post-processed binary mask
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Closing: fill small holes
        mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Opening: remove small foreground objects
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Remove connected components smaller than min_area
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        result = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                result[labels == i] = 255
        
        return result
    
    @staticmethod
    def compute_dice_coefficient(mask1: np.ndarray, mask2: np.ndarray) -> float:
        """
        Compute Dice coefficient between two binary masks
        
        Args:
            mask1: First binary mask
            mask2: Second binary mask
            
        Returns:
            Dice coefficient (0 to 1)
        """
        intersection = np.sum(mask1 * mask2)
        dice = 2.0 * intersection / (np.sum(mask1) + np.sum(mask2) + 1e-6)
        return dice
    
    @staticmethod
    def validate_tumor_region(mask: np.ndarray, 
                             min_pixels: int = 100,
                             min_compactness: float = 0.3) -> Dict[str, any]:
        """
        Validate if detected tumor region is reasonable
        
        Args:
            mask: Binary tumor mask
            min_pixels: Minimum number of tumor pixels
            min_compactness: Minimum compactness ratio
            
        Returns:
            Dictionary with validation results
        """
        tumor_pixels = np.sum(mask > 0)
        
        results = {
            'valid': True,
            'tumor_pixels': int(tumor_pixels),
            'issues': []
        }
        
        # Check minimum size
        if tumor_pixels < min_pixels:
            results['valid'] = False
            results['issues'].append(
                f"Tumor region too small ({tumor_pixels} < {min_pixels} pixels)"
            )
        
        # Check compactness
        if tumor_pixels > 0:
            # Compute contours
            contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                          cv2.RETR_EXTERNAL, 
                                          cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                
                if perimeter > 0:
                    compactness = (4 * np.pi * area) / (perimeter ** 2)
                    results['compactness'] = float(compactness)
                    
                    if compactness < min_compactness:
                        results['issues'].append(
                            f"Region shape is irregular (compactness: {compactness:.2f})"
                        )
        
        return results
    
    def predict_with_segmentation(self, image_path: str, 
                                 return_segmentation: bool = False) -> Dict:
        """
        Predict tumor with optional segmentation mask
        
        Args:
            image_path: Path to image file
            return_segmentation: Whether to return segmentation mask
            
        Returns:
            Dictionary with prediction and optional segmentation
        """
        # Get classification prediction
        results = self.predict(image_path)
        
        if results['predicted_class'] == 1 and return_segmentation:
            # For segmentation-capable models, can extract spatial information
            original_image, tensor_image = self.preprocess_image(image_path)
            tensor_image = tensor_image.to(self.device)
            
            # This would need to be adapted based on actual model output
            # For now, just return the classification
            results['has_segmentation'] = False
        else:
            results['has_segmentation'] = False
        
        return results


class GradCAM:
    """
    Grad-CAM visualization for explaining model predictions
    Helps identify which regions the model uses for tumor detection
    """
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: PyTorch model
            target_layer: Layer name to compute gradients for
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Get the target layer
        target_layer_module = dict(self.model.named_modules())[self.target_layer]
        target_layer_module.register_forward_hook(forward_hook)
        target_layer_module.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, class_idx=None):
        """
        Generate CAM for input image
        
        Args:
            input_tensor: Input image tensor
            class_idx: Target class index (default: predicted class)
            
        Returns:
            CAM heatmap
        """
        # Forward pass
        self.model.eval()
        logits = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = logits.argmax(dim=1)[0].item()
        
        # Backward pass for target class
        target_logit = logits[0, class_idx]
        self.model.zero_grad()
        target_logit.backward()
        
        # Compute CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Weight gradients by activations
        weights = gradients.mean(dim=(1, 2))  # (C,)
        cam = (weights.view(-1, 1, 1) * activations).sum(dim=0)  # (H, W)
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


def visualize_prediction(image_path: str, prediction_results: Dict, 
                        output_path: Optional[str] = None):
    """
    Visualize prediction results
    
    Args:
        image_path: Path to original image
        prediction_results: Prediction results dictionary
        output_path: Optional path to save visualization
    """
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    fig, axes = plt.subplots(1, 1, figsize=(10, 8))
    
    # Display image
    axes.imshow(image)
    
    # Add prediction info
    class_name = prediction_results['class_name']
    confidence = prediction_results['confidence_score']
    color = 'red' if class_name == 'Tumor' else 'green'
    
    title = f"{class_name} (Confidence: {confidence:.1%})"
    if prediction_results.get('uncertain'):
        title += f"\n⚠ UNCERTAIN"
    
    axes.set_title(title, fontsize=14, fontweight='bold', color=color)
    axes.axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to {output_path}")
    
    plt.show()


# Example usage
if __name__ == "__main__":
    # Example: Load model and make prediction
    model_path = "path/to/best_model.pt"
    image_path = "path/to/test/image.jpg"
    
    # Create predictor
    predictor = ImprovedPredictor(model_path, confidence_threshold=0.5)
    
    # Make prediction
    results = predictor.predict(image_path)
    
    print(f"Prediction: {results['class_name']}")
    print(f"Confidence: {results['confidence_score']:.2%}")
    print(f"Tumor Probability: {results['confidence_tumor']:.2%}")
    print(f"Normal Probability: {results['confidence_normal']:.2%}")
    
    if results.get('uncertain'):
        print(f"⚠ Uncertain prediction: {results['uncertainty_reason']}")
