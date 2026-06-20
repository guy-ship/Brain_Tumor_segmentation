"""
Improved Training Script for Brain Tumor Detection
- EarlyStopping to prevent overfitting
- ReduceLROnPlateau for learning rate scheduling
- ModelCheckpoint to save best model
- Comprehensive monitoring and logging
- Proper train/val/test split
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from improved_unet import ImprovedUNet, BinaryClassifierUNet
from improved_dataset import create_data_loaders, DatasetValidator


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=15, verbose=True, save_path='best_model.pt', 
                 delta=0.0001):
        """
        Args:
            patience: Number of epochs with no improvement to wait
            verbose: Print messages
            save_path: Path to save best model
            delta: Minimum improvement to consider as improvement
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.best_metric = None
        self.save_path = save_path
        self.delta = delta
        self.epoch_of_best = 0
    
    def __call__(self, val_loss, val_metric, model, epoch):
        """
        Check if training should stop
        
        Args:
            val_loss: Validation loss
            val_metric: Validation metric (accuracy, F1, etc.)
            model: Model to save
            epoch: Current epoch
            
        Returns:
            Boolean indicating if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_metric = val_metric
            self._save_checkpoint(model, epoch)
        elif val_loss < (self.best_loss - self.delta):
            self.best_loss = val_loss
            self.best_metric = val_metric
            self.counter = 0
            self.epoch_of_best = epoch
            self._save_checkpoint(model, epoch)
            if self.verbose:
                print(f"✓ Improvement found! Saving model...")
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                print(f"EarlyStopping triggered! Best epoch was {self.epoch_of_best}")
                return True
        
        return False
    
    def _save_checkpoint(self, model, epoch):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'best_loss': self.best_loss,
            'best_metric': self.best_metric
        }
        torch.save(checkpoint, self.save_path)


class ReduceLROnPlateau:
    """Reduce learning rate when validation metric plateaus"""
    
    def __init__(self, optimizer, mode='min', factor=0.5, patience=5, 
                 verbose=True, min_lr=1e-7):
        """
        Args:
            optimizer: PyTorch optimizer
            mode: 'min' for loss, 'max' for accuracy
            factor: Multiplicative factor to reduce LR
            patience: Number of epochs with no improvement to wait
            verbose: Print messages
            min_lr: Minimum learning rate
        """
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.verbose = verbose
        self.min_lr = min_lr
        self.counter = 0
        self.best_value = None
        self.best_epoch = 0
    
    def step(self, metrics, epoch):
        """
        Check if learning rate should be reduced
        
        Args:
            metrics: Current metric value
            epoch: Current epoch
        """
        if self.best_value is None:
            self.best_value = metrics
        elif (self.mode == 'min' and metrics < self.best_value) or \
             (self.mode == 'max' and metrics > self.best_value):
            self.best_value = metrics
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1
            if self.counter >= self.patience:
                old_lr = self.optimizer.param_groups[0]['lr']
                new_lr = max(old_lr * self.factor, self.min_lr)
                self.optimizer.param_groups[0]['lr'] = new_lr
                
                if self.verbose:
                    print(f"ReduceLROnPlateau: Reducing LR from {old_lr:.2e} to {new_lr:.2e}")
                
                self.counter = 0


def train_epoch(model, train_loader, criterion, optimizer, device, 
                class_weights=None):
    """
    Train one epoch
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: torch.device
        class_weights: Class weights for weighted loss
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Calculate loss
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate(model, val_loader, criterion, device, return_predictions=False):
    """
    Evaluate model on validation/test set
    
    Args:
        model: Neural network model
        val_loader: Validation/test data loader
        criterion: Loss function
        device: torch.device
        return_predictions: Whether to return predictions and labels
        
    Returns:
        Dictionary with metrics
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Get predictions
            probs = torch.nn.functional.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    
    # Combine all batches
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    
    # Calculate metrics
    avg_loss = total_loss / num_batches
    accuracy = np.mean(all_preds == all_labels)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Per-class metrics
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    
    results = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }
    
    if return_predictions:
        results['predictions'] = all_preds
        results['labels'] = all_labels
        results['probabilities'] = all_probs
    
    return results


def main(args):
    """Main training function"""
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Log configuration
    config_file = output_dir / "training_config.json"
    with open(config_file, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"✓ Config saved to {config_file}")
    
    # Validate dataset
    print("\n" + "="*60)
    print("DATASET VALIDATION")
    print("="*60)
    DatasetValidator.print_dataset_statistics(args.data_dir)
    
    # Create data loaders
    print("\n" + "="*60)
    print("CREATING DATA LOADERS")
    print("="*60)
    loaders_info = create_data_loaders(
        args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_ratio=0.8,
        val_ratio=0.1
    )
    
    train_loader = loaders_info['train_loader']
    val_loader = loaders_info['val_loader']
    test_loader = loaders_info['test_loader']
    class_weights = loaders_info['class_weights']
    
    # Create model
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE")
    print("="*60)
    
    if args.model_type == 'improved_unet':
        model = ImprovedUNet(
            in_channels=3,
            out_channels=2,  # 2 classes: normal and tumor
            init_features=args.init_features,
            dropout_rate=args.dropout_rate,
            use_gap=False
        )
        print("✓ Using ImprovedUNet model")
    else:
        model = BinaryClassifierUNet(
            in_channels=3,
            init_features=args.init_features,
            dropout_rate=args.dropout_rate
        )
        print("✓ Using BinaryClassifierUNet model")
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create loss function with class weights
    if args.weighted_loss:
        loss_weights = torch.tensor(
            [class_weights[0], class_weights[1]], 
            device=device
        )
        criterion = nn.CrossEntropyLoss(weight=loss_weights)
        print(f"✓ Using weighted CrossEntropyLoss with weights: {class_weights}")
    else:
        criterion = nn.CrossEntropyLoss()
        print(f"✓ Using CrossEntropyLoss")
    
    # Create optimizer and scheduler
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    print(f"✓ Using Adam optimizer with LR={args.learning_rate}, weight_decay={args.weight_decay}")
    
    lr_scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    early_stopping = EarlyStopping(
        patience=args.patience,
        verbose=True,
        save_path=output_dir / "best_model.pt",
        delta=0.0001
    )
    
    # TensorBoard writer
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(str(log_dir))
    
    # Training loop
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    start_time = datetime.now()
    best_metrics = None
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 40)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device,
            class_weights=class_weights
        )
        print(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        val_results = evaluate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_results['loss']:.4f}")
        print(f"Val Accuracy: {val_results['accuracy']:.4f}")
        print(f"Val Precision: {val_results['precision']:.4f}")
        print(f"Val Recall: {val_results['recall']:.4f}")
        print(f"Val F1: {val_results['f1']:.4f}")
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_results['loss'], epoch)
        writer.add_scalar('Metrics/val_accuracy', val_results['accuracy'], epoch)
        writer.add_scalar('Metrics/val_f1', val_results['f1'], epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Update learning rate
        lr_scheduler.step(val_results['loss'], epoch)
        
        # Early stopping
        if early_stopping(val_results['loss'], val_results['f1'], model, epoch):
            print("\n⚠ Early stopping triggered!")
            break
        
        best_metrics = val_results
    
    elapsed_time = datetime.now() - start_time
    print(f"\n✓ Training completed in {elapsed_time}")
    
    # Load best model
    print("\n" + "="*60)
    print("EVALUATION ON TEST SET")
    print("="*60)
    
    checkpoint = torch.load(output_dir / "best_model.pt")
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Best model loaded from epoch {checkpoint['epoch']}")
    
    # Evaluate on test set
    test_results = evaluate(model, test_loader, criterion, device, return_predictions=True)
    
    print(f"Test Loss: {test_results['loss']:.4f}")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test Precision: {test_results['precision']:.4f}")
    print(f"Test Recall: {test_results['recall']:.4f}")
    print(f"Test F1: {test_results['f1']:.4f}")
    
    # Print confusion matrix
    cm = test_results['confusion_matrix']
    print(f"\nConfusion Matrix:")
    print(f"  Normal: {cm[0,0]} correct, {cm[0,1]} misclassified as Tumor")
    print(f"  Tumor:  {cm[1,1]} correct, {cm[1,0]} misclassified as Normal")
    
    # Sensitivity and Specificity
    sensitivity = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
    specificity = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
    print(f"\nSensitivity (Recall for Tumor): {sensitivity:.4f}")
    print(f"Specificity (Recall for Normal): {specificity:.4f}")
    
    # Save results
    results_file = output_dir / "test_results.json"
    results_to_save = {
        'test_loss': float(test_results['loss']),
        'test_accuracy': float(test_results['accuracy']),
        'test_precision': float(test_results['precision']),
        'test_recall': float(test_results['recall']),
        'test_f1': float(test_results['f1']),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'confusion_matrix': cm.tolist(),
        'training_time_seconds': elapsed_time.total_seconds()
    }
    
    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)
    print(f"\n✓ Results saved to {results_file}")
    
    # Save final model
    final_model_path = output_dir / "final_model.pt"
    torch.save(model.state_dict(), final_model_path)
    print(f"✓ Final model saved to {final_model_path}")
    
    writer.close()
    print("\n✓ Training completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train improved brain tumor detection model"
    )
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Path to data directory with tumor/ and normal/ subdirectories')
    
    # Model arguments
    parser.add_argument('--model-type', type=str, default='improved_unet',
                       choices=['improved_unet', 'classifier_unet'],
                       help='Type of model to use')
    parser.add_argument('--init-features', type=int, default=32,
                       help='Initial number of feature maps')
    parser.add_argument('--dropout-rate', type=float, default=0.2,
                       help='Dropout rate for regularization')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay for L2 regularization')
    parser.add_argument('--patience', type=int, default=15,
                       help='Early stopping patience')
    parser.add_argument('--weighted-loss', action='store_true',
                       help='Use weighted loss for class imbalance')
    
    # Image arguments
    parser.add_argument('--image-size', type=int, default=224,
                       help='Input image size')
    
    # System arguments
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--output-dir', type=str, default='./training_results',
                       help='Output directory for models and logs')
    
    args = parser.parse_args()
    
    main(args)
