"""
Comprehensive Evaluation Module
- Confusion Matrix visualization
- Precision, Recall, F1 scores
- ROC and AUC curves
- Per-class metrics
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score,
    precision_recall_curve, f1_score
)
import seaborn as sns
from pathlib import Path


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, class_names=None):
        """
        Args:
            class_names: List of class names (default: ['Normal', 'Tumor'])
        """
        self.class_names = class_names or ['Normal', 'Tumor']
    
    def compute_metrics(self, y_true, y_pred, y_probs=None):
        """
        Compute comprehensive metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_probs: Predicted probabilities for positive class
            
        Returns:
            Dictionary with all metrics
        """
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Basic metrics
        tn, fp, fn, tp = cm.ravel()
        
        # Sensitivity (Recall for positive class) = TP / (TP + FN)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # Specificity (Recall for negative class) = TN / (TN + FP)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Precision for positive class = TP / (TP + FP)
        precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        # Precision for negative class = TN / (TN + FN)
        precision_neg = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # False Positive Rate = FP / (FP + TN)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # False Negative Rate = FN / (FN + TP)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Overall metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        
        # F1 score
        f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        
        results = {
            'confusion_matrix': cm,
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'accuracy': float(accuracy),
            'sensitivity': float(sensitivity),  # Recall for tumor
            'specificity': float(specificity),  # Recall for normal
            'precision_tumor': float(precision_pos),
            'precision_normal': float(precision_neg),
            'fpr': float(fpr),  # False positive rate (important for medical!)
            'fnr': float(fnr),  # False negative rate (also important!)
            'f1_tumor': float(f1_pos),
        }
        
        # ROC-AUC if probabilities available
        if y_probs is not None:
            try:
                fpr_roc, tpr_roc, thresholds = roc_curve(y_true, y_probs)
                auc_score = auc(fpr_roc, tpr_roc)
                results['roc_curve'] = (fpr_roc, tpr_roc)
                results['auc'] = float(auc_score)
                
                # Find optimal threshold
                j_index = tpr_roc - fpr_roc
                optimal_idx = np.argmax(j_index)
                results['optimal_threshold'] = float(thresholds[optimal_idx])
                results['optimal_specificity'] = float(1 - fpr_roc[optimal_idx])
                results['optimal_sensitivity'] = float(tpr_roc[optimal_idx])
            except Exception as e:
                print(f"Warning: Could not compute ROC-AUC: {e}")
        
        return results
    
    def plot_confusion_matrix(self, cm, output_path=None):
        """
        Plot confusion matrix
        
        Args:
            cm: Confusion matrix
            output_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   ax=ax, cbar=True)
        
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        ax.set_title('Confusion Matrix')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrix saved to {output_path}")
        
        plt.show()
    
    def plot_roc_curve(self, fpr, tpr, auc_score, output_path=None):
        """
        Plot ROC curve
        
        Args:
            fpr: False positive rate
            tpr: True positive rate (sensitivity)
            auc_score: AUC score
            output_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(fpr, tpr, color='blue', lw=2, 
               label=f'ROC Curve (AUC = {auc_score:.3f})')
        ax.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', 
               label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate (1 - Specificity)')
        ax.set_ylabel('True Positive Rate (Sensitivity)')
        ax.set_title('ROC Curve')
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ ROC curve saved to {output_path}")
        
        plt.show()
    
    def print_classification_report(self, metrics):
        """Print formatted classification report"""
        print("\n" + "="*70)
        print("CLASSIFICATION METRICS")
        print("="*70)
        
        print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
        print(f"AUC-ROC: {metrics.get('auc', 'N/A')}")
        
        print(f"\n{'Metric':<25} {'Normal':<15} {'Tumor':<15}")
        print("-" * 55)
        
        # Sensitivity/Recall
        print(f"{'Recall (Sensitivity)':<25} {metrics['specificity']:<15.4f} {metrics['sensitivity']:<15.4f}")
        
        # Precision
        print(f"{'Precision':<25} {metrics['precision_normal']:<15.4f} {metrics['precision_tumor']:<15.4f}")
        
        # F1
        # f1_normal = 2 * metrics['precision_normal'] * metrics['specificity'] / \
        #            (metrics['precision_normal'] + metrics['specificity'] + 1e-6)
        print(f"{'F1 Score':<25} {'N/A':<15} {metrics['f1_tumor']:<15.4f}")
        
        print("\n" + "-"*70)
        print(f"False Positive Rate: {metrics['fpr']:.4f} (Type I error - important!)")
        print(f"False Negative Rate: {metrics['fnr']:.4f} (Type II error - important!)")
        print("="*70)
        
        # Medical significance
        print("\nMEDICAL INTERPRETATION:")
        print(f"  • Sensitivity (Tumor Recall): {metrics['sensitivity']:.2%}")
        print(f"    → Out of actual tumors, {metrics['sensitivity']:.2%} are correctly identified")
        print(f"  • Specificity (Normal Recall): {metrics['specificity']:.2%}")
        print(f"    → Out of normal scans, {metrics['specificity']:.2%} are correctly identified")
        print(f"  • False Positive Rate: {metrics['fpr']:.2%}")
        print(f"    → {metrics['fpr']:.2%} of normal scans are incorrectly flagged as tumor")
        print(f"    → This can cause unnecessary patient anxiety and follow-up tests")
        print(f"  • False Negative Rate: {metrics['fnr']:.2%}")
        print(f"    → {metrics['fnr']:.2%} of actual tumors are missed")
        print(f"    → This is dangerous as tumors need immediate medical attention")
        print("="*70 + "\n")
    
    def print_confusion_matrix_report(self, cm):
        """Print formatted confusion matrix report"""
        tn, fp, fn, tp = cm.ravel()
        
        print("\n" + "="*70)
        print("CONFUSION MATRIX BREAKDOWN")
        print("="*70)
        print(f"\nTrue Negatives (TN): {tn}")
        print(f"  → Normal scans correctly classified as normal")
        print(f"\nFalse Positives (FP): {fp}")
        print(f"  → Normal scans incorrectly classified as tumor ⚠ PROBLEM")
        print(f"\nFalse Negatives (FN): {fn}")
        print(f"  → Tumor scans incorrectly classified as normal ⚠ PROBLEM")
        print(f"\nTrue Positives (TP): {tp}")
        print(f"  → Tumor scans correctly classified as tumor")
        print("="*70 + "\n")


def evaluate_model(y_true, y_pred, y_probs=None, class_names=None, output_dir=None):
    """
    Comprehensive model evaluation
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_probs: Predicted probabilities
        class_names: Class names
        output_dir: Optional directory to save plots
        
    Returns:
        Dictionary with all metrics
    """
    evaluator = ModelEvaluator(class_names)
    metrics = evaluator.compute_metrics(y_true, y_pred, y_probs)
    
    # Create output directory if specified
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Print report
    evaluator.print_classification_report(metrics)
    evaluator.print_confusion_matrix_report(metrics['confusion_matrix'])
    
    # Plot confusion matrix
    cm_path = (output_dir / "confusion_matrix.png") if output_dir else None
    evaluator.plot_confusion_matrix(metrics['confusion_matrix'], cm_path)
    
    # Plot ROC curve if available
    if 'roc_curve' in metrics:
        roc_path = (output_dir / "roc_curve.png") if output_dir else None
        fpr, tpr = metrics['roc_curve']
        evaluator.plot_roc_curve(fpr, tpr, metrics.get('auc', 0), roc_path)
    
    return metrics


# Example usage
if __name__ == "__main__":
    # Example: Create synthetic data and evaluate
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1])
    y_pred = np.array([0, 0, 1, 0, 0, 1, 1, 0, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.9, 0.4, 0.1, 0.8, 0.95, 0.05, 0.6, 0.85])
    
    metrics = evaluate_model(y_true, y_pred, y_probs, 
                           class_names=['Normal', 'Tumor'],
                           output_dir='./eval_results')
