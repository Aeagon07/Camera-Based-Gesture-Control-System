"""
Visualization utilities for EMG data and results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from src.config import *
import os


# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_emg_signal(signal, title="EMG Signal", save_path=None):
    """
    Plot multi-channel EMG signal
    
    Args:
        signal: 2D array (n_channels x n_timepoints)
        title: Plot title
        save_path: Path to save figure (optional)
    """
    n_channels = signal.shape[0]
    n_timepoints = signal.shape[1]
    time = np.arange(n_timepoints) / SAMPLING_RATE
    
    fig, axes = plt.subplots(n_channels, 1, figsize=(12, 2*n_channels))
    
    if n_channels == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        ax.plot(time, signal[i], linewidth=0.8)
        ax.set_ylabel(f'Channel {i+1}')
        ax.grid(True, alpha=0.3)
        
        if i == 0:
            ax.set_title(title, fontsize=14, fontweight='bold')
        if i == n_channels - 1:
            ax.set_xlabel('Time (s)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        print(f"âœ“ Saved plot to {save_path}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save figure (optional)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Get gesture names
    labels = [GESTURE_COMMAND_MAP[i] for i in range(len(cm))]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        print(f"âœ“ Saved confusion matrix to {save_path}")
    
    plt.show()


def plot_model_comparison(metrics_dict, save_path=None):
    """
    Plot comparison of multiple models
    
    Args:
        metrics_dict: Dictionary of {model_name: metrics_dict}
        save_path: Path to save figure (optional)
    """
    models = list(metrics_dict.keys())
    metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
    
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metric_names):
        values = [metrics_dict[model][metric] for model in models]
        ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        print(f"âœ“ Saved model comparison to {save_path}")
    
    plt.show()


def plot_feature_importance(feature_importance, feature_names, top_n=20, save_path=None):
    """
    Plot feature importance
    
    Args:
        feature_importance: Array of feature importances
        feature_names: List of feature names
        top_n: Number of top features to show
        save_path: Path to save figure (optional)
    """
    # Get top N features
    indices = np.argsort(feature_importance)[-top_n:]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), feature_importance[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Importance', fontsize=12, fontweight='bold')
    plt.title(f'Top {top_n} Feature Importances', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        print(f"âœ“ Saved feature importance to {save_path}")
    
    plt.show()


def plot_training_history(history, save_path=None):
    """
    Plot neural network training history
    
    Args:
        history: Keras training history object
        save_path: Path to save figure (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        print(f"âœ“ Saved training history to {save_path}")
    
    plt.show()


def plot_gesture_examples(X, y, n_examples=5, save_path=None):
    """
    Plot example signals for each gesture class
    
    Args:
        X: Signal data (n_samples, n_channels, n_timepoints)
        y: Labels
        n_examples: Number of examples per class
        save_path: Path to save figure (optional)
    """
    n_classes = len(np.unique(y))
    
    fig, axes = plt.subplots(n_classes, n_examples, figsize=(15, 10))
    
    for class_id in range(n_classes):
        # Get indices for this class
        class_indices = np.where(y == class_id)[0][:n_examples]
        
        for i, idx in enumerate(class_indices):
            ax = axes[class_id, i] if n_classes > 1 else axes[i]
            
            # Plot first channel only for simplicity
            signal = X[idx, 0, :]
            time = np.arange(len(signal)) / SAMPLING_RATE
            
            ax.plot(time, signal, linewidth=0.8)
            ax.set_ylim([-3, 3])
            
            if i == 0:
                gesture_name = GESTURE_COMMAND_MAP[class_id]
                ax.set_ylabel(gesture_name, fontsize=10, fontweight='bold')
            
            if class_id == 0:
                ax.set_title(f'Example {i+1}', fontsize=10)
            
            if class_id == n_classes - 1:
                ax.set_xlabel('Time (s)', fontsize=8)
            
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('EMG Signal Examples by Gesture', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        print(f"âœ“ Saved gesture examples to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    print("Testing visualization module...")
    
    # Create test data
    test_signal = np.random.randn(8, 200)
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 3, 0, 1, 2, 4, 4])
    
    # Test confusion matrix
    plot_confusion_matrix(y_true, y_pred)
    
    print("\nâœ“ Visualization test completed successfully!")

