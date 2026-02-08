"""
Data loading and management for EMG dataset
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import *


def create_synthetic_emg_dataset(n_samples=1000, n_channels=8, save=True):
    """
    Create a synthetic EMG dataset for demonstration purposes.
    This simulates EMG signals for 5 different gestures.
    
    Args:
        n_samples: Number of samples per gesture class
        n_channels: Number of EMG channels (sensors)
        save: Whether to save the dataset to disk
        
    Returns:
        X: EMG signals (n_samples * n_gestures, n_channels, window_size)
        y: Labels (n_samples * n_gestures,)
    """
    np.random.seed(RANDOM_STATE)
    
    n_gestures = 5
    all_signals = []
    all_labels = []
    
    # Define characteristic patterns for each gesture
    gesture_patterns = {
        0: {'amplitude': 0.1, 'frequency': 5},    # REST - low amplitude, low frequency
        1: {'amplitude': 0.8, 'frequency': 30},   # GRIP - high amplitude, high frequency
        2: {'amplitude': 0.5, 'frequency': 20},   # RELEASE - medium amplitude, medium frequency
        3: {'amplitude': 0.7, 'frequency': 25},   # MOVE_UP - high amplitude, medium-high frequency
        4: {'amplitude': 0.6, 'frequency': 22},   # MOVE_DOWN - medium-high amplitude, medium frequency
    }
    
    for gesture_id in range(n_gestures):
        pattern = gesture_patterns[gesture_id]
        
        for _ in range(n_samples):
            # Generate signal for each channel
            signal = np.zeros((n_channels, WINDOW_SIZE))
            
            for ch in range(n_channels):
                # Base sinusoidal pattern with noise
                t = np.linspace(0, 1, WINDOW_SIZE)
                base_signal = pattern['amplitude'] * np.sin(2 * np.pi * pattern['frequency'] * t)
                
                # Add harmonics for realism
                base_signal += 0.2 * pattern['amplitude'] * np.sin(4 * np.pi * pattern['frequency'] * t)
                
                # Add Gaussian noise
                noise = np.random.normal(0, 0.1, WINDOW_SIZE)
                
                # Add channel-specific variation
                channel_variation = np.random.uniform(0.8, 1.2)
                
                signal[ch] = (base_signal + noise) * channel_variation
            
            all_signals.append(signal)
            all_labels.append(gesture_id)
    
    X = np.array(all_signals)
    y = np.array(all_labels)
    
    # Shuffle the data
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    if save:
        os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
        np.save(os.path.join(PROCESSED_DATA_PATH, 'X_data.npy'), X)
        np.save(os.path.join(PROCESSED_DATA_PATH, 'y_labels.npy'), y)
        print(f"âœ“ Saved synthetic dataset: {X.shape[0]} samples, {n_channels} channels")
    
    return X, y


def load_dataset(use_synthetic=True):
    """
    Load EMG dataset. If real dataset is not available, create synthetic data.
    
    Args:
        use_synthetic: If True, create/load synthetic dataset
        
    Returns:
        X: EMG signals
        y: Labels
    """
    # Check if processed data exists
    X_path = os.path.join(PROCESSED_DATA_PATH, 'X_data.npy')
    y_path = os.path.join(PROCESSED_DATA_PATH, 'y_labels.npy')
    
    if os.path.exists(X_path) and os.path.exists(y_path):
        print("Loading existing dataset...")
        X = np.load(X_path)
        y = np.load(y_path)
        print(f"âœ“ Loaded dataset: {X.shape[0]} samples, {X.shape[1]} channels, {X.shape[2]} time points")
    else:
        if use_synthetic:
            print("Creating synthetic EMG dataset...")
            X, y = create_synthetic_emg_dataset()
        else:
            raise FileNotFoundError("No dataset found. Set use_synthetic=True to create synthetic data.")
    
    return X, y


def split_dataset(X, y, test_size=TEST_SIZE, val_size=VALIDATION_SIZE, random_state=RANDOM_STATE):
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        X: Features
        y: Labels
        test_size: Proportion of test set
        val_size: Proportion of validation set (from training data)
        random_state: Random seed
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Second split: separate validation set from training
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )
    
    print(f"\nDataset split:")
    print(f"  Training:   {X_train.shape[0]} samples")
    print(f"  Validation: {X_val.shape[0]} samples")
    print(f"  Test:       {X_test.shape[0]} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_gesture_name(label):
    """Convert numeric label to gesture name"""
    return GESTURE_COMMAND_MAP.get(label, 'UNKNOWN')


def get_dataset_info(X, y):
    """
    Print dataset information
    
    Args:
        X: Features
        y: Labels
    """
    print("\n" + "="*50)
    print("DATASET INFORMATION")
    print("="*50)
    print(f"Total samples: {X.shape[0]}")
    print(f"Channels: {X.shape[1]}")
    print(f"Time points per sample: {X.shape[2]}")
    print(f"\nGesture distribution:")
    
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        gesture_name = get_gesture_name(label)
        print(f"  {gesture_name} (class {label}): {count} samples ({count/len(y)*100:.1f}%)")
    print("="*50 + "\n")


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")
    X, y = load_dataset(use_synthetic=True)
    get_dataset_info(X, y)
    
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    print("\nâœ“ Data loader test completed successfully!")

