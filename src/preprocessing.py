"""
Signal preprocessing for EMG data
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt
from src.config import *


def bandpass_filter(data, lowcut=BANDPASS_LOW, highcut=BANDPASS_HIGH, fs=SAMPLING_RATE, order=4):
    """
    Apply bandpass filter to EMG signal
    
    Args:
        data: Input signal (can be 1D or 2D)
        lowcut: Low cutoff frequency (Hz)
        highcut: High cutoff frequency (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
        
    Returns:
        Filtered signal
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Skip filtering if parameters are invalid
    if low >= 1 or high >= 1 or low <= 0 or high <= 0:
        print(f"Warning: Skipping bandpass filter (invalid parameters: low={low:.3f}, high={high:.3f})")
        return data
    
    b, a = butter(order, [low, high], btype='band')
    
    if data.ndim == 1:
        return filtfilt(b, a, data)
    else:
        # Apply filter to each channel
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            filtered_data[i] = filtfilt(b, a, data[i])
        return filtered_data


def normalize_signal(data, method='zscore'):
    """
    Normalize EMG signal
    
    Args:
        data: Input signal (channels x time_points)
        method: 'zscore', 'minmax', or 'rms'
        
    Returns:
        Normalized signal
    """
    if method == 'zscore':
        # Z-score normalization (mean=0, std=1)
        mean = np.mean(data, axis=-1, keepdims=True)
        std = np.std(data, axis=-1, keepdims=True)
        std[std == 0] = 1  # Avoid division by zero
        return (data - mean) / std
    
    elif method == 'minmax':
        # Min-max normalization (0 to 1)
        min_val = np.min(data, axis=-1, keepdims=True)
        max_val = np.max(data, axis=-1, keepdims=True)
        range_val = max_val - min_val
        range_val[range_val == 0] = 1  # Avoid division by zero
        return (data - min_val) / range_val
    
    elif method == 'rms':
        # RMS normalization
        rms = np.sqrt(np.mean(data**2, axis=-1, keepdims=True))
        rms[rms == 0] = 1  # Avoid division by zero
        return data / rms
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def remove_baseline_wander(data, fs=SAMPLING_RATE):
    """
    Remove baseline wander using high-pass filter
    
    Args:
        data: Input signal
        fs: Sampling frequency
        
    Returns:
        Signal with baseline removed
    """
    # High-pass filter at 10 Hz to remove baseline wander
    nyquist = 0.5 * fs
    cutoff = 10 / nyquist
    b, a = butter(4, cutoff, btype='high')
    
    if data.ndim == 1:
        return filtfilt(b, a, data)
    else:
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            filtered_data[i] = filtfilt(b, a, data[i])
        return filtered_data


def rectify_signal(data):
    """
    Full-wave rectification of EMG signal
    
    Args:
        data: Input signal
        
    Returns:
        Rectified signal (absolute value)
    """
    return np.abs(data)


def smooth_signal(data, window_length=11, polyorder=3):
    """
    Smooth signal using Savitzky-Golay filter
    
    Args:
        data: Input signal
        window_length: Length of filter window (must be odd)
        polyorder: Order of polynomial
        
    Returns:
        Smoothed signal
    """
    if window_length % 2 == 0:
        window_length += 1
    
    if data.ndim == 1:
        return signal.savgol_filter(data, window_length, polyorder)
    else:
        smoothed_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            smoothed_data[i] = signal.savgol_filter(data[i], window_length, polyorder)
        return smoothed_data


def preprocess_signal(data, apply_bandpass=True, apply_normalization=True, 
                     apply_rectification=False, apply_smoothing=False):
    """
    Complete preprocessing pipeline for EMG signal
    
    Args:
        data: Input signal (channels x time_points)
        apply_bandpass: Apply bandpass filter
        apply_normalization: Apply normalization
        apply_rectification: Apply full-wave rectification
        apply_smoothing: Apply smoothing
        
    Returns:
        Preprocessed signal
    """
    processed = data.copy()
    
    if apply_bandpass:
        processed = bandpass_filter(processed)
    
    if apply_rectification:
        processed = rectify_signal(processed)
    
    if apply_smoothing:
        processed = smooth_signal(processed)
    
    if apply_normalization:
        processed = normalize_signal(processed, method='zscore')
    
    return processed


def preprocess_dataset(X, verbose=True):
    """
    Preprocess entire dataset
    
    Args:
        X: Dataset (n_samples, n_channels, n_timepoints)
        verbose: Print progress
        
    Returns:
        Preprocessed dataset
    """
    if verbose:
        print("Preprocessing dataset...")
    
    X_processed = np.zeros_like(X)
    
    for i in range(len(X)):
        X_processed[i] = preprocess_signal(X[i])
        
        if verbose and (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(X)} samples")
    
    if verbose:
        print(f"âœ“ Preprocessing complete: {len(X)} samples processed")
    
    return X_processed


if __name__ == "__main__":
    # Test preprocessing
    print("Testing preprocessing pipeline...")
    
    # Create a test signal
    fs = SAMPLING_RATE
    t = np.linspace(0, 1, fs)
    test_signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.random.randn(fs)
    
    # Apply preprocessing
    filtered = bandpass_filter(test_signal)
    normalized = normalize_signal(filtered)
    
    print(f"Original signal: mean={test_signal.mean():.3f}, std={test_signal.std():.3f}")
    print(f"Filtered signal: mean={filtered.mean():.3f}, std={filtered.std():.3f}")
    print(f"Normalized signal: mean={normalized.mean():.3f}, std={normalized.std():.3f}")
    print("\nâœ“ Preprocessing test completed successfully!")

