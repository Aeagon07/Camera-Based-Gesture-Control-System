"""
Feature extraction from EMG signals
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.fft import fft, fftfreq
from src.config import *


def mean_absolute_value(signal):
    """Calculate Mean Absolute Value (MAV)"""
    return np.mean(np.abs(signal))


def root_mean_square(signal):
    """Calculate Root Mean Square (RMS)"""
    return np.sqrt(np.mean(signal**2))


def variance(signal):
    """Calculate Variance (VAR)"""
    return np.var(signal)


def waveform_length(signal):
    """Calculate Waveform Length (WL)"""
    return np.sum(np.abs(np.diff(signal)))


def zero_crossings(signal, threshold=0.01):
    """
    Calculate Zero Crossings (ZC)
    
    Args:
        signal: Input signal
        threshold: Threshold to avoid noise-induced crossings
    """
    sign_changes = np.diff(np.sign(signal))
    zc = np.sum(np.abs(sign_changes) > threshold)
    return zc


def slope_sign_changes(signal, threshold=0.01):
    """
    Calculate Slope Sign Changes (SSC)
    
    Args:
        signal: Input signal
        threshold: Threshold to avoid noise-induced changes
    """
    diff_signal = np.diff(signal)
    sign_changes = np.diff(np.sign(diff_signal))
    ssc = np.sum(np.abs(sign_changes) > threshold)
    return ssc


def mean_frequency(signal, fs=SAMPLING_RATE):
    """
    Calculate Mean Frequency (MNF)
    
    Args:
        signal: Input signal
        fs: Sampling frequency
    """
    # Compute power spectral density
    freqs, psd = scipy_signal.welch(signal, fs=fs)
    
    # Calculate mean frequency
    mnf = np.sum(freqs * psd) / np.sum(psd)
    return mnf


def median_frequency(signal, fs=SAMPLING_RATE):
    """
    Calculate Median Frequency (MDF)
    
    Args:
        signal: Input signal
        fs: Sampling frequency
    """
    # Compute power spectral density
    freqs, psd = scipy_signal.welch(signal, fs=fs)
    
    # Calculate cumulative sum
    cumsum_psd = np.cumsum(psd)
    total_power = cumsum_psd[-1]
    
    # Find median frequency
    median_idx = np.where(cumsum_psd >= total_power / 2)[0]
    if len(median_idx) > 0:
        mdf = freqs[median_idx[0]]
    else:
        mdf = 0
    
    return mdf


def extract_time_domain_features(signal):
    """
    Extract all time-domain features from a single channel
    
    Args:
        signal: 1D signal array
        
    Returns:
        Dictionary of features
    """
    features = {
        'MAV': mean_absolute_value(signal),
        'RMS': root_mean_square(signal),
        'VAR': variance(signal),
        'WL': waveform_length(signal),
        'ZC': zero_crossings(signal),
        'SSC': slope_sign_changes(signal),
    }
    return features


def extract_frequency_domain_features(signal, fs=SAMPLING_RATE):
    """
    Extract frequency-domain features from a single channel
    
    Args:
        signal: 1D signal array
        fs: Sampling frequency
        
    Returns:
        Dictionary of features
    """
    features = {
        'MNF': mean_frequency(signal, fs),
        'MDF': median_frequency(signal, fs),
    }
    return features


def extract_features_from_signal(signal, use_frequency=USE_FREQUENCY_FEATURES):
    """
    Extract all features from a multi-channel signal
    
    Args:
        signal: 2D array (n_channels x n_timepoints)
        use_frequency: Whether to include frequency-domain features
        
    Returns:
        1D feature vector
    """
    n_channels = signal.shape[0]
    all_features = []
    
    for ch in range(n_channels):
        channel_signal = signal[ch]
        
        # Time-domain features
        td_features = extract_time_domain_features(channel_signal)
        all_features.extend(td_features.values())
        
        # Frequency-domain features (optional)
        if use_frequency:
            fd_features = extract_frequency_domain_features(channel_signal)
            all_features.extend(fd_features.values())
    
    return np.array(all_features)


def extract_features_from_dataset(X, use_frequency=USE_FREQUENCY_FEATURES, verbose=True):
    """
    Extract features from entire dataset
    
    Args:
        X: Dataset (n_samples, n_channels, n_timepoints)
        use_frequency: Whether to include frequency-domain features
        verbose: Print progress
        
    Returns:
        Feature matrix (n_samples, n_features)
    """
    if verbose:
        print("Extracting features from dataset...")
    
    n_samples = X.shape[0]
    
    # Extract features from first sample to determine feature dimension
    first_features = extract_features_from_signal(X[0], use_frequency)
    n_features = len(first_features)
    
    # Initialize feature matrix
    X_features = np.zeros((n_samples, n_features))
    X_features[0] = first_features
    
    # Extract features from remaining samples
    for i in range(1, n_samples):
        X_features[i] = extract_features_from_signal(X[i], use_frequency)
        
        if verbose and (i + 1) % 500 == 0:
            print(f"  Extracted features from {i + 1}/{n_samples} samples")
    
    if verbose:
        print(f"âœ“ Feature extraction complete: {n_samples} samples, {n_features} features per sample")
        print(f"  Features per channel: {n_features // X.shape[1]}")
        print(f"  Total features: {n_features}")
    
    return X_features


def get_feature_names(n_channels, use_frequency=USE_FREQUENCY_FEATURES):
    """
    Get names of all extracted features
    
    Args:
        n_channels: Number of EMG channels
        use_frequency: Whether frequency features are included
        
    Returns:
        List of feature names
    """
    feature_names = []
    
    time_features = ['MAV', 'RMS', 'VAR', 'WL', 'ZC', 'SSC']
    freq_features = ['MNF', 'MDF']
    
    for ch in range(n_channels):
        for feat in time_features:
            feature_names.append(f'Ch{ch+1}_{feat}')
        
        if use_frequency:
            for feat in freq_features:
                feature_names.append(f'Ch{ch+1}_{feat}')
    
    return feature_names


if __name__ == "__main__":
    # Test feature extraction
    print("Testing feature extraction...")
    
    # Create a test signal
    fs = SAMPLING_RATE
    t = np.linspace(0, 1, fs)
    test_signal = np.sin(2 * np.pi * 30 * t) + 0.1 * np.random.randn(fs)
    
    # Extract time-domain features
    td_features = extract_time_domain_features(test_signal)
    print("\nTime-domain features:")
    for name, value in td_features.items():
        print(f"  {name}: {value:.4f}")
    
    # Extract frequency-domain features
    fd_features = extract_frequency_domain_features(test_signal)
    print("\nFrequency-domain features:")
    for name, value in fd_features.items():
        print(f"  {name}: {value:.4f}")
    
    # Test multi-channel extraction
    test_multichannel = np.random.randn(8, 200)
    features = extract_features_from_signal(test_multichannel, use_frequency=False)
    print(f"\nMulti-channel features: {len(features)} features extracted")
    
    print("\nâœ“ Feature extraction test completed successfully!")

