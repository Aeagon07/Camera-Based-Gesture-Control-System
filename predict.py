"""
Prediction script for new EMG signals
"""

import os
import sys
import numpy as np
import argparse

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.pipeline import EMGPipeline
from src.command_mapper import CommandMapper


def predict_from_file(signal_file, model_path=BEST_MODEL_PATH, scaler_path=SCALER_PATH):
    """
    Predict gesture and command from EMG signal file
    
    Args:
        signal_file: Path to .npy file containing EMG signal
        model_path: Path to trained model
        scaler_path: Path to feature scaler
    """
    # Load signal
    print(f"Loading signal from {signal_file}...")
    signal = np.load(signal_file)
    
    print(f"Signal shape: {signal.shape}")
    
    # Determine if model is Keras
    is_keras = model_path.endswith('.h5')
    
    # Create pipeline
    print("\nInitializing pipeline...")
    pipeline = EMGPipeline(model_path, scaler_path, is_keras)
    
    # Make prediction
    print("\nMaking prediction...")
    result = pipeline.predict(signal, return_details=True)
    
    # Display results
    mapper = CommandMapper()
    mapper.print_command_info(result['gesture_id'], result['confidence'])
    
    return result


def predict_batch_from_file(signals_file, model_path=BEST_MODEL_PATH, scaler_path=SCALER_PATH):
    """
    Predict gestures for multiple signals
    
    Args:
        signals_file: Path to .npy file containing multiple EMG signals
        model_path: Path to trained model
        scaler_path: Path to feature scaler
    """
    # Load signals
    print(f"Loading signals from {signals_file}...")
    signals = np.load(signals_file)
    
    print(f"Signals shape: {signals.shape}")
    print(f"Number of signals: {signals.shape[0]}")
    
    # Determine if model is Keras
    is_keras = model_path.endswith('.h5')
    
    # Create pipeline
    print("\nInitializing pipeline...")
    pipeline = EMGPipeline(model_path, scaler_path, is_keras)
    
    # Make predictions
    print("\nMaking predictions...")
    commands = pipeline.predict_batch(signals)
    
    # Display results
    print("\n" + "="*50)
    print("BATCH PREDICTION RESULTS")
    print("="*50)
    for i, command in enumerate(commands):
        print(f"Signal {i+1}: {command}")
    print("="*50 + "\n")
    
    return commands


def test_mode():
    """Test mode with synthetic signal"""
    print("\n" + "="*50)
    print("TEST MODE - Using synthetic signal")
    print("="*50 + "\n")
    
    # Create a synthetic test signal
    test_signal = np.random.randn(8, 200)
    
    # Check if model exists
    if not os.path.exists(BEST_MODEL_PATH):
        print("Error: No trained model found!")
        print(f"Expected model at: {BEST_MODEL_PATH}")
        print("\nPlease run 'python train.py' first to train a model.")
        return
    
    # Determine if model is Keras
    is_keras = BEST_MODEL_PATH.endswith('.h5')
    
    # Create pipeline
    pipeline = EMGPipeline(BEST_MODEL_PATH, SCALER_PATH, is_keras)
    
    # Make prediction
    result = pipeline.predict(test_signal, return_details=True)
    
    # Display results
    mapper = CommandMapper()
    mapper.print_command_info(result['gesture_id'], result['confidence'])
    
    print("✓ Test mode completed successfully!")


def main():
    """Main prediction function"""
    parser = argparse.ArgumentParser(description='EMG Gesture Recognition - Prediction')
    parser.add_argument('--signal-file', type=str, help='Path to EMG signal file (.npy)')
    parser.add_argument('--batch', action='store_true', help='Batch prediction mode')
    parser.add_argument('--test-mode', action='store_true', help='Test mode with synthetic signal')
    parser.add_argument('--model', type=str, default=BEST_MODEL_PATH, help='Path to model file')
    parser.add_argument('--scaler', type=str, default=SCALER_PATH, help='Path to scaler file')
    
    args = parser.parse_args()
    
    if args.test_mode:
        test_mode()
    elif args.signal_file:
        if args.batch:
            predict_batch_from_file(args.signal_file, args.model, args.scaler)
        else:
            predict_from_file(args.signal_file, args.model, args.scaler)
    else:
        print("No input provided. Running in test mode...")
        test_mode()


if __name__ == "__main__":
    main()
