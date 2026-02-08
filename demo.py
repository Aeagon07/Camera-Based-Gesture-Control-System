"""
Interactive demonstration of EMG gesture recognition system
"""

import os
import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.data_loader import load_dataset, get_gesture_name
from src.pipeline import EMGPipeline
from src.command_mapper import CommandMapper
from src.visualization import plot_emg_signal


def demo_single_prediction():
    """Demonstrate single signal prediction"""
    print("\n" + "="*70)
    print(" "*15 + "EMG GESTURE RECOGNITION DEMO")
    print(" "*20 + "Single Prediction")
    print("="*70 + "\n")
    
    # Check if model exists
    if not os.path.exists(BEST_MODEL_PATH):
        print("Error: No trained model found!")
        print(f"Expected model at: {BEST_MODEL_PATH}")
        print("\nPlease run 'python train.py' first to train a model.")
        return
    
    # Load dataset to get real examples
    print("Loading sample EMG signals...")
    X, y = load_dataset(use_synthetic=True)
    
    # Select a random sample
    idx = np.random.randint(0, len(X))
    sample_signal = X[idx]
    true_label = y[idx]
    true_gesture = get_gesture_name(true_label)
    
    print(f"\nSelected sample {idx}")
    print(f"True gesture: {true_gesture} (class {true_label})")
    
    # Visualize the signal
    print("\nVisualizing EMG signal...")
    plot_emg_signal(sample_signal, title=f"EMG Signal - True Gesture: {true_gesture}",
                   save_path=os.path.join(OUTPUTS_DIR, 'demo_signal.png'))
    
    # Determine if model is Keras
    is_keras = BEST_MODEL_PATH.endswith('.h5')
    
    # Create pipeline
    print("\nInitializing prediction pipeline...")
    pipeline = EMGPipeline(BEST_MODEL_PATH, SCALER_PATH, is_keras)
    
    # Make prediction
    print("\nProcessing signal through pipeline...")
    print("  1. Preprocessing (filtering, normalization)")
    print("  2. Feature extraction (MAV, RMS, VAR, WL, ZC, SSC)")
    print("  3. Model prediction")
    print("  4. Command mapping")
    
    result = pipeline.predict(sample_signal, return_details=True)
    
    # Display results
    print("\n" + "="*70)
    print("PREDICTION RESULTS")
    print("="*70)
    print(f"True Gesture:      {true_gesture}")
    print(f"Predicted Gesture: {get_gesture_name(result['gesture_id'])}")
    print(f"Confidence:        {result['confidence']:.2%}")
    print(f"Robotic Command:   {result['command']}")
    print("="*70)
    
    # Show command description
    mapper = CommandMapper()
    description = mapper.get_command_description(result['command'])
    print(f"\nCommand Action: {description}")
    
    # Check if prediction is correct
    if result['gesture_id'] == true_label:
        print("\nâœ“ Prediction is CORRECT!")
    else:
        print("\nâœ— Prediction is INCORRECT")
    
    print("\n" + "="*70 + "\n")


def demo_batch_prediction():
    """Demonstrate batch prediction"""
    print("\n" + "="*70)
    print(" "*15 + "EMG GESTURE RECOGNITION DEMO")
    print(" "*20 + "Batch Prediction")
    print("="*70 + "\n")
    
    # Check if model exists
    if not os.path.exists(BEST_MODEL_PATH):
        print("Error: No trained model found!")
        print(f"Expected model at: {BEST_MODEL_PATH}")
        print("\nPlease run 'python train.py' first to train a model.")
        return
    
    # Load dataset
    print("Loading sample EMG signals...")
    X, y = load_dataset(use_synthetic=True)
    
    # Select multiple random samples
    n_samples = 10
    indices = np.random.choice(len(X), n_samples, replace=False)
    sample_signals = X[indices]
    true_labels = y[indices]
    
    # Determine if model is Keras
    is_keras = BEST_MODEL_PATH.endswith('.h5')
    
    # Create pipeline
    print("\nInitializing prediction pipeline...")
    pipeline = EMGPipeline(BEST_MODEL_PATH, SCALER_PATH, is_keras)
    
    # Make predictions
    print(f"\nProcessing {n_samples} signals...")
    commands = []
    predictions = []
    
    for i, signal in enumerate(sample_signals):
        result = pipeline.predict(signal, return_details=True)
        commands.append(result['command'])
        predictions.append(result['gesture_id'])
        print(f"  Processed signal {i+1}/{n_samples}")
    
    # Display results
    print("\n" + "="*70)
    print("BATCH PREDICTION RESULTS")
    print("="*70)
    print(f"{'#':<5} {'True Gesture':<15} {'Predicted':<15} {'Command':<12} {'Status'}")
    print("-"*70)
    
    correct = 0
    for i in range(n_samples):
        true_gesture = get_gesture_name(true_labels[i])
        pred_gesture = get_gesture_name(predictions[i])
        status = "âœ“" if predictions[i] == true_labels[i] else "âœ—"
        if predictions[i] == true_labels[i]:
            correct += 1
        
        print(f"{i+1:<5} {true_gesture:<15} {pred_gesture:<15} {commands[i]:<12} {status}")
    
    accuracy = correct / n_samples
    print("="*70)
    print(f"Accuracy: {correct}/{n_samples} ({accuracy:.1%})")
    print("="*70 + "\n")


def demo_command_sequence():
    """Demonstrate command sequence generation"""
    print("\n" + "="*70)
    print(" "*15 + "EMG GESTURE RECOGNITION DEMO")
    print(" "*18 + "Command Sequence Generation")
    print("="*70 + "\n")
    
    # Check if model exists
    if not os.path.exists(BEST_MODEL_PATH):
        print("Error: No trained model found!")
        print(f"Expected model at: {BEST_MODEL_PATH}")
        print("\nPlease run 'python train.py' first to train a model.")
        return
    
    # Load dataset
    print("Loading sample EMG signals...")
    X, y = load_dataset(use_synthetic=True)
    
    # Select a sequence of samples
    n_sequence = 20
    indices = np.random.choice(len(X), n_sequence, replace=False)
    sequence_signals = X[indices]
    
    # Determine if model is Keras
    is_keras = BEST_MODEL_PATH.endswith('.h5')
    
    # Create pipeline
    print("\nInitializing prediction pipeline...")
    pipeline = EMGPipeline(BEST_MODEL_PATH, SCALER_PATH, is_keras)
    
    # Generate command sequence
    print(f"\nGenerating command sequence from {n_sequence} signals...")
    commands = pipeline.predict_batch(sequence_signals)
    
    # Display sequence
    print("\n" + "="*70)
    print("COMMAND SEQUENCE")
    print("="*70)
    print(" â†’ ".join(commands))
    print("="*70)
    
    # Show command distribution
    print("\nCommand Distribution:")
    unique_commands, counts = np.unique(commands, return_counts=True)
    for cmd, count in zip(unique_commands, counts):
        print(f"  {cmd}: {count} times ({count/n_sequence*100:.1f}%)")
    
    print("\n" + "="*70 + "\n")


def main():
    """Main demo function"""
    print("\n" + "="*70)
    print(" "*10 + "EMG GESTURE RECOGNITION SYSTEM - DEMO")
    print("="*70)
    print("\nThis demo showcases the end-to-end EMG gesture recognition pipeline:")
    print("  â€¢ Signal preprocessing and feature extraction")
    print("  â€¢ Machine learning-based gesture classification")
    print("  â€¢ Gesture-to-command mapping for robotic control")
    print("\nAvailable demos:")
    print("  1. Single Prediction Demo")
    print("  2. Batch Prediction Demo")
    print("  3. Command Sequence Demo")
    print("  4. Run All Demos")
    
    choice = input("\nSelect demo (1-4) or press Enter for all: ").strip()
    
    if choice == '1':
        demo_single_prediction()
    elif choice == '2':
        demo_batch_prediction()
    elif choice == '3':
        demo_command_sequence()
    else:
        demo_single_prediction()
        demo_batch_prediction()
        demo_command_sequence()
    
    print("\nâœ“ Demo completed!")
    print(f"\nVisualizations saved to: {OUTPUTS_DIR}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

