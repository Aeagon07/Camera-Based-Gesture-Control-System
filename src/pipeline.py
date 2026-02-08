"""
End-to-end prediction pipeline
"""

import numpy as np
import joblib
from src.config import *
from src.preprocessing import preprocess_signal
from src.feature_extraction import extract_features_from_signal
from src.command_mapper import CommandMapper
from src.model_training import load_model, load_scaler


class EMGPipeline:
    """End-to-end pipeline for EMG gesture recognition"""
    
    def __init__(self, model_path=None, scaler_path=None, is_keras=False):
        """
        Initialize pipeline
        
        Args:
            model_path: Path to trained model
            scaler_path: Path to feature scaler
            is_keras: Whether model is a Keras model
        """
        self.model = None
        self.scaler = None
        self.command_mapper = CommandMapper()
        self.is_keras = is_keras
        
        if model_path:
            self.load_model(model_path, is_keras)
        
        if scaler_path:
            self.load_scaler(scaler_path)
    
    def load_model(self, model_path, is_keras=False):
        """Load trained model"""
        self.model = load_model(model_path, is_keras)
        self.is_keras = is_keras
    
    def load_scaler(self, scaler_path):
        """Load feature scaler"""
        self.scaler = load_scaler(scaler_path)
    
    def preprocess(self, signal):
        """
        Preprocess raw EMG signal
        
        Args:
            signal: Raw EMG signal (n_channels x n_timepoints)
            
        Returns:
            Preprocessed signal
        """
        return preprocess_signal(signal)
    
    def extract_features(self, signal):
        """
        Extract features from preprocessed signal
        
        Args:
            signal: Preprocessed signal (n_channels x n_timepoints)
            
        Returns:
            Feature vector
        """
        features = extract_features_from_signal(signal)
        
        # Scale features if scaler is available
        if self.scaler is not None:
            features = self.scaler.transform(features.reshape(1, -1))[0]
        
        return features
    
    def predict_gesture(self, features):
        """
        Predict gesture from features
        
        Args:
            features: Feature vector
            
        Returns:
            Predicted gesture ID, confidence
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Reshape for prediction
        features_reshaped = features.reshape(1, -1)
        
        if self.is_keras:
            # Keras model returns probabilities
            probs = self.model.predict(features_reshaped, verbose=0)[0]
            gesture_id = np.argmax(probs)
            confidence = probs[gesture_id]
        else:
            # Scikit-learn model
            gesture_id = self.model.predict(features_reshaped)[0]
            
            # Get confidence if available
            if hasattr(self.model, 'predict_proba'):
                probs = self.model.predict_proba(features_reshaped)[0]
                confidence = probs[gesture_id]
            else:
                confidence = 1.0
        
        return gesture_id, confidence
    
    def map_to_command(self, gesture_id):
        """
        Map gesture to robotic command
        
        Args:
            gesture_id: Predicted gesture ID
            
        Returns:
            Command string
        """
        return self.command_mapper.map_gesture_to_command(gesture_id)
    
    def predict(self, raw_signal, return_details=False):
        """
        Complete prediction pipeline
        
        Args:
            raw_signal: Raw EMG signal (n_channels x n_timepoints)
            return_details: Whether to return detailed information
            
        Returns:
            Command string (or dict with details if return_details=True)
        """
        # Step 1: Preprocess
        preprocessed = self.preprocess(raw_signal)
        
        # Step 2: Extract features
        features = self.extract_features(preprocessed)
        
        # Step 3: Predict gesture
        gesture_id, confidence = self.predict_gesture(features)
        
        # Step 4: Map to command
        command = self.map_to_command(gesture_id)
        
        if return_details:
            return {
                'command': command,
                'gesture_id': gesture_id,
                'confidence': confidence,
                'features': features
            }
        else:
            return command
    
    def predict_batch(self, signals):
        """
        Predict commands for multiple signals
        
        Args:
            signals: Array of signals (n_samples, n_channels, n_timepoints)
            
        Returns:
            List of commands
        """
        commands = []
        for signal in signals:
            command = self.predict(signal)
            commands.append(command)
        return commands


if __name__ == "__main__":
    print("Testing EMG pipeline...")
    
    # Create a test signal
    test_signal = np.random.randn(8, 200)
    
    # Create pipeline (without loading model for testing)
    pipeline = EMGPipeline()
    
    # Test preprocessing
    preprocessed = pipeline.preprocess(test_signal)
    print(f"âœ“ Preprocessed signal shape: {preprocessed.shape}")
    
    # Test feature extraction
    features = pipeline.extract_features(preprocessed)
    print(f"âœ“ Extracted {len(features)} features")
    
    # Test command mapping
    command = pipeline.map_to_command(1)
    print(f"âœ“ Mapped gesture 1 to command: {command}")
    
    print("\nâœ“ Pipeline test completed successfully!")

