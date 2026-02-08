"""
Machine Learning model architectures
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from src.config import *


def create_neural_network(input_dim, n_classes=5, hidden_layers=NN_HIDDEN_LAYERS, 
                         dropout_rate=NN_DROPOUT_RATE):
    """
    Create a feedforward neural network for EMG classification
    
    Args:
        input_dim: Number of input features
        n_classes: Number of gesture classes
        hidden_layers: List of hidden layer sizes
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled Keras model
    """
    model = models.Sequential()
    
    # Input layer
    model.add(layers.Input(shape=(input_dim,)))
    
    # Hidden layers
    for i, units in enumerate(hidden_layers):
        model.add(layers.Dense(units, activation='relu', name=f'hidden_{i+1}'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout_rate))
    
    # Output layer
    model.add(layers.Dense(n_classes, activation='softmax', name='output'))
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=NN_LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks():
    """
    Get training callbacks
    
    Returns:
        List of Keras callbacks
    """
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=NN_EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
    
    return [early_stopping, reduce_lr]


if __name__ == "__main__":
    # Test model creation
    print("Testing neural network model...")
    
    input_dim = 48  # 8 channels x 6 features
    model = create_neural_network(input_dim)
    
    print("\nModel architecture:")
    model.summary()
    
    print("\nâœ“ Model creation test completed successfully!")

