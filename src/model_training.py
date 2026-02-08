"""
Model training and evaluation
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from src.config import *
from src.models import create_neural_network, get_callbacks


def train_random_forest(X_train, y_train, X_val, y_val):
    """
    Train Random Forest classifier
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Trained model, validation predictions
    """
    print("\n" + "="*50)
    print("TRAINING RANDOM FOREST")
    print("="*50)
    
    model = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_split=RF_MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    
    print(f"\nâœ“ Random Forest trained")
    print(f"  Validation Accuracy: {accuracy:.4f}")
    
    return model, y_pred


def train_svm(X_train, y_train, X_val, y_val):
    """
    Train Support Vector Machine classifier
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Trained model, validation predictions
    """
    print("\n" + "="*50)
    print("TRAINING SVM")
    print("="*50)
    
    model = SVC(
        kernel=SVM_KERNEL,
        C=SVM_C,
        gamma=SVM_GAMMA,
        random_state=RANDOM_STATE,
        verbose=True
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    
    print(f"\nâœ“ SVM trained")
    print(f"  Validation Accuracy: {accuracy:.4f}")
    
    return model, y_pred


def train_neural_network(X_train, y_train, X_val, y_val):
    """
    Train Neural Network classifier
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Trained model, validation predictions
    """
    print("\n" + "="*50)
    print("TRAINING NEURAL NETWORK")
    print("="*50)
    
    input_dim = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    
    model = create_neural_network(input_dim, n_classes)
    
    print("\nModel architecture:")
    model.summary()
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=NN_EPOCHS,
        batch_size=NN_BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=1
    )
    
    # Evaluate on validation set
    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    accuracy = accuracy_score(y_val, y_pred)
    
    print(f"\nâœ“ Neural Network trained")
    print(f"  Validation Accuracy: {accuracy:.4f}")
    
    return model, y_pred, history


def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Evaluate model performance
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model
        
    Returns:
        Dictionary of metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    print(f"\n{model_name} Performance:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    return metrics


def get_confusion_matrix(y_true, y_pred):
    """Get confusion matrix"""
    return confusion_matrix(y_true, y_pred)


def get_classification_report(y_true, y_pred):
    """Get detailed classification report"""
    return classification_report(y_true, y_pred, target_names=[GESTURE_COMMAND_MAP[i] for i in range(5)])


def save_model(model, filepath, is_keras=False):
    """
    Save trained model
    
    Args:
        model: Trained model
        filepath: Path to save model
        is_keras: Whether model is a Keras model
    """
    if is_keras:
        model.save(filepath)
    else:
        joblib.dump(model, filepath)
    print(f"âœ“ Model saved to {filepath}")


def load_model(filepath, is_keras=False):
    """
    Load trained model
    
    Args:
        filepath: Path to model file
        is_keras: Whether model is a Keras model
        
    Returns:
        Loaded model
    """
    if is_keras:
        from tensorflow import keras
        model = keras.models.load_model(filepath)
    else:
        model = joblib.load(filepath)
    print(f"âœ“ Model loaded from {filepath}")
    return model


def save_scaler(scaler, filepath=SCALER_PATH):
    """Save feature scaler"""
    joblib.dump(scaler, filepath)
    print(f"âœ“ Scaler saved to {filepath}")


def load_scaler(filepath=SCALER_PATH):
    """Load feature scaler"""
    scaler = joblib.load(filepath)
    print(f"âœ“ Scaler loaded from {filepath}")
    return scaler


if __name__ == "__main__":
    print("Testing model training module...")
    
    # Create dummy data
    X_train = np.random.randn(100, 48)
    y_train = np.random.randint(0, 5, 100)
    X_val = np.random.randn(20, 48)
    y_val = np.random.randint(0, 5, 20)
    
    # Test Random Forest
    rf_model, rf_pred = train_random_forest(X_train, y_train, X_val, y_val)
    evaluate_model(y_val, rf_pred, "Random Forest")
    
    print("\nâœ“ Model training test completed successfully!")

