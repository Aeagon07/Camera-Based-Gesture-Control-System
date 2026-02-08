"""
Main training script for EMG gesture recognition
"""

import os
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.data_loader import load_dataset, split_dataset, get_dataset_info
from src.preprocessing import preprocess_dataset
from src.feature_extraction import extract_features_from_dataset, get_feature_names
from src.model_training import (
    train_random_forest, train_svm, train_neural_network,
    evaluate_model, save_model, save_scaler
)
from src.visualization import (
    plot_confusion_matrix, plot_model_comparison,
    plot_feature_importance, plot_training_history, plot_gesture_examples
)


def main():
    """Main training pipeline"""
    
    print("\n" + "="*70)
    print(" "*15 + "EMG GESTURE RECOGNITION SYSTEM")
    print(" "*20 + "Training Pipeline")
    print("="*70 + "\n")
    
    # Step 1: Load dataset
    print("STEP 1: Loading dataset...")
    X, y = load_dataset(use_synthetic=True)
    get_dataset_info(X, y)
    
    # Plot example signals
    print("\nGenerating example signal plots...")
    plot_gesture_examples(X, y, n_examples=3, 
                         save_path=os.path.join(OUTPUTS_DIR, 'gesture_examples.png'))
    
    # Step 2: Split dataset
    print("\nSTEP 2: Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Step 3: Preprocess signals
    print("\nSTEP 3: Preprocessing signals...")
    X_train_processed = preprocess_dataset(X_train)
    X_val_processed = preprocess_dataset(X_val, verbose=False)
    X_test_processed = preprocess_dataset(X_test, verbose=False)
    
    # Step 4: Extract features
    print("\nSTEP 4: Extracting features...")
    X_train_features = extract_features_from_dataset(X_train_processed)
    X_val_features = extract_features_from_dataset(X_val_processed, verbose=False)
    X_test_features = extract_features_from_dataset(X_test_processed, verbose=False)
    
    # Step 5: Scale features
    print("\nSTEP 5: Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    X_val_scaled = scaler.transform(X_val_features)
    X_test_scaled = scaler.transform(X_test_features)
    save_scaler(scaler)
    
    # Step 6: Train models
    print("\nSTEP 6: Training models...")
    
    all_metrics = {}
    
    # Train Random Forest
    rf_model, rf_pred = train_random_forest(X_train_scaled, y_train, X_val_scaled, y_val)
    rf_metrics = evaluate_model(y_val, rf_pred, "Random Forest")
    all_metrics['Random Forest'] = rf_metrics
    save_model(rf_model, RF_MODEL_PATH)
    
    # Plot feature importance
    if hasattr(rf_model, 'feature_importances_'):
        feature_names = get_feature_names(X.shape[1])
        plot_feature_importance(rf_model.feature_importances_, feature_names,
                              save_path=os.path.join(OUTPUTS_DIR, 'feature_importance.png'))
    
    # Train SVM
    svm_model, svm_pred = train_svm(X_train_scaled, y_train, X_val_scaled, y_val)
    svm_metrics = evaluate_model(y_val, svm_pred, "SVM")
    all_metrics['SVM'] = svm_metrics
    save_model(svm_model, SVM_MODEL_PATH)
    
    # Train Neural Network
    nn_model, nn_pred, nn_history = train_neural_network(X_train_scaled, y_train, X_val_scaled, y_val)
    nn_metrics = evaluate_model(y_val, nn_pred, "Neural Network")
    all_metrics['Neural Network'] = nn_metrics
    save_model(nn_model, NN_MODEL_PATH, is_keras=True)
    
    # Plot training history
    plot_training_history(nn_history, 
                         save_path=os.path.join(OUTPUTS_DIR, 'training_history.png'))
    
    # Step 7: Compare models
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    plot_model_comparison(all_metrics, 
                         save_path=os.path.join(OUTPUTS_DIR, 'model_comparison.png'))
    
    # Step 8: Select best model and evaluate on test set
    print("\nSTEP 7: Evaluating best model on test set...")
    
    # Find best model based on validation accuracy
    best_model_name = max(all_metrics, key=lambda k: all_metrics[k]['accuracy'])
    print(f"\nBest model: {best_model_name}")
    
    if best_model_name == 'Random Forest':
        best_model = rf_model
        best_model_path = RF_MODEL_PATH
        is_keras = False
    elif best_model_name == 'SVM':
        best_model = svm_model
        best_model_path = SVM_MODEL_PATH
        is_keras = False
    else:
        best_model = nn_model
        best_model_path = NN_MODEL_PATH
        is_keras = True
    
    # Evaluate on test set
    if is_keras:
        y_test_pred_probs = best_model.predict(X_test_scaled, verbose=0)
        y_test_pred = np.argmax(y_test_pred_probs, axis=1)
    else:
        y_test_pred = best_model.predict(X_test_scaled)
    
    test_metrics = evaluate_model(y_test, y_test_pred, f"{best_model_name} (Test Set)")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_test_pred,
                         save_path=os.path.join(OUTPUTS_DIR, 'confusion_matrix.png'))
    
    # Save best model
    save_model(best_model, BEST_MODEL_PATH, is_keras=is_keras)
    
    # Step 9: Summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"\nBest Model: {best_model_name}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1-Score: {test_metrics['f1_score']:.4f}")
    print(f"\nModels saved to: {MODELS_DIR}")
    print(f"Visualizations saved to: {OUTPUTS_DIR}")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
