"""
Configuration settings for EMG Gesture Recognition System
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# Dataset settings
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00481/"
DATASET_NAME = "EMG_data_for_gestures"
RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed')

# Signal preprocessing parameters
SAMPLING_RATE = 200  # Hz
BANDPASS_LOW = 20    # Hz
BANDPASS_HIGH = 450  # Hz
WINDOW_SIZE = 200    # samples (1 second at 200 Hz)
WINDOW_OVERLAP = 100 # samples (50% overlap)

# Feature extraction parameters
TIME_DOMAIN_FEATURES = ['MAV', 'RMS', 'VAR', 'WL', 'ZC', 'SSC']
FREQUENCY_DOMAIN_FEATURES = ['MNF', 'MDF']
USE_FREQUENCY_FEATURES = False  # Set to True to include frequency features

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Random Forest parameters
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 20
RF_MIN_SAMPLES_SPLIT = 5

# SVM parameters
SVM_KERNEL = 'rbf'
SVM_C = 10.0
SVM_GAMMA = 'scale'

# Neural Network parameters
NN_HIDDEN_LAYERS = [128, 64, 32]
NN_DROPOUT_RATE = 0.3
NN_LEARNING_RATE = 0.001
NN_BATCH_SIZE = 32
NN_EPOCHS = 50
NN_EARLY_STOPPING_PATIENCE = 10

# Gesture to Command Mapping
GESTURE_COMMAND_MAP = {
    0: 'STOP',      # Rest/Neutral
    1: 'GRIP',      # Hand Close/Fist
    2: 'RELEASE',   # Hand Open
    3: 'MOVE_UP',   # Wrist Extension
    4: 'MOVE_DOWN', # Wrist Flexion
}

# Alternative text-based mapping (for datasets with text labels)
GESTURE_TEXT_MAP = {
    'rest': 'STOP',
    'fist': 'GRIP',
    'hand_close': 'GRIP',
    'hand_open': 'RELEASE',
    'open': 'RELEASE',
    'wrist_extension': 'MOVE_UP',
    'extension': 'MOVE_UP',
    'wrist_flexion': 'MOVE_DOWN',
    'flexion': 'MOVE_DOWN',
}

# Visualization settings
PLOT_STYLE = 'seaborn-v0_8-darkgrid'
FIGURE_SIZE = (12, 6)
DPI = 100

# Model save paths
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.pkl')
RF_MODEL_PATH = os.path.join(MODELS_DIR, 'random_forest_model.pkl')
SVM_MODEL_PATH = os.path.join(MODELS_DIR, 'svm_model.pkl')
NN_MODEL_PATH = os.path.join(MODELS_DIR, 'neural_network_model.h5')
SCALER_PATH = os.path.join(MODELS_DIR, 'feature_scaler.pkl')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_PATH, PROCESSED_DATA_PATH, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(directory, exist_ok=True)
