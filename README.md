# EMG Gesture Recognition for Robotic Arm Control

## Overview

This project implements a machine learning system that recognizes hand gestures from EMG (Electromyography) signals and converts them into discrete control commands for a robotic arm. The system processes muscle activity data, extracts meaningful features, trains classification models, and maps predicted gestures to robotic commands.

## System Architecture

```
EMG Dataset
   ↓
Preprocessing (Filtering, Normalization)
   ↓
Feature Extraction (Time & Frequency Domain)
   ↓
ML Model (Random Forest, SVM, Neural Network)
   ↓
Gesture Classification
   ↓
Command Mapping
   ↓
Robot Command Output (GRIP, RELEASE, MOVE_UP, MOVE_DOWN, STOP)
```

## Features

- **Signal Preprocessing**: Bandpass filtering, normalization, and segmentation
- **Feature Extraction**: Time-domain (MAV, RMS, VAR, WL, ZC, SSC) and frequency-domain features
- **Multiple ML Models**: Random Forest, SVM, and Neural Network classifiers
- **Command Mapping**: Automatic conversion from gestures to robotic commands
- **Visualization**: Signal plots, confusion matrices, and performance metrics

## Installation

1. Clone the repository:
```bash
cd emg_robotic_control
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the EMG dataset (automatic on first run)

## Usage

### Training the Model

```bash
python train.py
```

This will:
- Load and preprocess the EMG dataset
- Extract features from signals
- Train multiple ML models
- Save the best model to `models/`
- Generate performance metrics and visualizations

### Making Predictions

```bash
python predict.py --signal-file data/test_signal.csv
```

### Running the Demo

```bash
python demo.py
```

This interactive demo shows:
- Real-time gesture recognition
- Command mapping visualization
- End-to-end pipeline demonstration

## Project Structure

```
emg_robotic_control/
├── src/
│   ├── config.py              # Configuration settings
│   ├── data_loader.py         # Dataset loading and management
│   ├── preprocessing.py       # Signal preprocessing
│   ├── feature_extraction.py  # Feature extraction methods
│   ├── models.py              # ML model architectures
│   ├── model_training.py      # Training pipeline
│   ├── command_mapper.py      # Gesture-to-command mapping
│   ├── pipeline.py            # End-to-end inference pipeline
│   └── visualization.py       # Plotting and visualization
├── data/                      # Dataset storage
├── models/                    # Trained models
├── outputs/                   # Visualizations and results
├── train.py                   # Main training script
├── predict.py                 # Prediction script
├── demo.py                    # Interactive demonstration
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Robotic Commands

The system maps hand gestures to the following robotic arm commands:

| Gesture | Command | Description |
|---------|---------|-------------|
| Hand Close/Fist | `GRIP` | Close the robotic gripper |
| Hand Open | `RELEASE` | Open the robotic gripper |
| Wrist Extension | `MOVE_UP` | Move arm upward |
| Wrist Flexion | `MOVE_DOWN` | Move arm downward |
| Rest/Neutral | `STOP` | Stop all movement |

## Model Performance

Expected performance metrics:
- **Accuracy**: >80%
- **Precision**: >75%
- **Recall**: >75%
- **F1-Score**: >75%

## Requirements

- Python 3.8+
- NumPy, Pandas, SciPy
- Scikit-learn
- TensorFlow/Keras
- Matplotlib, Seaborn

## License

MIT License

## Author

Built as a demonstration of EMG-based gesture recognition for robotic control applications.
