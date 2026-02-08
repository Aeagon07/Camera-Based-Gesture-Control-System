"""
Quick test script for camera gesture recognition system
"""

import sys
import os

# Test imports
print("Testing Camera Gesture Recognition System...")
print("=" * 60)

try:
    import cv2
    print("[OK] OpenCV imported successfully")
    print(f"    Version: {cv2.__version__}")
except ImportError as e:
    print(f"[ERROR] OpenCV import failed: {e}")
    sys.exit(1)

try:
    import mediapipe as mp
    print("[OK] MediaPipe imported successfully")
    print(f"    Version: {mp.__version__}")
except ImportError as e:
    print(f"[ERROR] MediaPipe import failed: {e}")
    sys.exit(1)

# Test camera access
print("\nTesting camera access...")
cap = cv2.VideoCapture(0)

if cap.isOpened():
    print("[OK] Camera opened successfully")
    ret, frame = cap.read()
    if ret:
        print(f"[OK] Frame captured: {frame.shape}")
    else:
        print("[WARNING] Could not read frame")
    cap.release()
else:
    print("[ERROR] Could not open camera")
    print("      Make sure your webcam is connected and not in use")

# Test modules
print("\nTesting custom modules...")

try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    from src.camera_gesture_recognition import HandGestureRecognizer
    print("[OK] HandGestureRecognizer imported")
    
    recognizer = HandGestureRecognizer()
    print("[OK] HandGestureRecognizer initialized")
    recognizer.release()
    
except Exception as e:
    print(f"[ERROR] Module test failed: {e}")
    sys.exit(1)

try:
    from src.robot_controller import RobotController
    print("[OK] RobotController imported")
    
    robot = RobotController(mock_mode=True)
    print("[OK] RobotController initialized (mock mode)")
    robot.close()
    
except Exception as e:
    print(f"[ERROR] Robot controller test failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("All tests passed! ✓")
print("\nYou can now run the camera control system:")
print("  python camera_control.py")
print("=" * 60)
