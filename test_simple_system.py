"""
Test the simplified gesture recognition system
"""

import sys
import os

# Test imports
print("Testing Simplified Gesture Recognition System...")
print("=" * 60)

try:
    import cv2
    print("[OK] OpenCV imported successfully")
except ImportError as e:
    print(f"[ERROR] OpenCV import failed: {e}")
    sys.exit(1)

# Test camera access
print("\nTesting camera access...")
cap = cv2.VideoCapture(0)

if cap.isOpened():
    print("[OK] Camera opened successfully")
    ret, frame = cap.read()
    if ret:
        print(f"[OK] Frame captured: {frame.shape}")
    cap.release()
else:
    print("[ERROR] Could not open camera")

# Test modules
print("\nTesting custom modules...")

try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    from src.simple_gesture_recognition import SimpleHandGestureRecognizer
    print("[OK] SimpleHandGestureRecognizer imported")
    
    recognizer = SimpleHandGestureRecognizer()
    print("[OK] SimpleHandGestureRecognizer initialized")
    recognizer.release()
    
except Exception as e:
    print(f"[ERROR] Module test failed: {e}")
    import traceback
    traceback.print_exc()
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
print("All tests passed! [OK]")
print("\nYou can now run the camera control system:")
print("  python camera_control.py")
print("\nNote: This uses simplified gesture recognition based on")
print("      hand contours and skin color detection.")
print("=" * 60)
