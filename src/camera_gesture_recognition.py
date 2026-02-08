"""
Camera-based hand gesture recognition using MediaPipe
"""

import cv2
import numpy as np
from src.config import GESTURE_COMMAND_MAP


class HandGestureRecognizer:
    """Real-time hand gesture recognition using MediaPipe"""
    
    def __init__(self, min_detection_confidence=0.7, min_tracking_confidence=0.5):
        """
        Initialize hand gesture recognizer
        
        Args:
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
        """
        # Initialize MediaPipe Hands
        import mediapipe as mp
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Gesture mapping (different from EMG for camera-based gestures)
        self.gesture_map = {
            'OPEN_HAND': 'RELEASE',
            'FIST': 'GRIP',
            'THUMBS_UP': 'MOVE_UP',
            'THUMBS_DOWN': 'MOVE_DOWN',
            'PEACE': 'STOP',
            'NONE': 'STOP'
        }
        
        self.current_gesture = 'NONE'
        self.confidence = 0.0
    
    def count_extended_fingers(self, landmarks):
        """
        Count how many fingers are extended
        
        Args:
            landmarks: Hand landmarks from MediaPipe
            
        Returns:
            Number of extended fingers, list of extended finger names
        """
        # Finger tip and PIP joint indices
        finger_tips = [
            self.mp_hands.HandLandmark.THUMB_TIP,
            self.mp_hands.HandLandmark.INDEX_FINGER_TIP,
            self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            self.mp_hands.HandLandmark.RING_FINGER_TIP,
            self.mp_hands.HandLandmark.PINKY_TIP
        ]
        
        finger_pips = [
            self.mp_hands.HandLandmark.THUMB_IP,
            self.mp_hands.HandLandmark.INDEX_FINGER_PIP,
            self.mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
            self.mp_hands.HandLandmark.RING_FINGER_PIP,
            self.mp_hands.HandLandmark.PINKY_PIP
        ]
        
        finger_names = ['THUMB', 'INDEX', 'MIDDLE', 'RING', 'PINKY']
        
        extended_fingers = []
        count = 0
        
        for i, (tip, pip) in enumerate(zip(finger_tips, finger_pips)):
            # For thumb, check x-coordinate (horizontal)
            if i == 0:
                if abs(landmarks[tip].x - landmarks[pip].x) > 0.04:
                    extended_fingers.append(finger_names[i])
                    count += 1
            # For other fingers, check y-coordinate (vertical)
            else:
                if landmarks[tip].y < landmarks[pip].y:
                    extended_fingers.append(finger_names[i])
                    count += 1
        
        return count, extended_fingers
    
    def recognize_gesture(self, landmarks):
        """
        Recognize gesture from hand landmarks
        
        Args:
            landmarks: Hand landmarks from MediaPipe
            
        Returns:
            Gesture name, confidence score
        """
        if not landmarks:
            return 'NONE', 0.0
        
        # Count extended fingers
        finger_count, extended_fingers = self.count_extended_fingers(landmarks)
        
        # Get hand orientation
        wrist = landmarks[self.mp_hands.HandLandmark.WRIST]
        middle_mcp = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        
        # Determine gesture based on finger count and configuration
        confidence = 0.9
        
        # FIST: 0-1 fingers extended
        if finger_count <= 1:
            gesture = 'FIST'
        
        # OPEN HAND: 4-5 fingers extended
        elif finger_count >= 4:
            gesture = 'OPEN_HAND'
        
        # THUMBS UP: Only thumb extended, hand vertical
        elif finger_count == 1 and 'THUMB' in extended_fingers:
            # Check if hand is vertical (thumb pointing up)
            if wrist.y > middle_mcp.y:
                gesture = 'THUMBS_UP'
            else:
                gesture = 'THUMBS_DOWN'
        
        # PEACE/VICTORY: 2 fingers extended (index + middle)
        elif finger_count == 2 and 'INDEX' in extended_fingers and 'MIDDLE' in extended_fingers:
            gesture = 'PEACE'
        
        # THUMBS DOWN: Only thumb extended, hand inverted
        elif finger_count == 1:
            gesture = 'THUMBS_DOWN'
        
        # Default
        else:
            gesture = 'PEACE'
            confidence = 0.6
        
        return gesture, confidence
    
    def process_frame(self, frame):
        """
        Process a single video frame
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Processed frame with annotations, gesture, command, confidence
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame with MediaPipe
        results = self.hands.process(rgb_frame)
        
        gesture = 'NONE'
        command = 'STOP'
        confidence = 0.0
        
        # Draw hand landmarks if detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
                )
                
                # Recognize gesture
                gesture, confidence = self.recognize_gesture(hand_landmarks.landmark)
                command = self.gesture_map.get(gesture, 'STOP')
        
        # Update current state
        self.current_gesture = gesture
        self.confidence = confidence
        
        return frame, gesture, command, confidence
    
    def release(self):
        """Release resources"""
        self.hands.close()


if __name__ == "__main__":
    # Test gesture recognizer
    print("Testing Hand Gesture Recognizer...")
    recognizer = HandGestureRecognizer()
    print("[OK] Gesture recognizer initialized")
    print("\nGesture Mapping:")
    for gesture, command in recognizer.gesture_map.items():
        print(f"  {gesture} -> {command}")
    recognizer.release()
    print("\n[OK] Test completed!")
