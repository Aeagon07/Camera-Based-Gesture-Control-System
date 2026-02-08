"""
Simplified camera-based hand gesture recognition using OpenCV
Works without MediaPipe dependency issues
"""

import cv2
import numpy as np
from src.config import GESTURE_COMMAND_MAP


class SimpleHandGestureRecognizer:
    """Simple hand gesture recognition using color detection and contours"""
    
    def __init__(self):
        """Initialize simple gesture recognizer"""
        self.current_gesture = 'NONE'
        self.confidence = 0.0
        
        # Gesture mapping
        self.gesture_map = {
            'OPEN_HAND': 'RELEASE',
            'FIST': 'GRIP',
            'THUMBS_UP': 'MOVE_UP',
            'THUMBS_DOWN': 'MOVE_DOWN',
            'PEACE': 'STOP',
            'NONE': 'STOP'
        }
        
        # Skin color range in HSV
        self.lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    def detect_hand(self, frame):
        """
        Detect hand using skin color detection
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Hand contour, hand mask
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create skin mask
        mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour (assume it's the hand)
            hand_contour = max(contours, key=cv2.contourArea)
            
            # Filter small contours
            if cv2.contourArea(hand_contour) > 5000:
                return hand_contour, mask
        
        return None, mask
    
    def recognize_gesture(self, hand_contour, frame_height):
        """
        Recognize gesture from hand contour
        
        Args:
            hand_contour: Hand contour from detection
            frame_height: Height of the frame
            
        Returns:
            Gesture name, confidence score
        """
        if hand_contour is None:
            return 'NONE', 0.0
        
        # Calculate convex hull and defects
        hull = cv2.convexHull(hand_contour, returnPoints=False)
        
        if len(hull) > 3:
            defects = cv2.convexityDefects(hand_contour, hull)
            
            if defects is not None:
                # Count fingers based on convexity defects
                finger_count = 0
                
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(hand_contour[s][0])
                    end = tuple(hand_contour[e][0])
                    far = tuple(hand_contour[f][0])
                    
                    # Calculate angle
                    a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                    b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                    c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                    angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c))
                    
                    # If angle is less than 90 degrees, count as finger
                    if angle <= np.pi / 2:
                        finger_count += 1
                
                # Recognize gesture based on finger count
                confidence = 0.8
                
                if finger_count == 0:
                    gesture = 'FIST'
                elif finger_count >= 4:
                    gesture = 'OPEN_HAND'
                elif finger_count == 1:
                    # Check hand position for thumbs up/down
                    M = cv2.moments(hand_contour)
                    if M['m00'] != 0:
                        cy = int(M['m01'] / M['m00'])
                        if cy < frame_height / 3:
                            gesture = 'THUMBS_UP'
                        else:
                            gesture = 'THUMBS_DOWN'
                    else:
                        gesture = 'THUMBS_UP'
                elif finger_count == 2:
                    gesture = 'PEACE'
                else:
                    gesture = 'OPEN_HAND'
                    confidence = 0.6
                
                return gesture, confidence
        
        # Default: open hand
        return 'OPEN_HAND', 0.5
    
    def process_frame(self, frame):
        """
        Process a single video frame
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Processed frame with annotations, gesture, command, confidence
        """
        # Detect hand
        hand_contour, mask = self.detect_hand(frame)
        
        gesture = 'NONE'
        command = 'STOP'
        confidence = 0.0
        
        if hand_contour is not None:
            # Draw hand contour
            cv2.drawContours(frame, [hand_contour], 0, (0, 255, 0), 2)
            
            # Draw convex hull
            hull = cv2.convexHull(hand_contour)
            cv2.drawContours(frame, [hull], 0, (255, 0, 0), 2)
            
            # Recognize gesture
            gesture, confidence = self.recognize_gesture(hand_contour, frame.shape[0])
            command = self.gesture_map.get(gesture, 'STOP')
        
        # Update current state
        self.current_gesture = gesture
        self.confidence = confidence
        
        return frame, gesture, command, confidence
    
    def release(self):
        """Release resources"""
        pass


if __name__ == "__main__":
    # Test gesture recognizer
    print("Testing Simple Hand Gesture Recognizer...")
    recognizer = SimpleHandGestureRecognizer()
    print("[OK] Gesture recognizer initialized")
    print("\nGesture Mapping:")
    for gesture, command in recognizer.gesture_map.items():
        print(f"  {gesture} -> {command}")
    recognizer.release()
    print("\n[OK] Test completed!")
