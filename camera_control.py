"""
Real-time camera-based hand gesture control for robotic arm
"""

import cv2
import time
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Use simple gesture recognition (works without MediaPipe issues)
from src.simple_gesture_recognition import SimpleHandGestureRecognizer as HandGestureRecognizer
from src.robot_controller import RobotController


class CameraGestureControl:
    """Main application for camera-based gesture control"""
    
    def __init__(self, camera_id=0, mock_robot=True):
        """
        Initialize camera gesture control
        
        Args:
            camera_id: Camera device ID (0 for default webcam)
            mock_robot: If True, simulate robot without hardware
        """
        self.camera_id = camera_id
        self.cap = None
        self.gesture_recognizer = HandGestureRecognizer()
        self.robot = RobotController(mock_mode=mock_robot)
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Display settings
        self.window_name = "Hand Gesture Control - Robotic Arm"
        self.show_video = True
    
    def initialize_camera(self):
        """Initialize camera capture"""
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            print(f"[ERROR] Cannot open camera {self.camera_id}")
            return False
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print(f"[OK] Camera {self.camera_id} initialized")
        return True
    
    def draw_info(self, frame, gesture, command, confidence):
        """
        Draw information overlay on frame
        
        Args:
            frame: Video frame
            gesture: Detected gesture
            command: Mapped command
            confidence: Gesture confidence
        """
        height, width = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Title
        cv2.putText(frame, "Hand Gesture Control", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Gesture and command
        gesture_text = f"Gesture: {gesture}"
        command_text = f"Command: {command}"
        confidence_text = f"Confidence: {confidence:.0%}"
        fps_text = f"FPS: {self.fps:.1f}"
        
        # Color based on confidence
        if confidence > 0.8:
            color = (0, 255, 0)  # Green
        elif confidence > 0.6:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 165, 255)  # Orange
        
        cv2.putText(frame, gesture_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, command_text, (10, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, confidence_text, (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # FPS in top right
        cv2.putText(frame, fps_text, (width - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions at bottom
        instructions = "Press 'Q' to quit | 'R' to reset | 'H' to hide video"
        cv2.putText(frame, instructions, (10, height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame
    
    def update_fps(self):
        """Update FPS calculation"""
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        
        if elapsed_time > 1.0:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()
    
    def print_terminal_output(self, gesture, command, confidence):
        """
        Print gesture and command to terminal
        
        Args:
            gesture: Detected gesture
            command: Mapped command
            confidence: Gesture confidence
        """
        # Clear previous lines (works on most terminals)
        print("\033[2J\033[H", end='')
        
        print("="*70)
        print(" "*20 + "HAND GESTURE CONTROL SYSTEM")
        print("="*70)
        print()
        print(f"  Detected Gesture:  {gesture:15s}  [{self._get_gesture_emoji(gesture)}]")
        print(f"  Robot Command:     {command:15s}  [Confidence: {confidence:.0%}]")
        print(f"  FPS:               {self.fps:.1f}")
        print()
        print("="*70)
        print()
        print("  Controls:")
        print("    Q - Quit")
        print("    R - Reset robot to neutral")
        print("    H - Hide/Show video window")
        print()
        print("="*70)
    
    def _get_gesture_emoji(self, gesture):
        """Get emoji for gesture"""
        emojis = {
            'OPEN_HAND': '✋',
            'FIST': '✊',
            'THUMBS_UP': '👍',
            'THUMBS_DOWN': '👎',
            'PEACE': '✌️',
            'NONE': '❌'
        }
        return emojis.get(gesture, '🤚')
    
    def run(self):
        """Main control loop"""
        if not self.initialize_camera():
            return
        
        print("\n" + "="*70)
        print(" "*15 + "CAMERA GESTURE CONTROL - STARTING")
        print("="*70)
        print("\nShow your hand gestures to control the robotic arm!")
        print("\nGestures:")
        print("  ✋ Open Hand    → RELEASE (open gripper)")
        print("  ✊ Fist         → GRIP (close gripper)")
        print("  👍 Thumbs Up    → MOVE_UP (move arm up)")
        print("  👎 Thumbs Down  → MOVE_DOWN (move arm down)")
        print("  ✌️  Peace Sign   → STOP (stop movement)")
        print("\nPress 'Q' to quit\n")
        print("="*70 + "\n")
        
        try:
            while True:
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    print("[ERROR] Failed to read frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                frame, gesture, command, confidence = self.gesture_recognizer.process_frame(frame)
                
                # Execute robot command
                if gesture != 'NONE':
                    self.robot.execute_command(command, confidence)
                
                # Update FPS
                self.update_fps()
                
                # Print to terminal
                self.print_terminal_output(gesture, command, confidence)
                
                # Draw info on frame
                if self.show_video:
                    frame = self.draw_info(frame, gesture, command, confidence)
                    cv2.imshow(self.window_name, frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    print("\n[QUIT] Exiting...")
                    break
                elif key == ord('r') or key == ord('R'):
                    print("\n[RESET] Resetting robot...")
                    self.robot.reset()
                elif key == ord('h') or key == ord('H'):
                    self.show_video = not self.show_video
                    if not self.show_video:
                        cv2.destroyAllWindows()
                    print(f"\n[VIDEO] Video window {'shown' if self.show_video else 'hidden'}")
        
        except KeyboardInterrupt:
            print("\n[INTERRUPT] Stopping...")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        print("\n[CLEANUP] Releasing resources...")
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()
        self.gesture_recognizer.release()
        self.robot.close()
        
        print("[OK] Cleanup complete")
        print("\n" + "="*70)
        print(" "*20 + "SESSION ENDED")
        print("="*70 + "\n")


def main():
    """Main entry point"""
    print("\n" + "="*70)
    print(" "*10 + "HAND GESTURE CONTROL FOR ROBOTIC ARM")
    print("="*70)
    print("\nInitializing system...")
    
    # Create and run controller
    controller = CameraGestureControl(camera_id=0, mock_robot=True)
    controller.run()


if __name__ == "__main__":
    main()
