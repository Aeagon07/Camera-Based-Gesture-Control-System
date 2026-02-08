"""
Robot controller interface for hardware integration
"""

import time
from collections import deque


class RobotController:
    """
    Abstract interface for robotic arm control
    Ready for hardware integration (Arduino, Raspberry Pi, etc.)
    """
    
    def __init__(self, mock_mode=True, command_buffer_size=5):
        """
        Initialize robot controller
        
        Args:
            mock_mode: If True, simulate robot without hardware
            command_buffer_size: Size of command smoothing buffer
        """
        self.mock_mode = mock_mode
        self.command_buffer = deque(maxlen=command_buffer_size)
        self.current_command = 'STOP'
        self.last_command_time = time.time()
        self.command_history = []
        
        # Servo positions for each command (example values)
        self.command_positions = {
            'GRIP': [90, 90, 90, 90, 90],      # Closed gripper
            'RELEASE': [0, 0, 0, 0, 0],        # Open gripper
            'MOVE_UP': [45, 45, 0, 0, 0],      # Arm up position
            'MOVE_DOWN': [135, 135, 0, 0, 0],  # Arm down position
            'STOP': [45, 45, 45, 45, 45],      # Neutral position
        }
        
        if not mock_mode:
            self.initialize_hardware()
    
    def initialize_hardware(self):
        """
        Initialize hardware connection (Arduino, servos, etc.)
        Override this method for actual hardware
        """
        # Example: Serial connection to Arduino
        # import serial
        # self.serial_port = serial.Serial('COM3', 9600, timeout=1)
        print("[HARDWARE] Initializing robot hardware...")
        print("[HARDWARE] Hardware initialized (placeholder)")
    
    def smooth_command(self, command):
        """
        Smooth commands to avoid jitter
        
        Args:
            command: New command
            
        Returns:
            Smoothed command
        """
        self.command_buffer.append(command)
        
        # Return most common command in buffer
        if len(self.command_buffer) >= 3:
            # Count occurrences
            command_counts = {}
            for cmd in self.command_buffer:
                command_counts[cmd] = command_counts.get(cmd, 0) + 1
            
            # Return most frequent
            return max(command_counts, key=command_counts.get)
        
        return command
    
    def execute_command(self, command, confidence=1.0):
        """
        Execute a robotic command
        
        Args:
            command: Command to execute (GRIP, RELEASE, MOVE_UP, MOVE_DOWN, STOP)
            confidence: Confidence score of the gesture
        """
        # Smooth the command
        smoothed_command = self.smooth_command(command)
        
        # Only execute if command changed or enough time passed
        current_time = time.time()
        if smoothed_command != self.current_command or (current_time - self.last_command_time) > 2.0:
            self.current_command = smoothed_command
            self.last_command_time = current_time
            
            # Add to history
            self.command_history.append({
                'command': smoothed_command,
                'confidence': confidence,
                'timestamp': current_time
            })
            
            # Execute command
            if self.mock_mode:
                self._execute_mock(smoothed_command, confidence)
            else:
                self._execute_hardware(smoothed_command)
    
    def _execute_mock(self, command, confidence):
        """
        Simulate command execution (for testing without hardware)
        
        Args:
            command: Command to simulate
            confidence: Gesture confidence
        """
        positions = self.command_positions.get(command, [0, 0, 0, 0, 0])
        
        print(f"\n{'='*60}")
        print(f"[ROBOT] Executing: {command}")
        print(f"[ROBOT] Confidence: {confidence:.2%}")
        print(f"[ROBOT] Servo Positions: {positions}")
        print(f"{'='*60}\n")
    
    def _execute_hardware(self, command):
        """
        Send command to actual hardware
        Override this method for real robot control
        
        Args:
            command: Command to execute
        """
        positions = self.command_positions.get(command, [0, 0, 0, 0, 0])
        
        # Example: Send to Arduino via serial
        # command_string = f"{positions[0]},{positions[1]},{positions[2]},{positions[3]},{positions[4]}\n"
        # self.serial_port.write(command_string.encode())
        
        print(f"[HARDWARE] Sending to robot: {command} -> {positions}")
    
    def get_command_history(self, last_n=10):
        """Get recent command history"""
        return self.command_history[-last_n:]
    
    def reset(self):
        """Reset robot to neutral position"""
        self.execute_command('STOP', 1.0)
        self.command_buffer.clear()
        print("[ROBOT] Reset to neutral position")
    
    def close(self):
        """Close hardware connections"""
        if not self.mock_mode:
            # Close serial port, etc.
            # self.serial_port.close()
            print("[HARDWARE] Closing hardware connections")


if __name__ == "__main__":
    # Test robot controller
    print("Testing Robot Controller...")
    
    robot = RobotController(mock_mode=True)
    
    # Test commands
    print("\nTesting commands:")
    robot.execute_command('GRIP', 0.95)
    time.sleep(0.5)
    robot.execute_command('RELEASE', 0.90)
    time.sleep(0.5)
    robot.execute_command('MOVE_UP', 0.85)
    time.sleep(0.5)
    robot.execute_command('MOVE_DOWN', 0.92)
    time.sleep(0.5)
    robot.execute_command('STOP', 1.0)
    
    # Show history
    print("\nCommand History:")
    for entry in robot.get_command_history():
        print(f"  {entry['command']} (confidence: {entry['confidence']:.2%})")
    
    robot.close()
    print("\n[OK] Test completed!")
