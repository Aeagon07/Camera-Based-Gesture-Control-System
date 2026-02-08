"""
Command mapping from gestures to robotic commands
"""

import numpy as np
from src.config import GESTURE_COMMAND_MAP, GESTURE_TEXT_MAP


class CommandMapper:
    """Maps predicted gestures to robotic arm commands"""
    
    def __init__(self, mapping=None):
        """
        Initialize command mapper
        
        Args:
            mapping: Custom gesture-to-command mapping (optional)
        """
        self.mapping = mapping if mapping is not None else GESTURE_COMMAND_MAP
    
    def map_gesture_to_command(self, gesture_id):
        """
        Map a single gesture ID to command
        
        Args:
            gesture_id: Numeric gesture ID or text label
            
        Returns:
            Command string
        """
        if isinstance(gesture_id, (int, np.integer)):
            return self.mapping.get(gesture_id, 'UNKNOWN')
        elif isinstance(gesture_id, str):
            return GESTURE_TEXT_MAP.get(gesture_id.lower(), 'UNKNOWN')
        else:
            return 'UNKNOWN'
    
    def map_gestures_to_commands(self, gesture_ids):
        """
        Map multiple gesture IDs to commands
        
        Args:
            gesture_ids: Array of gesture IDs
            
        Returns:
            List of command strings
        """
        return [self.map_gesture_to_command(gid) for gid in gesture_ids]
    
    def get_command_description(self, command):
        """
        Get human-readable description of command
        
        Args:
            command: Command string
            
        Returns:
            Description string
        """
        descriptions = {
            'GRIP': 'Close the robotic gripper',
            'RELEASE': 'Open the robotic gripper',
            'MOVE_UP': 'Move the arm upward',
            'MOVE_DOWN': 'Move the arm downward',
            'STOP': 'Stop all movement',
        }
        return descriptions.get(command, 'Unknown command')
    
    def print_command_info(self, gesture_id, confidence=None):
        """
        Print formatted command information
        
        Args:
            gesture_id: Gesture ID
            confidence: Prediction confidence (optional)
        """
        command = self.map_gesture_to_command(gesture_id)
        description = self.get_command_description(command)
        
        print(f"\n{'='*50}")
        print(f"GESTURE DETECTED: {gesture_id}")
        print(f"COMMAND: {command}")
        print(f"ACTION: {description}")
        if confidence is not None:
            print(f"CONFIDENCE: {confidence:.2%}")
        print(f"{'='*50}\n")


def create_command_sequence(gesture_sequence):
    """
    Create a sequence of commands from gesture predictions
    
    Args:
        gesture_sequence: List of gesture IDs
        
    Returns:
        List of commands
    """
    mapper = CommandMapper()
    return mapper.map_gestures_to_commands(gesture_sequence)


def filter_command_sequence(commands, min_duration=2):
    """
    Filter command sequence to remove rapid changes
    
    Args:
        commands: List of commands
        min_duration: Minimum number of consecutive same commands
        
    Returns:
        Filtered command sequence
    """
    if len(commands) == 0:
        return []
    
    filtered = []
    current_command = commands[0]
    count = 1
    
    for cmd in commands[1:]:
        if cmd == current_command:
            count += 1
        else:
            if count >= min_duration:
                filtered.extend([current_command] * count)
            current_command = cmd
            count = 1
    
    # Add last command if it meets duration
    if count >= min_duration:
        filtered.extend([current_command] * count)
    
    return filtered


if __name__ == "__main__":
    print("Testing command mapper...")
    
    mapper = CommandMapper()
    
    # Test single gesture mapping
    print("\nSingle gesture mapping:")
    for gesture_id in range(5):
        command = mapper.map_gesture_to_command(gesture_id)
        description = mapper.get_command_description(command)
        print(f"  Gesture {gesture_id} â†’ {command}: {description}")
    
    # Test batch mapping
    print("\nBatch gesture mapping:")
    gestures = np.array([0, 1, 1, 2, 3, 4, 0])
    commands = mapper.map_gestures_to_commands(gestures)
    print(f"  Gestures: {gestures}")
    print(f"  Commands: {commands}")
    
    # Test command info
    mapper.print_command_info(1, confidence=0.95)
    
    print("âœ“ Command mapper test completed successfully!")

