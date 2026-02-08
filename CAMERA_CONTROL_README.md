# Camera-Based Hand Gesture Control System

## Quick Start

### Run the Camera Control System

```bash
cd emg_robotic_control
python camera_control.py
```

This will:
1. ✅ Open your webcam
2. ✅ Detect your hand in real-time
3. ✅ Recognize gestures
4. ✅ Display commands in terminal
5. ✅ Show video with hand landmarks

---

## Supported Gestures

| Gesture | Hand Position | Robot Command | Action |
|---------|---------------|---------------|--------|
| ✋ **Open Hand** | All fingers extended | `RELEASE` | Open gripper |
| ✊ **Fist** | All fingers closed | `GRIP` | Close gripper |
| 👍 **Thumbs Up** | Only thumb up | `MOVE_UP` | Move arm up |
| 👎 **Thumbs Down** | Only thumb down | `MOVE_DOWN` | Move arm down |
| ✌️ **Peace Sign** | Index + middle finger | `STOP` | Stop movement |

---

## Controls

- **Q** - Quit the application
- **R** - Reset robot to neutral position
- **H** - Hide/Show video window

---

## System Requirements

- Python 3.7+
- Webcam
- Windows/Linux/Mac

### Dependencies

```bash
pip install opencv-python mediapipe
```

---

## How It Works

```
Webcam → MediaPipe Hand Detection → Gesture Recognition → Robot Command → Terminal Output
```

1. **Camera Capture**: Reads frames from webcam
2. **Hand Detection**: MediaPipe detects 21 hand landmarks
3. **Gesture Recognition**: Analyzes finger positions
4. **Command Mapping**: Converts gesture to robot command
5. **Terminal Output**: Displays command in real-time
6. **Robot Control**: Sends command to robot (mock mode for now)

---

## Hardware Integration (Future)

The system is designed to easily connect to physical robotic arms:

### Arduino Integration Example

```python
# In robot_controller.py, set mock_mode=False
controller = CameraGestureControl(mock_robot=False)

# The robot controller will send servo positions via serial:
# GRIP     → [90, 90, 90, 90, 90]
# RELEASE  → [0, 0, 0, 0, 0]
# MOVE_UP  → [45, 45, 0, 0, 0]
# MOVE_DOWN → [135, 135, 0, 0, 0]
# STOP     → [45, 45, 45, 45, 45]
```

### Arduino Code Template

```cpp
// Arduino code to receive commands
#include <Servo.h>

Servo servos[5];
int servoPins[] = {3, 5, 6, 9, 10};

void setup() {
  Serial.begin(9600);
  for(int i = 0; i < 5; i++) {
    servos[i].attach(servoPins[i]);
  }
}

void loop() {
  if(Serial.available()) {
    // Read servo positions: "90,90,90,90,90"
    String data = Serial.readStringUntil('\n');
    
    // Parse and move servos
    int pos[5];
    sscanf(data.c_str(), "%d,%d,%d,%d,%d", 
           &pos[0], &pos[1], &pos[2], &pos[3], &pos[4]);
    
    for(int i = 0; i < 5; i++) {
      servos[i].write(pos[i]);
    }
  }
}
```

---

## Features

✅ **Real-time Detection**: 15-30 FPS performance  
✅ **Hand Landmarks**: 21-point hand tracking  
✅ **5 Gestures**: Comprehensive control set  
✅ **Command Smoothing**: Reduces jitter  
✅ **Terminal Output**: Clear command display  
✅ **Video Feedback**: Visual hand landmarks  
✅ **Hardware Ready**: Easy Arduino integration  

---

## Troubleshooting

### Camera Not Opening
```bash
# Try different camera ID
python camera_control.py  # Uses camera 0 by default
```

### Low FPS
- Close other applications using the camera
- Reduce video resolution in code
- Check CPU usage

### Hand Not Detected
- Ensure good lighting
- Keep hand in frame
- Try different background
- Adjust `min_detection_confidence` in code

---

## Project Structure

```
emg_robotic_control/
├── camera_control.py              # Main application
├── src/
│   ├── camera_gesture_recognition.py  # Gesture detection
│   └── robot_controller.py            # Hardware interface
└── requirements.txt
```

---

## Next Steps

1. **Test the System**
   ```bash
   python camera_control.py
   ```

2. **Try All Gestures**
   - Show each gesture to the camera
   - Verify commands in terminal
   - Check video feedback

3. **Hardware Integration** (when ready)
   - Connect Arduino/Raspberry Pi
   - Update `robot_controller.py` with serial port
   - Set `mock_robot=False`
   - Test with physical servos

---

## Tips for Best Results

- 🌟 **Good Lighting**: Ensure face and hand are well-lit
- 🖐️ **Clear Gestures**: Make distinct hand positions
- 📏 **Distance**: Keep hand 30-60cm from camera
- 🎯 **Center Frame**: Position hand in center of video
- ⏱️ **Hold Steady**: Hold gesture for 0.5-1 second

---

## Demo Output Example

```
======================================================================
                    HAND GESTURE CONTROL SYSTEM
======================================================================

  Detected Gesture:  FIST             [✊]
  Robot Command:     GRIP             [Confidence: 95%]
  FPS:               24.3

======================================================================

  Controls:
    Q - Quit
    R - Reset robot to neutral
    H - Hide/Show video window

======================================================================
```

---

## Support

For issues or questions:
1. Check camera is connected
2. Verify dependencies installed
3. Review gesture positions
4. Check terminal output for errors
