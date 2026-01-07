# Eye-Gaze Mouse Control System

A hands-free mouse control system using webcam-based eye tracking with dwell-based interactions.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)

---

## 📋 System Overview

This system enables **hands-free mouse control** using only your eyes and a webcam. It tracks your gaze direction to move the cursor and uses **dwell-based logic** (staring at a position) to trigger clicks and scrolls.

### Key Features
- ✅ **Cursor movement** follows your gaze direction
- ✅ **Single click** by dwelling (staring) at a position for ~0.7 seconds
- ✅ **Double click** by performing two quick dwells
- ✅ **Scrolling** by looking up (scroll up) or down (scroll down)
- ✅ **Real-time visual feedback** with dwell progress indicator
- ✅ **Smooth tracking** with configurable sensitivity and smoothing

---

## 🚀 Installation

### Prerequisites
- **Python 3.8 - 3.12** (Python 3.14 not yet supported - see troubleshooting below)
- Webcam
- Windows/Linux/macOS

### Step 1: Clone or Download
```bash
cd d:/Ideas/EyeMouseCV
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- `opencv-python` - Webcam access and video processing
- `mediapipe` - Face and eye landmark detection
- `pyautogui` - Mouse control
- `numpy` - Numerical computations

### Step 3: Run the System
```bash
python eye_mouse_control.py
```

---

## 👁️ How It Works

### 1. Eye Landmark Detection

The system uses **MediaPipe Face Mesh**, which detects **468 facial landmarks** including detailed eye and iris landmarks.

**Key Landmarks Used:**
- **Iris landmarks** (468-477): Track the center of each iris for precise gaze direction
- **Eye corner landmarks** (33, 133, 362, 263): Define the eye region boundaries

```
Left Eye:                    Right Eye:
  33 ●────────● 133            362 ●────────● 263
      │  ●  │                       │  ●  │
      └──────┘                      └──────┘
      (iris: 469-472)               (iris: 474-477)
```

### 2. Gaze Estimation Logic

**Horizontal Gaze Ratio:**
```
horizontal_ratio = (iris_center_x - eye_left_x) / eye_width
```
- `0.0` = Looking left
- `0.5` = Looking center
- `1.0` = Looking right

**Vertical Gaze Ratio:**
```
vertical_ratio = (iris_center_y - eye_top_y) / eye_height
```
- `0.0` = Looking up
- `0.5` = Looking center
- `1.0` = Looking down

**Averaging Both Eyes:**
The system averages the gaze ratios from both eyes for more stable tracking:
```python
final_h_ratio = (left_h_ratio + right_h_ratio) / 2
final_v_ratio = (left_v_ratio + right_v_ratio) / 2
```

### 3. Cursor Movement Mapping

**Gaze to Screen Coordinate Conversion:**
```python
screen_x = gaze_x * SCREEN_WIDTH * SENSITIVITY_X
screen_y = gaze_y * SCREEN_HEIGHT * SENSITIVITY_Y
```

**Smoothing:**
To reduce jitter, the system maintains a buffer of the last 5 gaze positions and averages them:
```python
smoothed_x = average(last_5_gaze_x_values)
smoothed_y = average(last_5_gaze_y_values)
```

**Sensitivity:**
- `SENSITIVITY_X = 2.5` - Higher values = more cursor movement per eye movement
- `SENSITIVITY_Y = 2.5` - Adjust these in the script for your comfort

### 4. Dwell-Based Click Detection

**Single Click Logic:**
1. Track cursor position continuously
2. If cursor stays within `DWELL_THRESHOLD` (30 pixels) for `DWELL_TIME_SINGLE_CLICK` (0.7s), trigger a click
3. Reset dwell timer if cursor moves away

**Double Click Logic:**
1. After first click, start a timer
2. If second click occurs within `DWELL_TIME_DOUBLE_CLICK` (0.5s), trigger double-click
3. Otherwise, treat as separate single clicks

**Visual Feedback:**
A yellow circle grows at the center of the video feed to show dwell progress.

### 5. Gaze-Based Scrolling

**Scroll Up:**
- Triggered when `gaze_y < 0.15` (looking significantly upward)
- Scrolls up by `SCROLL_AMOUNT` pixels

**Scroll Down:**
- Triggered when `gaze_y > 0.85` (looking significantly downward)
- Scrolls down by `SCROLL_AMOUNT` pixels

**Cooldown:**
A 3-frame cooldown prevents excessive scrolling.

---

## 🎮 Usage Instructions

1. **Start the program:**
   ```bash
   python eye_mouse_control.py
   ```

2. **Position yourself:**
   - Sit comfortably in front of your webcam
   - Ensure good lighting (avoid backlighting)
   - Keep your face centered in the camera view

3. **Control the cursor:**
   - **Move cursor:** Look around naturally
   - **Click:** Stare at a position for ~0.7 seconds (you'll see a yellow circle grow)
   - **Double-click:** Perform two quick dwells
   - **Scroll up:** Look upward
   - **Scroll down:** Look downward

4. **Exit:**
   - Press `q` on your keyboard to quit

---

## 🔧 Configuration

You can adjust these parameters in `eye_mouse_control.py`:

```python
# Cursor sensitivity (higher = more sensitive)
SENSITIVITY_X = 2.5
SENSITIVITY_Y = 2.5

# Smoothing (higher = smoother but slower)
SMOOTHING_FRAMES = 5

# Dwell click timing
DWELL_TIME_SINGLE_CLICK = 0.7  # seconds
DWELL_THRESHOLD = 30  # pixels

# Scroll sensitivity
SCROLL_THRESHOLD = 0.15  # 0-1 range
SCROLL_AMOUNT = 20  # pixels per scroll
```

---

## 🐛 Troubleshooting

### Problem: Python 3.14 - opencv-python installation fails
**Solution:** Python 3.14 is very new and opencv-python doesn't have pre-built wheels yet.

**Option 1 (Recommended):** Use Python 3.12 or earlier
```bash
# Download Python 3.12 from python.org
# Create a virtual environment with Python 3.12
python3.12 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Option 2:** Wait for opencv-python to release Python 3.14 wheels (check [PyPI](https://pypi.org/project/opencv-python/))

**Option 3:** Build from source (advanced users only)
```bash
pip install --no-binary opencv-python opencv-python
```

---

### Problem: Cursor is too sensitive or not sensitive enough
**Solution:** Adjust `SENSITIVITY_X` and `SENSITIVITY_Y` in the script
- Increase for more sensitivity
- Decrease for less sensitivity

### Problem: Cursor is jittery
**Solution:** Increase `SMOOTHING_FRAMES` (try 7-10)
- Higher values = smoother but slower response

### Problem: Clicks trigger too easily or not at all
**Solution:** Adjust `DWELL_TIME_SINGLE_CLICK`
- Increase if clicks trigger too easily
- Decrease if you have to stare too long

### Problem: "No face detected" message
**Solution:**
- Ensure good lighting
- Move closer to the camera
- Check if webcam is working (`cv2.VideoCapture(0)`)
- Try adjusting `min_detection_confidence` in the code (lower = more lenient)

### Problem: Webcam not opening
**Solution:**
- Check if another application is using the webcam
- Try changing camera index: `cv2.VideoCapture(1)` or `cv2.VideoCapture(2)`
- Verify webcam permissions

### Problem: Cursor moves in wrong direction
**Solution:**
- The X-axis is inverted in the code for natural control
- If needed, remove the line: `gaze_x = 1 - gaze_x` in `gaze_to_screen()`

### Problem: Poor performance (low FPS)
**Solution:**
- Close other applications
- Reduce camera resolution in the code (already set to 640x480)
- Reduce `SMOOTHING_FRAMES`
- Ensure you have a decent CPU (MediaPipe is CPU-intensive)

---

## 📊 Performance Tips

- **Expected FPS:** 20-30 FPS on modern laptops
- **Minimum FPS:** 15 FPS for usable experience
- **CPU Usage:** Moderate to high (MediaPipe is CPU-intensive)

**Optimization Tips:**
1. Close unnecessary applications
2. Use lower camera resolution
3. Reduce smoothing frames
4. Ensure good lighting (helps detection speed)

---

## 🎯 Calibration Tips

For best results:

1. **Lighting:** Use consistent, frontal lighting (avoid backlighting from windows)
2. **Distance:** Sit 50-70cm from the webcam
3. **Position:** Keep your face centered and level with the camera
4. **Glasses:** The system works with glasses, but may be slightly less accurate
5. **Practice:** Spend 2-3 minutes getting used to the sensitivity

**Fine-tuning:**
- Start with default settings
- Adjust sensitivity first (`SENSITIVITY_X/Y`)
- Then adjust smoothing if needed (`SMOOTHING_FRAMES`)
- Finally, tune dwell times for your preference

---

## 📝 Technical Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Webcam Input                         │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              EyeGazeTracker                             │
│  • MediaPipe Face Mesh (468 landmarks)                  │
│  • Iris tracking (landmarks 468-477)                    │
│  • Gaze ratio calculation                               │
│  • Smoothing (5-frame buffer)                           │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│             CursorController                            │
│  • Gaze → Screen coordinate mapping                     │
│  • Sensitivity adjustment                               │
│  • PyAutoGUI cursor movement                            │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│           InteractionHandler                            │
│  • Dwell detection (position + time)                    │
│  • Single/double click logic                            │
│  • Scroll detection (up/down gaze)                      │
└─────────────────────────────────────────────────────────┘
```

---

## 🔬 Advanced Customization

### Adding Blink Detection for Clicks
You can enhance the system by detecting blinks instead of dwells:
- Use eye aspect ratio (EAR) to detect blinks
- Trigger click on blink detection
- Requires additional landmark processing

### Multi-Monitor Support
For multi-monitor setups:
- Adjust `SCREEN_WIDTH` and `SCREEN_HEIGHT` to total screen area
- Use `pyautogui.size()` to get total screen dimensions

### Gesture-Based Actions
Extend the system with:
- Head tilts for additional commands
- Eyebrow raises for special actions
- Mouth opening for voice input trigger

---

## 📚 Learning Resources

**MediaPipe Face Mesh:**
- [Official Documentation](https://google.github.io/mediapipe/solutions/face_mesh.html)
- [Landmark Index Guide](https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png)

**OpenCV:**
- [OpenCV Python Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)

**PyAutoGUI:**
- [PyAutoGUI Documentation](https://pyautogui.readthedocs.io/)

---

## ⚠️ Limitations

- **Accuracy:** Not as precise as a physical mouse (±20-50 pixels typical)
- **Lighting:** Requires good, consistent lighting
- **Fatigue:** Extended use may cause eye strain (take breaks!)
- **Glasses:** May reduce accuracy slightly
- **Head Movement:** Works best with minimal head movement

---

## 🤝 Contributing

Feel free to enhance this system! Ideas:
- Add calibration routine
- Implement blink-based clicking
- Add gesture recognition
- Improve accuracy with machine learning
- Create GUI for settings adjustment

---

## 📄 License

This project is provided as-is for educational purposes.

---

## 🙏 Acknowledgments

- **MediaPipe** by Google for excellent face mesh detection
- **OpenCV** community for computer vision tools
- **PyAutoGUI** for cross-platform mouse control

---

**Happy hands-free computing! 👁️🖱️**
