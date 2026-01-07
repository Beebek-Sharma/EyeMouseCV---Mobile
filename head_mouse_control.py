"""
Head-Pose Mouse Control System (MediaPipe Tasks API)
====================================================
A hands-free mouse control system using webcam-based head tracking.
Uses head movement instead of eye tracking for better accuracy with IP Webcam.

Author: Computer Vision Engineer
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import time
from collections import deque
import urllib.request

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# IP Webcam Configuration
IP_WEBCAM_URL = "http://192.168.18.205:8080/video"

# Screen settings
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Head movement sensitivity (higher = more sensitive cursor movement)
SENSITIVITY_X = 15.0  # Horizontal sensitivity
SENSITIVITY_Y = 15.0  # Vertical sensitivity

# Smoothing settings
SMOOTHING_FRAMES = 3  # Balance between smoothness and responsiveness

# Dwell click settings
DWELL_TIME_SINGLE_CLICK = 0.8  # seconds to trigger single click
DWELL_THRESHOLD = 40  # pixel distance to consider "dwelling"

# Visual feedback colors (BGR format)
COLOR_DWELL_PROGRESS = (0, 255, 255)  # Yellow
COLOR_CLICK_FEEDBACK = (0, 255, 0)    # Green
COLOR_FACE_POINTS = (0, 255, 0)       # Green

# MediaPipe model path
MODEL_PATH = 'face_landmarker.task'

# ============================================================================
# HEAD TRACKING CLASS
# ============================================================================

class HeadPoseTracker:
    """
    Tracks head pose using MediaPipe Face Landmarker.
    Uses nose position relative to face center for cursor control.
    """
    
    def __init__(self):
        # Download model if needed
        self._download_model()
        
        # Initialize MediaPipe Face Landmarker
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # Smoothing buffers
        self.pos_x_buffer = deque(maxlen=SMOOTHING_FRAMES)
        self.pos_y_buffer = deque(maxlen=SMOOTHING_FRAMES)
        
        # Calibration - center position
        self.center_x = None
        self.center_y = None
        self.calibration_frames = 0
        self.calibration_needed = 30  # Frames to calibrate
        
        # Key landmark indices
        self.NOSE_TIP = 1
        self.LEFT_EYE = 33
        self.RIGHT_EYE = 263
        self.LEFT_MOUTH = 61
        self.RIGHT_MOUTH = 291
        
    def _download_model(self):
        """Download MediaPipe face landmarker model if not exists."""
        import os
        if not os.path.exists(MODEL_PATH):
            print("Downloading face landmarker model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            try:
                urllib.request.urlretrieve(url, MODEL_PATH)
                print("Model downloaded successfully!")
            except Exception as e:
                print(f"Error downloading model: {e}")
                raise
    
    def process_frame(self, frame):
        """
        Process frame and extract head position.
        
        Returns:
            (cursor_x, cursor_y, landmarks, is_calibrated)
        """
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect face
        detection_result = self.detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            return None, None, None, False
        
        # Get landmarks
        face_landmarks = detection_result.face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Extract key points
        nose = face_landmarks[self.NOSE_TIP]
        nose_x, nose_y = int(nose.x * w), int(nose.y * h)
        
        # Get face bounding box for normalization
        left_eye = face_landmarks[self.LEFT_EYE]
        right_eye = face_landmarks[self.RIGHT_EYE]
        face_width = abs(right_eye.x - left_eye.x) * w
        
        # Calibration phase - establish center position
        if self.calibration_frames < self.calibration_needed:
            if self.center_x is None:
                self.center_x = nose_x
                self.center_y = nose_y
            else:
                # Average calibration
                alpha = 0.9
                self.center_x = alpha * self.center_x + (1 - alpha) * nose_x
                self.center_y = alpha * self.center_y + (1 - alpha) * nose_y
            
            self.calibration_frames += 1
            return None, None, self._get_landmarks(face_landmarks, w, h), False
        
        # Calculate relative position from center
        rel_x = (nose_x - self.center_x) / (face_width + 1)
        rel_y = (nose_y - self.center_y) / (face_width + 1)
        
        # Apply smoothing
        self.pos_x_buffer.append(rel_x)
        self.pos_y_buffer.append(rel_y)
        
        smoothed_x = sum(self.pos_x_buffer) / len(self.pos_x_buffer)
        smoothed_y = sum(self.pos_y_buffer) / len(self.pos_y_buffer)
        
        # Convert to screen coordinates
        screen_x = int(SCREEN_WIDTH / 2 - smoothed_x * SCREEN_WIDTH * SENSITIVITY_X)
        screen_y = int(SCREEN_HEIGHT / 2 + smoothed_y * SCREEN_HEIGHT * SENSITIVITY_Y)
        
        # Clamp to screen
        screen_x = max(0, min(SCREEN_WIDTH - 1, screen_x))
        screen_y = max(0, min(SCREEN_HEIGHT - 1, screen_y))
        
        return screen_x, screen_y, self._get_landmarks(face_landmarks, w, h), True
    
    def _get_landmarks(self, face_landmarks, w, h):
        """Convert landmarks to pixel coordinates."""
        landmarks = []
        for landmark in face_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmarks.append((x, y))
        return landmarks
    
    def reset_calibration(self):
        """Reset calibration."""
        self.center_x = None
        self.center_y = None
        self.calibration_frames = 0

# ============================================================================
# CURSOR CONTROLLER CLASS
# ============================================================================

class CursorController:
    """Controls cursor movement."""
    
    def __init__(self):
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        
        # Try win32api for faster movement
        try:
            import win32api
            self.use_win32 = True
            self.win32api = win32api
        except ImportError:
            self.use_win32 = False
    
    def move_cursor(self, screen_x, screen_y):
        """Move cursor instantly."""
        if self.use_win32:
            self.win32api.SetCursorPos((screen_x, screen_y))
        else:
            pyautogui.moveTo(screen_x, screen_y, duration=0, _pause=False)

# ============================================================================
# INTERACTION HANDLER CLASS
# ============================================================================

class InteractionHandler:
    """Handles dwell-based clicking."""
    
    def __init__(self):
        self.dwell_start_time = None
        self.dwell_position = None
        
    def update_dwell(self, current_pos):
        """Update dwell state and trigger clicks."""
        current_time = time.time()
        
        if self.dwell_position is None:
            self.dwell_position = current_pos
            self.dwell_start_time = current_time
            return None
        
        # Check distance
        distance = np.sqrt((current_pos[0] - self.dwell_position[0])**2 + 
                          (current_pos[1] - self.dwell_position[1])**2)
        
        if distance > DWELL_THRESHOLD:
            self.dwell_position = current_pos
            self.dwell_start_time = current_time
            return None
        
        # Check dwell time
        dwell_duration = current_time - self.dwell_start_time
        
        if dwell_duration >= DWELL_TIME_SINGLE_CLICK:
            pyautogui.click()
            self.dwell_position = None
            self.dwell_start_time = None
            return 'click'
        
        return None
    
    def get_dwell_progress(self):
        """Get dwell progress (0-1)."""
        if self.dwell_start_time is None:
            return 0
        dwell_duration = time.time() - self.dwell_start_time
        return min(1.0, dwell_duration / DWELL_TIME_SINGLE_CLICK)

# ============================================================================
# VISUALIZATION
# ============================================================================

def draw_feedback(frame, landmarks, dwell_progress, last_action, is_calibrated):
    """Draw visual feedback."""
    if landmarks and len(landmarks) > 1:
        # Draw nose tip
        cv2.circle(frame, landmarks[1], 5, (0, 0, 255), -1)
        # Draw eyes
        if len(landmarks) > 263:
            cv2.circle(frame, landmarks[33], 3, COLOR_FACE_POINTS, -1)
            cv2.circle(frame, landmarks[263], 3, COLOR_FACE_POINTS, -1)
    
    # Calibration status
    if not is_calibrated:
        cv2.putText(frame, "CALIBRATING... Keep head still", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    
    # Dwell progress
    if dwell_progress > 0 and is_calibrated:
        center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
        radius = int(40 * dwell_progress)
        cv2.circle(frame, (center_x, center_y), radius, COLOR_DWELL_PROGRESS, 3)
    
    # Click feedback
    if last_action:
        cv2.putText(frame, "CLICK!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                   1, COLOR_CLICK_FEEDBACK, 2)

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main function."""
    print("=" * 60)
    print("Head-Pose Mouse Control System (IP Webcam)")
    print("=" * 60)
    print("Instructions:")
    print("  - Keep head still for 1 second to calibrate")
    print("  - Move head to control cursor")
    print("  - Dwell (keep cursor still) to click")
    print("  - Press 'q' to quit")
    print("  - Press 'r' to recalibrate")
    print("=" * 60)
    
    # Initialize
    tracker = HeadPoseTracker()
    cursor_controller = CursorController()
    interaction_handler = InteractionHandler()
    
    # Connect to IP Webcam
    print(f"\nConnecting to {IP_WEBCAM_URL}...")
    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    
    if not cap.isOpened():
        print("ERROR: Could not connect to IP Webcam!")
        return
    
    print("✓ Connected!")
    
    # Settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    last_action = None
    action_time = 0
    fps_time = time.time()
    fps_count = 0
    fps = 0
    
    print("\nStarting... Look at camera and keep head still for calibration!")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Process frame
        screen_x, screen_y, landmarks, is_calibrated = tracker.process_frame(frame)
        
        if screen_x is not None and screen_y is not None and is_calibrated:
            # Move cursor
            cursor_controller.move_cursor(screen_x, screen_y)
            
            # Handle dwell clicking
            action = interaction_handler.update_dwell((screen_x, screen_y))
            if action:
                last_action = action
                action_time = time.time()
        
        # Clear action after 0.5s
        if last_action and (time.time() - action_time) > 0.5:
            last_action = None
        
        # Get dwell progress
        dwell_progress = interaction_handler.get_dwell_progress()
        
        # Draw feedback
        draw_feedback(frame, landmarks, dwell_progress, last_action, is_calibrated)
        
        # FPS
        fps_count += 1
        if time.time() - fps_time >= 1.0:
            fps = fps_count
            fps_count = 0
            fps_time = time.time()
        
        cv2.putText(frame, f"FPS: {fps}", (frame.shape[1] - 100, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Status
        status = "Ready" if is_calibrated else "Calibrating..."
        if landmarks is None:
            status = "No face detected"
        cv2.putText(frame, status, (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display
        cv2.imshow('Head-Pose Mouse Control', frame)
        
        # Keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            tracker.reset_calibration()
            print("Recalibrating... Keep head still!")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("System stopped!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
