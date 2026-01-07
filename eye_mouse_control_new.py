"""
Eye-Gaze Mouse Control System (MediaPipe Tasks API)
====================================================
A hands-free mouse control system using webcam-based eye tracking.
Updated to use MediaPipe Tasks API (0.10.31+) and IP Webcam support.

Author: Computer Vision Engineer
Target Audience: Beginner to early-intermediate Python users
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

# Gaze sensitivity (higher = more sensitive cursor movement)
# Moderate sensitivity for accurate iris tracking
SENSITIVITY_X = 2.5
SENSITIVITY_Y = 2.5

# Smoothing settings (higher = smoother but slower response)
# Moderate smoothing for balance
SMOOTHING_FRAMES = 3

# Frame skipping - disabled for better iris tracking accuracy
FRAME_SKIP = 1  # Process every frame

# Dwell click settings
DWELL_TIME_SINGLE_CLICK = 0.7  # seconds to trigger single click
DWELL_TIME_DOUBLE_CLICK = 0.5  # max time between two clicks for double-click
DWELL_THRESHOLD = 30  # pixel distance to consider "dwelling"

# Scroll settings
SCROLL_THRESHOLD = 0.15  # gaze ratio threshold for scroll activation
SCROLL_AMOUNT = 20  # pixels to scroll per frame

# Visual feedback colors (BGR format)
COLOR_DWELL_PROGRESS = (0, 255, 255)  # Yellow
COLOR_CLICK_FEEDBACK = (0, 255, 0)    # Green
COLOR_FACE_MESH = (0, 255, 0)         # Green

# MediaPipe model path (will be downloaded automatically)
MODEL_PATH = 'face_landmarker.task'

# ============================================================================
# EYE TRACKING CLASS (MediaPipe Tasks API)
# ============================================================================

class EyeGazeTracker:
    """
    Tracks eye gaze using MediaPipe Face Landmarker and estimates gaze direction.
    Uses the new MediaPipe Tasks API (0.10.31+)
    """
    
    def __init__(self):
        # Download face landmarker model if not exists
        self._download_model()
        
        # Initialize MediaPipe Face Landmarker
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.3,  # Lowered for faster detection
            min_face_presence_confidence=0.3,   # Lowered for faster detection
            min_tracking_confidence=0.3         # Lowered for faster tracking
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # Smoothing buffers for gaze coordinates
        self.gaze_x_buffer = deque(maxlen=SMOOTHING_FRAMES)
        self.gaze_y_buffer = deque(maxlen=SMOOTHING_FRAMES)
        
        # Eye landmark indices (MediaPipe Face Mesh - 478 landmarks)
        # Iris landmarks (center of iris)
        self.LEFT_IRIS_CENTER = 468
        self.RIGHT_IRIS_CENTER = 473
        
        # Eye contour landmarks for better tracking
        self.LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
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
                print("Please download manually from:")
                print(url)
                raise
    
    def get_eye_gaze_ratio(self, eye_landmarks, iris_center):
        """
        Calculate gaze ratio using iris center and eye boundaries.
        
        Args:
            eye_landmarks: List of (x, y) tuples for eye contour
            iris_center: (x, y) tuple for iris center
            
        Returns:
            (horizontal_ratio, vertical_ratio) where 0.5 is center
        """
        if not eye_landmarks or not iris_center:
            return 0.5, 0.5
        
        # Get eye bounding box
        eye_xs = [p[0] for p in eye_landmarks]
        eye_ys = [p[1] for p in eye_landmarks]
        
        eye_left = min(eye_xs)
        eye_right = max(eye_xs)
        eye_top = min(eye_ys)
        eye_bottom = max(eye_ys)
        
        eye_width = eye_right - eye_left
        eye_height = eye_bottom - eye_top
        
        if eye_width == 0 or eye_height == 0:
            return 0.5, 0.5
        
        # Calculate iris position relative to eye
        h_ratio = (iris_center[0] - eye_left) / eye_width
        v_ratio = (iris_center[1] - eye_top) / eye_height
        
        # Clamp to valid range
        h_ratio = max(0.0, min(1.0, h_ratio))
        v_ratio = max(0.0, min(1.0, v_ratio))
        
        return h_ratio, v_ratio
    
    def process_frame(self, frame):
        """
        Process a video frame and extract gaze coordinates.
        
        Args:
            frame: BGR image from webcam
            
        Returns:
            (gaze_x, gaze_y, landmarks) or (None, None, None) if no face detected
        """
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect face landmarks
        detection_result = self.detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            return None, None, None
        
        # Get face landmarks
        face_landmarks = detection_result.face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Check if we have enough landmarks (should be 478 with iris)
        if len(face_landmarks) < 474:
            return None, None, None
        
        # Extract landmark coordinates
        landmarks = []
        for landmark in face_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmarks.append((x, y))
        
        # Get iris centers
        left_iris_center = landmarks[self.LEFT_IRIS_CENTER]
        right_iris_center = landmarks[self.RIGHT_IRIS_CENTER]
        
        # Get eye contours
        left_eye_points = [landmarks[i] for i in self.LEFT_EYE]
        right_eye_points = [landmarks[i] for i in self.RIGHT_EYE]
        
        # Calculate gaze ratios for both eyes
        left_h, left_v = self.get_eye_gaze_ratio(left_eye_points, left_iris_center)
        right_h, right_v = self.get_eye_gaze_ratio(right_eye_points, right_iris_center)
        
        # Average both eyes
        h_ratio = (left_h + right_h) / 2
        v_ratio = (left_v + right_v) / 2
        
        # Apply smoothing
        self.gaze_x_buffer.append(h_ratio)
        self.gaze_y_buffer.append(v_ratio)
        
        smoothed_x = sum(self.gaze_x_buffer) / len(self.gaze_x_buffer)
        smoothed_y = sum(self.gaze_y_buffer) / len(self.gaze_y_buffer)
        
        return smoothed_x, smoothed_y, landmarks

# ============================================================================
# CURSOR CONTROLLER CLASS
# ============================================================================

class CursorController:
    """
    Maps gaze coordinates to screen coordinates and controls cursor movement.
    Uses direct Windows API for instant cursor movement (no delay).
    """
    
    def __init__(self):
        # Disable PyAutoGUI failsafe (moving mouse to corner won't raise exception)
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0  # Remove any pause between PyAutoGUI commands
        
        # Try to import win32api for faster cursor movement
        try:
            import win32api
            self.use_win32 = True
            self.win32api = win32api
        except ImportError:
            self.use_win32 = False
        
        # Calibration offsets (can be adjusted for better accuracy)
        self.offset_x = 0
        self.offset_y = 0
        
    def gaze_to_screen(self, gaze_x, gaze_y):
        """
        Convert normalized gaze coordinates (0-1) to screen coordinates.
        
        Args:
            gaze_x: Horizontal gaze ratio (0 = left, 1 = right)
            gaze_y: Vertical gaze ratio (0 = top, 1 = bottom)
            
        Returns:
            (screen_x, screen_y) in pixels
        """
        # Invert X axis (gaze left = cursor left)
        gaze_x = 1 - gaze_x
        
        # Apply sensitivity and map to screen
        screen_x = int(gaze_x * SCREEN_WIDTH * SENSITIVITY_X - 
                      (SCREEN_WIDTH * (SENSITIVITY_X - 1) / 2) + self.offset_x)
        screen_y = int(gaze_y * SCREEN_HEIGHT * SENSITIVITY_Y - 
                      (SCREEN_HEIGHT * (SENSITIVITY_Y - 1) / 2) + self.offset_y)
        
        # Clamp to screen boundaries
        screen_x = max(0, min(SCREEN_WIDTH - 1, screen_x))
        screen_y = max(0, min(SCREEN_HEIGHT - 1, screen_y))
        
        return screen_x, screen_y
    
    def move_cursor(self, screen_x, screen_y):
        """
        Move the mouse cursor to the specified screen position instantly.
        Uses Windows API for zero-latency movement.
        """
        if self.use_win32:
            # Use win32api for instant cursor movement (much faster)
            self.win32api.SetCursorPos((screen_x, screen_y))
        else:
            # Fallback to PyAutoGUI with zero duration
            pyautogui.moveTo(screen_x, screen_y, duration=0, _pause=False)

# ============================================================================
# INTERACTION HANDLER CLASS
# ============================================================================

class InteractionHandler:
    """
    Handles dwell-based clicking and gaze-based scrolling.
    """
    
    def __init__(self):
        # Dwell tracking
        self.dwell_start_time = None
        self.dwell_position = None
        self.last_click_time = 0
        self.click_count = 0
        
        # Scroll tracking
        self.scroll_cooldown = 0
        
    def update_dwell(self, current_pos):
        """
        Update dwell state and trigger clicks if threshold is met.
        
        Args:
            current_pos: (x, y) tuple of current cursor position
            
        Returns:
            'single_click', 'double_click', or None
        """
        current_time = time.time()
        
        # Check if cursor is dwelling at a position
        if self.dwell_position is None:
            # Start new dwell
            self.dwell_position = current_pos
            self.dwell_start_time = current_time
            return None
        
        # Calculate distance from dwell start position
        distance = np.sqrt((current_pos[0] - self.dwell_position[0])**2 + 
                          (current_pos[1] - self.dwell_position[1])**2)
        
        if distance > DWELL_THRESHOLD:
            # Cursor moved, reset dwell
            self.dwell_position = current_pos
            self.dwell_start_time = current_time
            return None
        
        # Check if dwell time threshold is met
        dwell_duration = current_time - self.dwell_start_time
        
        if dwell_duration >= DWELL_TIME_SINGLE_CLICK:
            # Trigger click
            pyautogui.click()
            
            # Check for double-click
            time_since_last_click = current_time - self.last_click_time
            
            if time_since_last_click <= DWELL_TIME_DOUBLE_CLICK and self.click_count == 1:
                # This is a double-click
                self.click_count = 0
                self.last_click_time = 0
                self.dwell_position = None
                self.dwell_start_time = None
                return 'double_click'
            else:
                # This is a single click
                self.click_count = 1
                self.last_click_time = current_time
                self.dwell_position = None
                self.dwell_start_time = None
                return 'single_click'
        
        return None
    
    def get_dwell_progress(self):
        """
        Get current dwell progress (0 to 1).
        """
        if self.dwell_start_time is None:
            return 0
        
        dwell_duration = time.time() - self.dwell_start_time
        progress = min(1.0, dwell_duration / DWELL_TIME_SINGLE_CLICK)
        return progress
    
    def update_scroll(self, gaze_y):
        """
        Update scroll state based on vertical gaze position.
        
        Args:
            gaze_y: Vertical gaze ratio (0 = top, 1 = bottom)
        """
        if self.scroll_cooldown > 0:
            self.scroll_cooldown -= 1
            return
        
        # Scroll up if looking up
        if gaze_y < SCROLL_THRESHOLD:
            pyautogui.scroll(SCROLL_AMOUNT)
            self.scroll_cooldown = 3  # Prevent too rapid scrolling
        
        # Scroll down if looking down
        elif gaze_y > (1 - SCROLL_THRESHOLD):
            pyautogui.scroll(-SCROLL_AMOUNT)
            self.scroll_cooldown = 3

# ============================================================================
# VISUALIZATION HELPER
# ============================================================================

def draw_feedback(frame, landmarks, dwell_progress, last_action, gaze_x=None, gaze_y=None):
    """
    Draw visual feedback on the video frame.
    
    Args:
        frame: Video frame to draw on
        landmarks: Face landmarks
        dwell_progress: Current dwell progress (0-1)
        last_action: Last action performed ('single_click', 'double_click', or None)
        gaze_x: Horizontal gaze ratio (for debugging)
        gaze_y: Vertical gaze ratio (for debugging)
    """
    if landmarks and len(landmarks) > 473:
        # Draw iris centers (red circles)
        cv2.circle(frame, landmarks[468], 3, (0, 0, 255), -1)  # Left iris
        cv2.circle(frame, landmarks[473], 3, (0, 0, 255), -1)  # Right iris
        
        # Draw eye corners (green)
        cv2.circle(frame, landmarks[33], 2, COLOR_FACE_MESH, -1)   # Left eye inner
        cv2.circle(frame, landmarks[133], 2, COLOR_FACE_MESH, -1)  # Left eye outer
        cv2.circle(frame, landmarks[362], 2, COLOR_FACE_MESH, -1)  # Right eye inner
        cv2.circle(frame, landmarks[263], 2, COLOR_FACE_MESH, -1)  # Right eye outer
        
        # Draw gaze ratio values for debugging
        if gaze_x is not None and gaze_y is not None:
            cv2.putText(frame, f"Gaze X: {gaze_x:.2f}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, f"Gaze Y: {gaze_y:.2f}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Draw dwell progress indicator
    if dwell_progress > 0:
        center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
        radius = int(30 * dwell_progress)
        cv2.circle(frame, (center_x, center_y), radius, COLOR_DWELL_PROGRESS, 2)
    
    # Draw click feedback
    if last_action:
        text = "DOUBLE CLICK!" if last_action == 'double_click' else "CLICK!"
        cv2.putText(frame, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, COLOR_CLICK_FEEDBACK, 2)

# ============================================================================
# MAIN CONTROL LOOP
# ============================================================================

def main():
    """
    Main function to run the eye-gaze mouse control system.
    """
    print("=" * 60)
    print("Eye-Gaze Mouse Control System (IP Webcam)")
    print("=" * 60)
    print("Instructions:")
    print("  - Look around to move the cursor")
    print("  - Dwell (stare) at a position to click")
    print("  - Two quick dwells for double-click")
    print("  - Look up/down to scroll")
    print("  - Press 'q' to quit")
    print("=" * 60)
    print(f"Connecting to IP Webcam: {IP_WEBCAM_URL}")
    print("=" * 60)
    
    # Initialize components
    print("\nInitializing eye tracker...")
    tracker = EyeGazeTracker()
    cursor_controller = CursorController()
    interaction_handler = InteractionHandler()
    
    # Open IP Webcam stream
    print(f"Connecting to IP Webcam at {IP_WEBCAM_URL}...")
    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    
    if not cap.isOpened():
        print("ERROR: Could not connect to IP Webcam!")
        print(f"Make sure IP Webcam is running on your phone at: {IP_WEBCAM_URL}")
        print("\nTroubleshooting:")
        print("1. Check that IP Webcam app is running on your phone")
        print("2. Verify the IP address and port are correct")
        print("3. Make sure your phone and computer are on the same network")
        return
    
    print("✓ Connected to IP Webcam successfully!")
    
    # Optimize camera settings for lower latency
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for lower latency
    cap.set(cv2.CAP_PROP_FPS, 30)  # Request higher FPS
    
    # FPS tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    last_action = None
    action_display_time = 0
    
    print("\nStarting eye tracking... Look at the camera!")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("ERROR: Failed to read from IP Webcam!")
            break
        
        # Skip frames for faster processing
        fps_frame_count += 1
        if fps_frame_count % FRAME_SKIP != 0:
            # Still display the frame but don't process it
            cv2.imshow('Eye-Gaze Mouse Control (IP Webcam)', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nExiting...")
                break
            continue
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Process frame at full resolution for accurate iris tracking
        gaze_x, gaze_y, landmarks = tracker.process_frame(frame)
        
        if gaze_x is not None and gaze_y is not None:
            # Map gaze to screen coordinates
            screen_x, screen_y = cursor_controller.gaze_to_screen(gaze_x, gaze_y)
            
            # Move cursor
            cursor_controller.move_cursor(screen_x, screen_y)
            
            # Handle dwell-based clicking
            action = interaction_handler.update_dwell((screen_x, screen_y))
            if action:
                last_action = action
                action_display_time = time.time()
            
            # Handle scrolling
            interaction_handler.update_scroll(gaze_y)
        
        # Clear action display after 0.5 seconds
        if last_action and (time.time() - action_display_time) > 0.5:
            last_action = None
        
        # Get dwell progress for visualization
        dwell_progress = interaction_handler.get_dwell_progress()
        
        # Draw visual feedback with gaze debugging
        draw_feedback(frame, landmarks, dwell_progress, last_action, gaze_x, gaze_y)
        
        # Calculate and display FPS
        if time.time() - fps_start_time >= 1.0:
            fps = fps_frame_count
            fps_frame_count = 0
            fps_start_time = time.time()
        
        cv2.putText(frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2)
        
        # Show status
        status = "Tracking" if gaze_x is not None else "No face detected"
        cv2.putText(frame, status, (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Eye-Gaze Mouse Control (IP Webcam)', frame)
        
        # Check for quit command
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nExiting...")
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("System stopped successfully!")

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting...")
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
