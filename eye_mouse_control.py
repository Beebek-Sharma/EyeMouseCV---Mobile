"""
Eye-Gaze Mouse Control System
==============================
A hands-free mouse control system using webcam-based eye tracking.

Author: Computer Vision Engineer
Target Audience: Beginner to early-intermediate Python users
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from collections import deque

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# Screen settings
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Gaze sensitivity (higher = more sensitive cursor movement)
SENSITIVITY_X = 2.5
SENSITIVITY_Y = 2.5

# Smoothing settings (higher = smoother but slower response)
SMOOTHING_FRAMES = 5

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

# ============================================================================
# EYE TRACKING CLASS
# ============================================================================

class EyeGazeTracker:
    """
    Tracks eye gaze using MediaPipe Face Mesh and estimates gaze direction.
    """
    
    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # Enable iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Smoothing buffers for gaze coordinates
        self.gaze_x_buffer = deque(maxlen=SMOOTHING_FRAMES)
        self.gaze_y_buffer = deque(maxlen=SMOOTHING_FRAMES)
        
        # Eye landmark indices (MediaPipe Face Mesh)
        # Left eye: 33, 133, 160, 159, 158, 157, 173, 246
        # Right eye: 362, 263, 387, 386, 385, 384, 398, 466
        # Left iris: 468, 469, 470, 471, 472
        # Right iris: 473, 474, 475, 476, 477
        
        self.LEFT_IRIS = [469, 470, 471, 472]
        self.RIGHT_IRIS = [474, 475, 476, 477]
        self.LEFT_EYE_CORNERS = [33, 133]  # inner, outer
        self.RIGHT_EYE_CORNERS = [362, 263]  # inner, outer
        
    def get_gaze_ratio(self, eye_points, iris_points):
        """
        Calculate gaze ratio (0 to 1) for horizontal and vertical direction.
        
        Args:
            eye_points: List of (x, y) tuples for eye corners
            iris_points: List of (x, y) tuples for iris landmarks
            
        Returns:
            (horizontal_ratio, vertical_ratio) where 0.5 is center
        """
        # Get eye region boundaries
        eye_left = min(eye_points, key=lambda p: p[0])
        eye_right = max(eye_points, key=lambda p: p[0])
        eye_top = min(eye_points, key=lambda p: p[1])
        eye_bottom = max(eye_points, key=lambda p: p[1])
        
        # Calculate iris center
        iris_center_x = sum(p[0] for p in iris_points) / len(iris_points)
        iris_center_y = sum(p[1] for p in iris_points) / len(iris_points)
        
        # Calculate ratios (0 = left/top, 1 = right/bottom)
        eye_width = eye_right[0] - eye_left[0]
        eye_height = eye_bottom[1] - eye_top[1]
        
        if eye_width > 0:
            horizontal_ratio = (iris_center_x - eye_left[0]) / eye_width
        else:
            horizontal_ratio = 0.5
            
        if eye_height > 0:
            vertical_ratio = (iris_center_y - eye_top[1]) / eye_height
        else:
            vertical_ratio = 0.5
        
        return horizontal_ratio, vertical_ratio
    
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
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None, None, None
        
        # Get face landmarks
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Extract landmark coordinates
        landmarks = []
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmarks.append((x, y))
        
        # Get eye and iris points
        left_eye_points = [landmarks[i] for i in self.LEFT_EYE_CORNERS]
        right_eye_points = [landmarks[i] for i in self.RIGHT_EYE_CORNERS]
        left_iris_points = [landmarks[i] for i in self.LEFT_IRIS]
        right_iris_points = [landmarks[i] for i in self.RIGHT_IRIS]
        
        # Calculate gaze ratios for both eyes
        left_h_ratio, left_v_ratio = self.get_gaze_ratio(left_eye_points, left_iris_points)
        right_h_ratio, right_v_ratio = self.get_gaze_ratio(right_eye_points, right_iris_points)
        
        # Average both eyes for more stable tracking
        h_ratio = (left_h_ratio + right_h_ratio) / 2
        v_ratio = (left_v_ratio + right_v_ratio) / 2
        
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
    """
    
    def __init__(self):
        # Disable PyAutoGUI failsafe (moving mouse to corner won't raise exception)
        pyautogui.FAILSAFE = False
        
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
        Move the mouse cursor to the specified screen position.
        """
        pyautogui.moveTo(screen_x, screen_y, duration=0)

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

def draw_feedback(frame, landmarks, dwell_progress, last_action):
    """
    Draw visual feedback on the video frame.
    
    Args:
        frame: Video frame to draw on
        landmarks: Face landmarks
        dwell_progress: Current dwell progress (0-1)
        last_action: Last action performed ('single_click', 'double_click', or None)
    """
    if landmarks:
        # Draw a subset of face mesh points for visual feedback
        for i in [33, 133, 362, 263, 469, 474]:  # Eye corners and iris centers
            if i < len(landmarks):
                cv2.circle(frame, landmarks[i], 2, COLOR_FACE_MESH, -1)
    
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
    print("Eye-Gaze Mouse Control System")
    print("=" * 60)
    print("Instructions:")
    print("  - Look around to move the cursor")
    print("  - Dwell (stare) at a position to click")
    print("  - Two quick dwells for double-click")
    print("  - Look up/down to scroll")
    print("  - Press 'q' to quit")
    print("=" * 60)
    
    # Initialize components
    tracker = EyeGazeTracker()
    cursor_controller = CursorController()
    interaction_handler = InteractionHandler()
    
    # Open IP Webcam stream from mobile device
    # IP Webcam URL format: http://IP:PORT/video
    ip_webcam_url = "http://192.168.18.205:8080/video"
    cap = cv2.VideoCapture(ip_webcam_url)
    
    if not cap.isOpened():
        print("ERROR: Could not connect to IP Webcam!")
        print(f"Make sure IP Webcam is running on your phone at: {ip_webcam_url}")
        return
    
    # Set camera resolution (lower = faster processing)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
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
            print("ERROR: Failed to read from webcam!")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Process frame and get gaze coordinates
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
        
        # Draw visual feedback
        draw_feedback(frame, landmarks, dwell_progress, last_action)
        
        # Calculate and display FPS
        fps_frame_count += 1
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
        cv2.imshow('Eye-Gaze Mouse Control', frame)
        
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
