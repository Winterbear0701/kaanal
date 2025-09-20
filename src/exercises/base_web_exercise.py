import cv2
import time
import threading
import numpy as np
from src.detection.pose_detector import PoseDetector
from src.utils.db_handler import MongoLogger
from src.face_recognition.face_recognizer import FaceRecognizer
import os

class BaseWebExercise:
    def __init__(self, username, exercise_name):
        self.username = username
        self.exercise_name = exercise_name
        self.detector = PoseDetector(detectionCon=0.75, trackCon=0.75)
        self.logger = MongoLogger()
        
        # Initialize face recognizer
        embeddings_file = 'data/embeddings/face_embeddings.json'
        self.face_recognizer = None
        if os.path.exists(embeddings_file):
            try:
                self.face_recognizer = FaceRecognizer(embeddings_file)
            except Exception as e:
                print(f"Warning: Could not initialize face recognizer: {e}")
        
        # Web-specific attributes
        self.is_running = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.cap = None
        self.exercise_data = {
            'reps': 0,
            'sets': 0,
            'current_set_reps': 0,
            'is_ready': False,
            'status': 'Initializing...',
            'countdown': 0,
            'last_rep_score': 0,
            'scores': [],
            'face_recognition_status': 'No face data'
        }
        self.data_lock = threading.Lock()
        self.face_results = []
        
    def start_camera(self):
        """Start the camera for exercise tracking"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                return False
            
            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to prevent lag
            
            self.is_running = True
            return True
        except Exception as e:
            print(f"Error starting camera: {e}")
            return False
    
    def stop_camera(self):
        """Stop the camera and cleanup"""
        self.is_running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
    
    def get_current_frame(self):
        """Get the current processed frame"""
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
    
    def get_exercise_data(self):
        """Get current exercise data"""
        with self.data_lock:
            return self.exercise_data.copy()
    
    def start_countdown(self):
        """Start 5-second countdown"""
        def countdown_thread():
            for i in range(5, 0, -1):
                with self.data_lock:
                    self.exercise_data['countdown'] = i
                    self.exercise_data['status'] = f'Get ready... {i}'
                time.sleep(1)
            
            with self.data_lock:
                self.exercise_data['countdown'] = 0
                self.exercise_data['status'] = 'Exercise started!'
                
        threading.Thread(target=countdown_thread, daemon=True).start()
    
    def save_set_data(self, reps, score=None, left_reps=None, right_reps=None):
        """Save set data to database"""
        set_data = {
            "set_number": self.exercise_data['sets'] + 1,
            "timestamp": time.time()
        }
        
        # Handle bicep curls separately (dual arm tracking)
        if self.exercise_name == "bicep_curl" and left_reps is not None and right_reps is not None:
            set_data["reps_left"] = left_reps
            set_data["reps_right"] = right_reps
            set_data["reps"] = left_reps + right_reps  # Total for summary
        else:
            set_data["reps"] = reps
            
        if score is not None:
            set_data["avg_score"] = score
            
        # Log to database
        self.logger.log_workout_session(self.username, self.exercise_name, [set_data])
        
        with self.data_lock:
            self.exercise_data['sets'] += 1
            self.exercise_data['current_set_reps'] = 0
    
    def process_frame(self, frame):
        """Process a single frame - to be overridden by specific exercises"""
        # First do face recognition if available
        if self.face_recognizer:
            self.face_results = self.face_recognizer.recognize_faces_in_frame(frame)
            frame = self.face_recognizer.draw_recognition_results(frame, self.face_results)
            
            # Update face recognition status
            with self.data_lock:
                if self.face_results:
                    recognized_faces = [r for r in self.face_results if r['name'] == self.username]
                    if recognized_faces:
                        self.exercise_data['face_recognition_status'] = f'✓ {self.username} verified'
                    else:
                        unknown_faces = [r for r in self.face_results if r['name'] == 'Unknown']
                        if unknown_faces:
                            self.exercise_data['face_recognition_status'] = '⚠ Unknown person detected'
                        else:
                            self.exercise_data['face_recognition_status'] = 'Face detected'
                else:
                    self.exercise_data['face_recognition_status'] = 'No face detected'
        
        # Then do pose detection (to be implemented by specific exercises)
        raise NotImplementedError("This method must be implemented by specific exercise classes")
    
    def run_exercise_loop(self):
        """Main exercise processing loop"""
        while self.is_running and self.cap and self.cap.isOpened():
            try:
                success, frame = self.cap.read()
                if not success:
                    print("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                    
                # Process the frame for the specific exercise
                processed_frame = self.process_frame(frame)
                
                # Update current frame
                with self.frame_lock:
                    self.current_frame = processed_frame
                    
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                print(f"Error in exercise loop: {e}")
                time.sleep(0.1)
                continue
