import os
import json
import numpy as np
import cv2
from deepface import DeepFace
from scipy.spatial.distance import cdist
import logging
from typing import Dict, Tuple, Optional, List
import threading
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FaceRecognizer:
    """
    Face detection and recognition module.
    Handles real-time face detection, embedding generation, and recognition.
    """
    
    def __init__(self, embeddings_file_path: str, model_name: str = "Facenet512", threshold: float = 0.6):
        """
        Initialize FaceRecognizer with high-accuracy settings.
        
        Args:
            embeddings_file_path (str): Path to JSON file containing face embeddings
            model_name (str): DeepFace model name for embedding generation
            threshold (float): Distance threshold for face recognition (lower = stricter)
        """
        self.embeddings_file_path = embeddings_file_path
        self.model_name = model_name
        self.threshold = threshold
        self.known_embeddings = {}
        self.load_embeddings()
        # Use more accurate face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Balanced performance optimization for multi-face detection
        self.frame_skip_count = 0
        self.skip_frames = 3  # Process every 4th frame for good balance
        self.last_results = []  # Cache last results for skipped frames
        self.recognition_cooldown = 0  # Cooldown counter for recognition
        self.detection_only_mode = False  # Start with full recognition enabled
        
    def load_embeddings(self) -> bool:
        """
        Load face embeddings from JSON file.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not os.path.exists(self.embeddings_file_path):
                logger.warning(f"Embeddings file not found: {self.embeddings_file_path}")
                return False
                
            with open(self.embeddings_file_path, 'r') as f:
                embeddings_data = json.load(f)
            
            # Convert lists back to numpy arrays
            self.known_embeddings = {
                name: np.array(embedding) for name, embedding in embeddings_data.items()
            }
            
            logger.info(f"Loaded embeddings for {len(self.known_embeddings)} people")
            return True
            
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return False
    
    def generate_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate embedding for a face image.
        
        Args:
            face_image (numpy.ndarray): Face image array
            
        Returns:
            numpy.ndarray: Embedding vector or None if generation fails
        """
        try:
            # Convert to RGB if needed
            if len(face_image.shape) == 3 and face_image.shape[2] == 3:
                if face_image.dtype != np.uint8:
                    face_image = face_image.astype(np.uint8)
            
            result = DeepFace.represent(
                img_path=face_image,
                model_name=self.model_name,
                enforce_detection=False
            )
            
            if result and len(result) > 0:
                embedding = np.array(result[0]['embedding'])
                return embedding
            else:
                return None
                
        except Exception as e:
            logger.debug(f"Error generating embedding: {e}")
            return None
    
    def find_best_match(self, face_embedding: np.ndarray, matched_people: set = None) -> Tuple[Optional[str], float]:
        """
        Find the best matching person for a given face embedding with improved accuracy.
        
        Args:
            face_embedding (numpy.ndarray): Face embedding to match
            matched_people (set): Set of already matched people to exclude
            
        Returns:
            tuple: (person_name, distance) or (None, inf) if no match
        """
        if matched_people is None:
            matched_people = set()
            
        best_match = None
        best_distance = float('inf')
        
        face_embedding = face_embedding.reshape(1, -1)
        
        for person_name, known_embedding in self.known_embeddings.items():
            if person_name in matched_people:
                continue
                
            known_embedding = known_embedding.reshape(1, -1)
            
            # Use cosine distance for better accuracy with Facenet512
            if self.model_name == "Facenet512":
                # Normalize embeddings for cosine similarity
                face_norm = face_embedding / np.linalg.norm(face_embedding)
                known_norm = known_embedding / np.linalg.norm(known_embedding)
                distance = 1 - np.dot(face_norm, known_norm.T)[0][0]
            else:
                # Use euclidean distance for other models
                distance = cdist(face_embedding, known_embedding, metric='euclidean')[0][0]
            
            if distance < self.threshold and distance < best_distance:
                best_match = person_name
                best_distance = distance
        
        return best_match, best_distance
    
    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        High-accuracy face detection for multi-face recognition.
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            list: List of face bounding boxes (x, y, w, h)
        """
        # Handle different frame formats
        if len(frame.shape) == 3:
            if frame.shape[2] == 3:  # BGR
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            elif frame.shape[2] == 4:  # BGRA
                gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
            else:  # Unknown format, take first channel
                gray = frame[:, :, 0]
        elif len(frame.shape) == 2:  # Already grayscale
            gray = frame
        else:
            logger.error(f"Unsupported frame format: {frame.shape}")
            return []
        
        # Apply histogram equalization for better detection
        gray = cv2.equalizeHist(gray)
        
        # High-accuracy parameters for multi-face detection
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,      # More precise detection
            minNeighbors=5,        # Better filtering
            minSize=(60, 60),      # Larger minimum for better accuracy
            maxSize=(300, 300),    # Reasonable maximum size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces
    
    def recognize_faces_in_frame(self, frame: np.ndarray) -> List[Dict]:
        """
        High-accuracy multi-face recognition with proper identification.
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            list: List of dictionaries containing face information
        """
        # Moderate frame skipping for balanced performance
        self.frame_skip_count += 1
        if self.frame_skip_count <= self.skip_frames:
            return self.last_results  # Return cached results for skipped frames
        
        self.frame_skip_count = 0  # Reset counter
        
        faces = self.detect_faces(frame)
        results = []
        
        # If no known embeddings, just do detection
        if not self.known_embeddings or self.detection_only_mode:
            for (x, y, w, h) in faces:
                results.append({
                    'name': "Face Detected",
                    'confidence': 85,
                    'distance': 0,
                    'bbox': (x, y, w, h)
                })
            self.last_results = results
            return results
        
        # Process all detected faces for multi-face recognition
        matched_people = set()
        
        for (x, y, w, h) in faces:
            # Extract face region with padding for better accuracy
            padding = 15
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1], x + w + padding)
            y2 = min(frame.shape[0], y + h + padding)
            
            face_roi = frame[y1:y2, x1:x2]
            
            # Skip very small faces
            if w < 70 or h < 70:
                results.append({
                    'name': "Face Too Small",
                    'confidence': 0,
                    'distance': float('inf'),
                    'bbox': (x, y, w, h)
                })
                continue
            
            # Enhance face image quality for better recognition
            if len(face_roi.shape) == 3 and face_roi.shape[2] == 3:
                face_roi = cv2.bilateralFilter(face_roi, 9, 75, 75)
            
            # Generate embedding for the face
            face_embedding = self.generate_embedding(face_roi)
            
            if face_embedding is not None:
                # Find best match
                person_name, distance = self.find_best_match(face_embedding, matched_people)
                
                if person_name:
                    matched_people.add(person_name)
                    # Improved confidence calculation for Facenet512
                    if self.model_name == "Facenet512":
                        confidence = max(0, 100 * (1 - distance / 1.0))  # Scale for cosine distance
                    else:
                        confidence = max(0, 100 - (distance * 50))  # Scale for other models
                    
                    # Ensure minimum confidence for positive identification
                    if confidence < 60:
                        person_name = "Unknown"
                        confidence = 0
                else:
                    person_name = "Unknown"
                    confidence = 0
                
                results.append({
                    'name': person_name,
                    'confidence': round(confidence, 1),
                    'distance': distance if person_name != "Unknown" else float('inf'),
                    'bbox': (x, y, w, h)
                })
            else:
                results.append({
                    'name': "Unknown",
                    'confidence': 0,
                    'distance': float('inf'),
                    'bbox': (x, y, w, h)
                })
        
        self.last_results = results  # Cache results
        return results
    
    def draw_recognition_results(self, frame: np.ndarray, results: List[Dict]) -> np.ndarray:
        """
        Draw recognition results on the frame with color coding.
        Green for recognized faces, Red for unknown faces.
        
        Args:
            frame (numpy.ndarray): Input frame
            results (list): Recognition results
            
        Returns:
            numpy.ndarray: Frame with drawn results
        """
        for result in results:
            x, y, w, h = result['bbox']
            name = result['name']
            confidence = result['confidence']
            
            # Color coding based on recognition status
            if name == "Unknown" or name == "Face Too Small":
                color = (0, 0, 255)  # Red for unknown/problematic faces
                label = name
                text_color = (255, 255, 255)  # White text
            elif name == "Face Detected" or name == "Processing...":
                color = (0, 255, 255)  # Yellow for detection only
                label = name
                text_color = (0, 0, 0)  # Black text
            else:
                color = (0, 255, 0)  # Green for recognized faces
                label = f"{name} ({confidence:.1f}%)"
                text_color = (255, 255, 255)  # White text
            
            # Draw bounding box with thicker lines for better visibility
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            
            # Draw label background with some transparency effect
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            label_bg_height = label_size[1] + 20
            
            # Create a slightly larger background rectangle
            cv2.rectangle(frame, (x, y - label_bg_height), (x + label_size[0] + 10, y), color, -1)
            
            # Add a subtle border around the label
            cv2.rectangle(frame, (x, y - label_bg_height), (x + label_size[0] + 10, y), (255, 255, 255), 1)
            
            # Draw label text with better positioning
            cv2.putText(frame, label, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
            
            # Add confidence indicator for recognized faces
            if name not in ["Unknown", "Face Detected", "Processing...", "Face Too Small"] and confidence > 0:
                # Draw a small confidence bar
                bar_width = int((confidence / 100) * w)
                cv2.rectangle(frame, (x, y + h + 2), (x + bar_width, y + h + 8), color, -1)
                cv2.rectangle(frame, (x, y + h + 2), (x + w, y + h + 8), (128, 128, 128), 1)
        
        # Add overall statistics in top-left corner
        if results:
            recognized_count = len([r for r in results if r['name'] not in ["Unknown", "Face Detected", "Processing...", "Face Too Small"]])
            unknown_count = len([r for r in results if r['name'] == "Unknown"])
            total_faces = len(results)
            
            stats_text = f"Faces: {total_faces} | Recognized: {recognized_count} | Unknown: {unknown_count}"
            cv2.putText(frame, stats_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, stats_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        return frame
    
    def toggle_recognition_mode(self, enable_recognition: bool = True):
        """
        Toggle between detection-only and full recognition mode.
        
        Args:
            enable_recognition (bool): True for full recognition, False for detection only
        """
        self.detection_only_mode = not enable_recognition
        logger.info(f"Recognition mode: {'Enabled' if enable_recognition else 'Detection Only'}")

class CameraManager:
    """
    Manages camera capture and real-time face recognition.
    """
    
    def __init__(self, face_recognizer: FaceRecognizer, camera_index: int = 0):
        """
        Initialize CameraManager.
        
        Args:
            face_recognizer (FaceRecognizer): Face recognizer instance
            camera_index (int): Camera index for cv2.VideoCapture
        """
        self.face_recognizer = face_recognizer
        self.camera_index = camera_index
        self.cap = None
        self.is_running = False
        self.current_frame = None
        self.recognition_results = []
        self.frame_lock = threading.Lock()
        
    def start_camera(self) -> bool:
        """
        Start camera capture with balanced settings for accuracy and performance.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                logger.error(f"Could not open camera with index {self.camera_index}")
                return False
            
            # Balanced camera properties for good accuracy and reasonable performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)   # Good resolution for accuracy
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
            self.cap.set(cv2.CAP_PROP_FPS, 20)            # Good FPS for smooth experience
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # Minimize buffer for lower latency
            
            # Use standard format for compatibility
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            
            # Improve image quality
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # Better exposure
            self.cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)      # Balanced brightness
            
            self.is_running = True
            logger.info("Camera started with balanced settings (480x360) for high accuracy")
            return True
            
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            return False
    
    def stop_camera(self):
        """Stop camera capture."""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        logger.info("Camera stopped")
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from camera.
        
        Returns:
            numpy.ndarray: Captured frame or None if capture fails
        """
        if not self.cap or not self.is_running:
            return None
        
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None
    
    def get_frame_with_recognition(self) -> Optional[np.ndarray]:
        """
        Get current frame with recognition results drawn.
        
        Returns:
            numpy.ndarray: Frame with recognition results or None
        """
        with self.frame_lock:
            if self.current_frame is not None:
                return self.face_recognizer.draw_recognition_results(
                    self.current_frame.copy(), 
                    self.recognition_results
                )
        return None
    
    def process_recognition_thread(self):
        """Ultra-fast background thread for processing face recognition."""
        while self.is_running:
            frame = self.capture_frame()
            if frame is not None:
                # No resizing - use frame as-is for maximum speed
                
                # Perform face recognition
                results = self.face_recognizer.recognize_faces_in_frame(frame)
                
                with self.frame_lock:
                    self.current_frame = frame
                    self.recognition_results = results
            
            # Minimal delay for maximum responsiveness
            time.sleep(0.02)  # 50 FPS processing capability
    
    def start_recognition(self):
        """Start background face recognition processing."""
        if self.is_running:
            recognition_thread = threading.Thread(target=self.process_recognition_thread)
            recognition_thread.daemon = True
            recognition_thread.start()
            logger.info("Face recognition processing started")

def main():
    """Example usage of FaceRecognizer and CameraManager."""
    # Initialize face recognizer
    embeddings_path = "data/embeddings/face_embeddings.json"
    recognizer = FaceRecognizer(embeddings_path)
    
    # Initialize camera manager
    camera_manager = CameraManager(recognizer)
    
    if camera_manager.start_camera():
        camera_manager.start_recognition()
        
        try:
            while True:
                frame = camera_manager.get_frame_with_recognition()
                if frame is not None:
                    cv2.imshow('Face Recognition', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            pass
        finally:
            camera_manager.stop_camera()
            cv2.destroyAllWindows()
    
    print("Face recognition demo completed!")

if __name__ == "__main__":
    main()
