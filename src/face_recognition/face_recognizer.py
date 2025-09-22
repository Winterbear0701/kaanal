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
logging.basicConfig(level=logging.INFO)  # Back to INFO level
logger = logging.getLogger(__name__)

class FaceRecognizer:
    """
    Face detection and recognition module.
    Handles real-time face detection, embedding generation, and recognition.
    """
    
    def __init__(self, embeddings_file_path: str, model_name: str = "Facenet512", threshold: float = 0.4):
        """
        Initialize FaceRecognizer with high-accuracy settings.
        
        Args:
            embeddings_file_path (str): Path to JSON file containing face embeddings
            model_name (str): DeepFace model name for embedding generation
            threshold (float): Distance threshold for face recognition (lower = stricter)
        """
        self.embeddings_file_path = embeddings_file_path
        self.model_name = model_name
        self.threshold = threshold  # Lowered threshold for better recognition
        self.known_embeddings = {}
        self.load_embeddings()
        # Use more accurate face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Reduced frame skipping for more frequent recognition
        self.frame_skip_count = 0
        self.skip_frames = 1  # Process every 2nd frame for better real-time detection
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
            
            # Convert embeddings data structure to numpy arrays
            self.known_embeddings = {}
            
            for username, user_data in embeddings_data.items():
                if isinstance(user_data, dict) and 'embeddings' in user_data:
                    # New format with multiple embeddings per user
                    embeddings_list = user_data['embeddings']
                    if embeddings_list:
                        # Use average of all embeddings for this user
                        embeddings_array = np.array(embeddings_list)
                        avg_embedding = np.mean(embeddings_array, axis=0)
                        self.known_embeddings[username] = avg_embedding
                elif isinstance(user_data, list):
                    # Direct list format
                    self.known_embeddings[username] = np.array(user_data)
            
            logger.info(f"Loaded embeddings for {len(self.known_embeddings)} people: {list(self.known_embeddings.keys())}")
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
        
        # Ensure face_embedding is 1D
        if len(face_embedding.shape) > 1:
            face_embedding = face_embedding.flatten()
        
        for person_name, known_embedding in self.known_embeddings.items():
            if person_name in matched_people:
                continue
            
            # Ensure known_embedding is 1D
            if len(known_embedding.shape) > 1:
                known_embedding = known_embedding.flatten()
            
            try:
                # Use cosine distance for better accuracy with Facenet512
                if self.model_name == "Facenet512":
                    # Normalize embeddings for cosine similarity
                    face_norm = face_embedding / np.linalg.norm(face_embedding)
                    known_norm = known_embedding / np.linalg.norm(known_embedding)
                    distance = 1 - np.dot(face_norm, known_norm)
                else:
                    # Use euclidean distance for other models
                    distance = np.linalg.norm(face_embedding - known_embedding)
                
                if distance < self.threshold and distance < best_distance:
                    best_match = person_name
                    best_distance = distance
                    
            except Exception as e:
                logger.debug(f"Error comparing embeddings for {person_name}: {e}")
                continue
        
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
        return faces.tolist() if len(faces) > 0 else []
    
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
        
        # Debug logging
        if len(faces) > 0:
            logger.debug(f"Detected {len(faces)} faces")
        
        # If no known embeddings, just do detection
        if not self.known_embeddings or self.detection_only_mode:
            logger.warning(f"No known embeddings loaded or detection-only mode. Known users: {list(self.known_embeddings.keys())}")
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
                logger.info(f"Generated embedding for face of size {w}x{h}")
                # Find best match
                person_name, distance = self.find_best_match(face_embedding, matched_people)
                
                if person_name:
                    matched_people.add(person_name)
                    # Improved confidence calculation for Facenet512
                    if self.model_name == "Facenet512":
                        confidence = max(0, 100 * (1 - distance / 1.0))  # Scale for cosine distance
                    else:
                        confidence = max(0, 100 - (distance * 50))  # Scale for other models
                    
                    logger.info(f"Matched face to {person_name} with distance {distance:.4f} and confidence {confidence:.1f}%")
                    
                    # Ensure minimum confidence for positive identification
                    if confidence < 50:  # Lowered minimum confidence
                        person_name = "Unknown"
                        confidence = 0
                else:
                    person_name = "Unknown"
                    confidence = 0
                    logger.info(f"No match found for face, closest distance was {distance:.4f}")
                
                results.append({
                    'name': person_name,
                    'confidence': round(confidence, 1),
                    'distance': distance if person_name != "Unknown" else float('inf'),
                    'bbox': (x, y, w, h)
                })
            else:
                logger.warning("Failed to generate embedding for detected face")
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
                label = "Unknown Person"
                text_color = (255, 255, 255)  # White text
                thickness = 3
            elif name == "Face Detected" or name == "Processing...":
                color = (0, 255, 255)  # Yellow for detection only
                label = "Detecting..."
                text_color = (0, 0, 0)  # Black text
                thickness = 2
            else:
                color = (0, 255, 0)  # Green for recognized faces
                label = f"{name} ({confidence:.1f}%)"
                text_color = (255, 255, 255)  # White text
                thickness = 4  # Thicker for recognized faces
            
            # Draw bounding box with thicker lines for better visibility
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
            
            # Draw label background with some transparency effect
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            label_bg_height = label_size[1] + 25
            
            # Create a larger background rectangle for better visibility
            bg_x1 = max(0, x - 5)
            bg_y1 = max(0, y - label_bg_height - 5)
            bg_x2 = min(frame.shape[1], x + label_size[0] + 15)
            bg_y2 = y + 5
            
            # Draw filled background
            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
            
            # Add a black border around the label background
            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), 2)
            
            # Draw label text with better positioning
            text_x = x + 5
            text_y = y - 10
            cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
            
            # Add confidence indicator for recognized faces
            if name not in ["Unknown", "Face Detected", "Processing...", "Face Too Small"] and confidence > 0:
                # Draw a confidence bar below the face
                bar_y = y + h + 5
                bar_width = int((confidence / 100) * w)
                cv2.rectangle(frame, (x, bar_y), (x + bar_width, bar_y + 8), color, -1)
                cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + 8), (128, 128, 128), 1)
                
                # Add confidence text
                conf_text = f"Confidence: {confidence:.1f}%"
                cv2.putText(frame, conf_text, (x, bar_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    def toggle_recognition_mode(self, enable_recognition: bool = True):
        """
        Toggle between detection-only and full recognition mode.
        
        Args:
            enable_recognition (bool): True for full recognition, False for detection only
        """
        self.detection_only_mode = not enable_recognition
        logger.info(f"Recognition mode: {'Enabled' if enable_recognition else 'Detection Only'}")
