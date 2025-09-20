import cv2
import os
import numpy as np
import threading
import time
from ..exercises.base_web_exercise import BaseWebExercise

class WebDatasetCollector(BaseWebExercise):
    def __init__(self, username, db_logger=None):
        # Initialize as a base exercise but with no pose detection
        super().__init__(username, "dataset_collection")
        self.images_captured = 0
        self.target_images = 25  # 20-30 images as requested
        self.capture_delay = 1.0  # 1 second between captures
        self.last_capture_time = 0
        self.collecting = False
        self.db_logger = db_logger
        
        # Create user directory
        self.user_dir = f"data/images/{username}"
        os.makedirs(self.user_dir, exist_ok=True)
        
        # Override exercise data for dataset collection
        with self.data_lock:
            self.exercise_data.update({
                'images_captured': 0,
                'target_images': self.target_images,
                'collection_status': 'ready',
                'progress_percentage': 0
            })
    
    def process_frame(self, frame):
        """Process frame for dataset collection"""
        current_time = time.time()
        
        with self.data_lock:
            if self.collecting and (current_time - self.last_capture_time) >= self.capture_delay:
                if self.images_captured < self.target_images:
                    # Automatically capture image
                    success = self._save_image(frame)
                    if success:
                        self.images_captured += 1
                        self.last_capture_time = current_time
                        
                        # Update exercise data
                        self.exercise_data['images_captured'] = self.images_captured
                        self.exercise_data['progress_percentage'] = int((self.images_captured / self.target_images) * 100)
                        
                        if self.images_captured >= self.target_images:
                            self.exercise_data['collection_status'] = 'completed'
                            self.collecting = False
        
        # Draw collection info on frame
        info_text = f"Images: {self.images_captured}/{self.target_images}"
        cv2.putText(frame, info_text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        status_text = f"Status: {self.exercise_data['collection_status']}"
        cv2.putText(frame, status_text, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        if self.collecting:
            progress_text = f"Progress: {self.exercise_data['progress_percentage']}%"
            cv2.putText(frame, progress_text, (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            # Show countdown for next capture
            time_since_last = current_time - self.last_capture_time
            next_capture_in = max(0, self.capture_delay - time_since_last)
            if next_capture_in > 0 and self.images_captured < self.target_images:
                countdown_text = f"Next capture in: {next_capture_in:.1f}s"
                cv2.putText(frame, countdown_text, (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        
        return frame
    
    def start_collection(self):
        """Start automatic image collection"""
        with self.data_lock:
            self.collecting = True
            self.exercise_data['collection_status'] = 'collecting'
            self.last_capture_time = time.time()
        return True, "Dataset collection started"
    
    def stop_collection(self):
        """Stop image collection"""
        with self.data_lock:
            self.collecting = False
            self.exercise_data['collection_status'] = 'stopped'
        return True, "Dataset collection stopped"
    
    def _save_image(self, frame):
        """Save captured image"""
        try:
            filename = f"{self.username}_{self.images_captured + 1:03d}_{int(time.time())}.jpg"
            filepath = os.path.join(self.user_dir, filename)
            cv2.imwrite(filepath, frame)
            return True
        except Exception as e:
            print(f"Error saving image: {e}")
            return False
    
    def generate_embeddings(self):
        """Generate face embeddings from collected images"""
        try:
            from .face_recognizer import FaceRecognizer
            
            # Set up embeddings file path
            embeddings_file_path = "data/embeddings/face_embeddings.json"
            os.makedirs("data/embeddings", exist_ok=True)
            
            face_recognizer = FaceRecognizer(embeddings_file_path)
            
            # Get all images for this user
            image_files = [f for f in os.listdir(self.user_dir) if f.endswith('.jpg')]
            
            if len(image_files) < 5:  # Minimum 5 images for good embeddings
                return False, "Not enough images collected for reliable face recognition"
            
            embeddings = []
            successful_images = 0
            
            for image_file in image_files:
                image_path = os.path.join(self.user_dir, image_file)
                image = cv2.imread(image_path)
                
                if image is not None:
                    embedding = face_recognizer.generate_embedding(image)
                    if embedding is not None:
                        embeddings.append(embedding.tolist())
                        successful_images += 1
            
            if len(embeddings) < 3:  # Minimum 3 successful embeddings
                return False, "Failed to generate enough face embeddings"
            
            # Save embeddings to JSON
            embeddings_data = {
                self.username: {
                    "embeddings": embeddings,
                    "count": len(embeddings),
                    "created_at": time.time()
                }
            }
            
            # Load existing embeddings if they exist
            import json
            embeddings_file = "data/embeddings/face_embeddings.json"
            existing_data = {}
            
            if os.path.exists(embeddings_file):
                try:
                    with open(embeddings_file, 'r') as f:
                        existing_data = json.load(f)
                except:
                    pass
            
            # Update with new user data
            existing_data.update(embeddings_data)
            
            # Save updated embeddings
            os.makedirs("data/embeddings", exist_ok=True)
            with open(embeddings_file, 'w') as f:
                json.dump(existing_data, f, indent=2)
            
            # Update user's face data status in database
            if hasattr(self, 'db_logger') and self.db_logger:
                self.db_logger.update_face_data_status(self.username, True)
            
            return True, f"Successfully generated {len(embeddings)} face embeddings from {successful_images} images"
            
        except Exception as e:
            return False, f"Error generating embeddings: {str(e)}"
    
    def get_collection_status(self):
        """Get current collection status"""
        with self.data_lock:
            return {
                'images_captured': self.exercise_data['images_captured'],
                'target_images': self.exercise_data['target_images'],
                'progress_percentage': self.exercise_data['progress_percentage'],
                'status': self.exercise_data['collection_status'],
                'collecting': self.collecting
            }
