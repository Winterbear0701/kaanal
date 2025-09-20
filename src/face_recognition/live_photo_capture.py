import cv2
import numpy as np
import os
import json
import time
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import threading
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LivePhotoCapture:
    """
    Live photo capture system with guided instructions for optimal dataset creation.
    """
    
    def __init__(self, camera_index: int = 0):
        """
        Initialize LivePhotoCapture.
        
        Args:
            camera_index (int): Camera index for cv2.VideoCapture
        """
        self.camera_index = camera_index
        self.cap = None
        self.is_running = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        
        # Session management
        self.session_active = False
        self.person_name = ""
        self.save_directory = ""
        self.photos_captured = 0
        self.current_instruction_index = 0
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Photo capture configuration
        self.min_photos_per_person = 15  # Minimum for good recognition
        self.recommended_photos = 20     # Recommended for excellent recognition
        self.max_photos_per_person = 25  # Maximum to prevent overfitting
        
        # Photo capture instructions
        self.photo_instructions = [
            # Straight poses
            {"pose": "straight", "expression": "neutral", "instruction": "Look straight at the camera with a neutral expression", "priority": 1},
            {"pose": "straight", "expression": "smile", "instruction": "Look straight at the camera and smile naturally", "priority": 1},
            {"pose": "straight", "expression": "serious", "instruction": "Look straight at the camera with a serious expression", "priority": 2},
            
            # Left poses
            {"pose": "left", "expression": "neutral", "instruction": "Turn your head slightly to the left, neutral expression", "priority": 1},
            {"pose": "left", "expression": "smile", "instruction": "Turn your head slightly to the left and smile", "priority": 2},
            {"pose": "left", "expression": "serious", "instruction": "Turn your head slightly to the left, serious expression", "priority": 3},
            
            # Right poses
            {"pose": "right", "expression": "neutral", "instruction": "Turn your head slightly to the right, neutral expression", "priority": 1},
            {"pose": "right", "expression": "smile", "instruction": "Turn your head slightly to the right and smile", "priority": 2},
            {"pose": "right", "expression": "serious", "instruction": "Turn your head slightly to the right, serious expression", "priority": 3},
            
            # Up poses
            {"pose": "up", "expression": "neutral", "instruction": "Tilt your head slightly up, look at the camera", "priority": 2},
            {"pose": "up", "expression": "smile", "instruction": "Tilt your head slightly up and smile", "priority": 3},
            
            # Down poses
            {"pose": "down", "expression": "neutral", "instruction": "Tilt your head slightly down, eyes looking at camera", "priority": 2},
            {"pose": "down", "expression": "smile", "instruction": "Tilt your head slightly down and smile at camera", "priority": 3},
            
            # Additional expressions for variety
            {"pose": "straight", "expression": "surprise", "instruction": "Look straight with a surprised expression", "priority": 3},
            {"pose": "straight", "expression": "focused", "instruction": "Look straight with a focused, concentrated look", "priority": 3},
            
            # Different lighting conditions
            {"pose": "straight", "expression": "neutral", "instruction": "Move closer to a light source, look straight", "priority": 2},
            {"pose": "straight", "expression": "smile", "instruction": "Move to different lighting, look straight and smile", "priority": 2},
            
            # Glasses variations (if applicable)
            {"pose": "straight", "expression": "neutral", "instruction": "If you wear glasses, adjust them and look straight", "priority": 2},
            {"pose": "left", "expression": "neutral", "instruction": "With glasses, turn slightly left", "priority": 3},
            {"pose": "right", "expression": "neutral", "instruction": "With glasses, turn slightly right", "priority": 3},
            
            # Distance variations
            {"pose": "straight", "expression": "neutral", "instruction": "Move slightly closer to camera, look straight", "priority": 2},
            {"pose": "straight", "expression": "smile", "instruction": "Move slightly further from camera, smile", "priority": 2},
            
            # Additional angles for robustness
            {"pose": "left_up", "expression": "neutral", "instruction": "Turn left and tilt up slightly", "priority": 3},
            {"pose": "right_up", "expression": "neutral", "instruction": "Turn right and tilt up slightly", "priority": 3},
            {"pose": "left_down", "expression": "neutral", "instruction": "Turn left and tilt down slightly", "priority": 3},
            {"pose": "right_down", "expression": "neutral", "instruction": "Turn right and tilt down slightly", "priority": 3}
        ]
        
        # Sort instructions by priority (1 = most important, 3 = least important)
        self.photo_instructions.sort(key=lambda x: x['priority'])
        
        # Quality thresholds
        self.min_face_size = (80, 80)  # Minimum face size in pixels
        self.max_face_size = (400, 400)  # Maximum face size in pixels
        self.min_brightness = 50   # Minimum average brightness
        self.max_brightness = 200  # Maximum average brightness
        self.min_sharpness = 100   # Minimum Laplacian variance for sharpness
    
    def start_camera(self) -> bool:
        """
        Start camera capture.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                logger.error(f"Could not open camera with index {self.camera_index}")
                return False
            
            # Set camera properties for better quality
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Reduce auto exposure
            
            self.is_running = True
            
            # Start frame capture thread
            self.frame_thread = threading.Thread(target=self._capture_frames, daemon=True)
            self.frame_thread.start()
            
            logger.info("Camera started successfully for photo capture")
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
            
    def _capture_frames(self):
        """Background thread to continuously capture frames."""
        while self.is_running and self.cap:
            ret, frame = self.cap.read()
            if ret:
                with self.frame_lock:
                    self.current_frame = frame
            else:
                logger.warning("Failed to read frame from camera")
                break
            
    def start_session(self, person_name: str, base_directory: str) -> bool:
        """Start a photo capture session."""
        try:
            self.person_name = person_name
            self.save_directory = os.path.join(base_directory, person_name)
            os.makedirs(self.save_directory, exist_ok=True)
            
            success = self.start_camera()
            if success:
                self.session_active = True
                self.photos_captured = 0
                self.current_instruction_index = 0
                logger.info(f"Started capture session for {person_name}")
            return success
        except Exception as e:
            logger.error(f"Error starting session: {e}")
            return False
            
    def end_session(self):
        """End the current capture session."""
        self.session_active = False
        self.stop_camera()
        logger.info(f"Ended capture session for {self.person_name}")
        
    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get the current camera frame."""
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
            
    def get_current_instruction(self) -> Dict:
        """Get the current capture instruction."""
        instruction = self.get_capture_instructions(self.photos_captured + 1)
        instruction['photo_number'] = self.photos_captured + 1
        
        if self.photos_captured < self.min_photos_per_person:
            instruction['status'] = 'required'
            instruction['status_message'] = f'Photo {self.photos_captured + 1} of {self.min_photos_per_person} required'
        elif self.photos_captured < self.recommended_photos:
            instruction['status'] = 'recommended'
            instruction['status_message'] = f'Photo {self.photos_captured + 1} of {self.recommended_photos} recommended'
        else:
            instruction['status'] = 'bonus'
            instruction['status_message'] = f'Bonus photo {self.photos_captured + 1} of {self.max_photos_per_person}'
            
        return instruction
        
    def assess_current_quality(self) -> Dict:
        """Assess the current frame quality."""
        frame = self.get_current_frame()
        if frame is not None:
            return self.detect_face_quality(frame)
        return {
            'overall_quality': 'poor',
            'brightness': 0,
            'sharpness': 0,
            'face_size': 0,
            'recommendations': ['No camera feed available']
        }
        
    def capture_photo(self) -> Optional[Dict]:
        """Capture a photo in the current session."""
        if not self.session_active:
            return None
            
        frame = self.get_current_frame()
        if frame is None:
            return None
            
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.person_name}_{self.photos_captured + 1:03d}_{timestamp}.jpg"
        save_path = os.path.join(self.save_directory, filename)
        
        # Get current instruction
        instruction = self.get_current_instruction()
        
        # Capture photo
        success, photo_info = self.capture_photo_to_file(save_path, instruction)
        
        if success:
            self.photos_captured += 1
            photo_info['photo_number'] = self.photos_captured
            photo_info['instruction'] = instruction
            photo_info['image_path'] = save_path
            return photo_info
            
        return None
        logger.info("Camera stopped")
    
    def detect_face_quality(self, frame: np.ndarray) -> Dict:
        """
        Analyze face quality in the frame.
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            dict: Quality analysis results
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=self.min_face_size
        )
        
        quality_info = {
            'face_detected': False,
            'face_count': len(faces),
            'face_size_ok': False,
            'brightness_ok': False,
            'sharpness_ok': False,
            'overall_quality': 'poor',
            'recommendations': [],
            'face_bbox': None
        }
        
        if len(faces) == 0:
            quality_info['recommendations'].append("No face detected. Please position yourself in front of the camera.")
            return quality_info
        
        if len(faces) > 1:
            quality_info['recommendations'].append("Multiple faces detected. Please ensure only one person is visible.")
            return quality_info
        
        # Analyze the single detected face
        x, y, w, h = faces[0]
        quality_info['face_detected'] = True
        quality_info['face_bbox'] = (int(x), int(y), int(w), int(h))
        
        # Check face size
        if w >= self.min_face_size[0] and h >= self.min_face_size[1] and w <= self.max_face_size[0] and h <= self.max_face_size[1]:
            quality_info['face_size_ok'] = True
        else:
            if w < self.min_face_size[0] or h < self.min_face_size[1]:
                quality_info['recommendations'].append("Move closer to the camera for a larger face.")
            else:
                quality_info['recommendations'].append("Move back from the camera for optimal face size.")
        
        # Check brightness
        face_region = gray[y:y+h, x:x+w]
        avg_brightness = float(np.mean(face_region))
        quality_info['brightness'] = avg_brightness
        if self.min_brightness <= avg_brightness <= self.max_brightness:
            quality_info['brightness_ok'] = True
        else:
            if avg_brightness < self.min_brightness:
                quality_info['recommendations'].append("Lighting is too dark. Move to a brighter area.")
            else:
                quality_info['recommendations'].append("Lighting is too bright. Reduce harsh lighting.")
        
        # Check sharpness (using Laplacian variance)
        laplacian_var = float(cv2.Laplacian(face_region, cv2.CV_64F).var())
        quality_info['sharpness'] = laplacian_var
        if laplacian_var >= self.min_sharpness:
            quality_info['sharpness_ok'] = True
        else:
            quality_info['recommendations'].append("Image is blurry. Hold still and ensure good focus.")
        
        # Add face size info
        quality_info['face_size'] = int(w * h)
        
        # Determine overall quality
        if quality_info['face_size_ok'] and quality_info['brightness_ok'] and quality_info['sharpness_ok']:
            quality_info['overall_quality'] = 'excellent'
        elif (quality_info['face_size_ok'] and quality_info['brightness_ok']) or (quality_info['face_size_ok'] and quality_info['sharpness_ok']):
            quality_info['overall_quality'] = 'good'
        elif quality_info['face_size_ok'] or quality_info['brightness_ok'] or quality_info['sharpness_ok']:
            quality_info['overall_quality'] = 'fair'
        else:
            quality_info['overall_quality'] = 'poor'
        
        return quality_info
    
    def capture_photo_to_file(self, save_path: str, instruction_info: Dict = None) -> Tuple[bool, Dict]:
        """
        Capture a photo with quality validation.
        
        Args:
            save_path (str): Path to save the captured photo
            instruction_info (dict): Current instruction information
            
        Returns:
            tuple: (success, quality_info)
        """
        frame = self.get_current_frame()
        if frame is None:
            return False, {'error': 'Failed to capture frame'}
        
        # Analyze quality
        quality_info = self.detect_face_quality(frame)
        
        # Only save if quality is good enough
        if quality_info['overall_quality'] in ['good', 'excellent']:
            try:
                # Create directory if it doesn't exist
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                
                # Save the photo
                cv2.imwrite(save_path, frame)
                
                # Add metadata
                quality_info['saved'] = True
                quality_info['file_path'] = save_path
                quality_info['timestamp'] = datetime.now().isoformat()
                if instruction_info:
                    quality_info['instruction'] = instruction_info
                
                logger.info(f"Photo captured successfully: {save_path}")
                return True, quality_info
            except Exception as e:
                logger.error(f"Error saving photo: {e}")
                return False, {'error': f'Failed to save photo: {str(e)}'}
        else:
            quality_info['saved'] = False
            return False, quality_info
    
    def get_capture_instructions(self, photo_count: int) -> Dict:
        """
        Get the next instruction based on current photo count.
        
        Args:
            photo_count (int): Current number of photos captured
            
        Returns:
            dict: Instruction information
        """
        if photo_count >= len(self.photo_instructions):
            # If we've gone through all instructions, cycle through priority 1 again
            priority_1_instructions = [inst for inst in self.photo_instructions if inst['priority'] == 1]
            instruction_index = (photo_count - len(self.photo_instructions)) % len(priority_1_instructions)
            instruction = priority_1_instructions[instruction_index].copy()
            instruction['is_bonus'] = True
        else:
            instruction = self.photo_instructions[photo_count].copy()
            instruction['is_bonus'] = False
        
        # Add progress information
        instruction['photo_number'] = photo_count + 1
        instruction['total_minimum'] = self.min_photos_per_person
        instruction['total_recommended'] = self.recommended_photos
        instruction['progress_percentage'] = min(100, (photo_count / self.recommended_photos) * 100)
        
        # Add completion status
        if photo_count < self.min_photos_per_person:
            instruction['status'] = 'required'
            instruction['status_message'] = f"Required photo {photo_count + 1} of {self.min_photos_per_person}"
        elif photo_count < self.recommended_photos:
            instruction['status'] = 'recommended'
            instruction['status_message'] = f"Recommended photo {photo_count + 1} of {self.recommended_photos}"
        else:
            instruction['status'] = 'bonus'
            instruction['status_message'] = f"Bonus photo {photo_count + 1} (Optional for extra accuracy)"
        
        return instruction
    
    def get_frame_with_overlay(self, frame: np.ndarray, quality_info: Dict, instruction: Dict) -> np.ndarray:
        """
        Add quality overlay and instruction information to frame.
        
        Args:
            frame (numpy.ndarray): Input frame
            quality_info (dict): Quality analysis results
            instruction (dict): Current instruction
            
        Returns:
            numpy.ndarray: Frame with overlay
        """
        overlay_frame = frame.copy()
        
        # Draw face detection box
        if quality_info.get('face_bbox'):
            x, y, w, h = quality_info['face_bbox']
            
            # Color based on quality
            if quality_info['overall_quality'] == 'excellent':
                color = (0, 255, 0)  # Green
            elif quality_info['overall_quality'] == 'good':
                color = (0, 255, 255)  # Yellow
            elif quality_info['overall_quality'] == 'fair':
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 0, 255)  # Red
            
            # Draw face rectangle
            cv2.rectangle(overlay_frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw quality indicator
            quality_text = f"Quality: {quality_info['overall_quality'].upper()}"
            cv2.putText(overlay_frame, quality_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Add instruction text overlay
        instruction_text = instruction.get('instruction', '')
        status_text = instruction.get('status_message', '')
        
        # Create semi-transparent overlay for text
        overlay = overlay_frame.copy()
        cv2.rectangle(overlay, (10, 10), (overlay_frame.shape[1] - 10, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, overlay_frame, 0.3, 0, overlay_frame)
        
        # Add instruction text
        cv2.putText(overlay_frame, "INSTRUCTION:", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(overlay_frame, instruction_text, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(overlay_frame, status_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Add progress bar
        progress = instruction.get('progress_percentage', 0)
        bar_width = 300
        bar_height = 10
        bar_x = 20
        bar_y = 95
        
        # Progress bar background
        cv2.rectangle(overlay_frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Progress bar fill
        fill_width = int((progress / 100) * bar_width)
        if progress < 75:
            bar_color = (0, 165, 255)  # Orange
        else:
            bar_color = (0, 255, 0)  # Green
        
        cv2.rectangle(overlay_frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), bar_color, -1)
        
        # Progress text
        progress_text = f"{progress:.0f}% Complete"
        cv2.putText(overlay_frame, progress_text, (bar_x + bar_width + 10, bar_y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Add quality recommendations
        if quality_info.get('recommendations'):
            y_offset = 140
            cv2.putText(overlay_frame, "TIPS:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)
            for i, recommendation in enumerate(quality_info['recommendations'][:3]):  # Show max 3 tips
                cv2.putText(overlay_frame, f"• {recommendation}", (20, y_offset + 20 + i * 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return overlay_frame
    
    def save_capture_session_info(self, person_name: str, photos_captured: List[Dict], save_dir: str):
        """
        Save session information and metadata.
        
        Args:
            person_name (str): Name of the person
            photos_captured (list): List of captured photo information
            save_dir (str): Directory where photos are saved
        """
        session_info = {
            'person_name': person_name,
            'session_timestamp': datetime.now().isoformat(),
            'total_photos': len(photos_captured),
            'photos': photos_captured,
            'quality_summary': {
                'excellent': len([p for p in photos_captured if p.get('overall_quality') == 'excellent']),
                'good': len([p for p in photos_captured if p.get('overall_quality') == 'good']),
                'fair': len([p for p in photos_captured if p.get('overall_quality') == 'fair']),
                'poor': len([p for p in photos_captured if p.get('overall_quality') == 'poor'])
            },
            'recommendations': self.get_dataset_recommendations(len(photos_captured))
        }
        
        # Save session info
        session_file = os.path.join(save_dir, f"{person_name}_capture_session.json")
        try:
            with open(session_file, 'w') as f:
                json.dump(session_info, f, indent=2)
            logger.info(f"Capture session info saved: {session_file}")
        except Exception as e:
            logger.error(f"Error saving session info: {e}")
    
    def get_dataset_recommendations(self, photo_count: int) -> List[str]:
        """
        Get recommendations based on photo count.
        
        Args:
            photo_count (int): Number of photos captured
            
        Returns:
            list: List of recommendations
        """
        recommendations = []
        
        if photo_count < self.min_photos_per_person:
            recommendations.append(f"Need at least {self.min_photos_per_person - photo_count} more photos for basic recognition")
        elif photo_count < self.recommended_photos:
            recommendations.append(f"Capture {self.recommended_photos - photo_count} more photos for optimal recognition")
        else:
            recommendations.append("Excellent! You have enough photos for high-quality recognition")
        
        if photo_count >= self.min_photos_per_person:
            recommendations.append("Dataset ready for training")
        
        if photo_count >= self.recommended_photos:
            recommendations.append("Premium dataset achieved - excellent recognition accuracy expected")
        
        return recommendations

def main():
    """Example usage of LivePhotoCapture."""
    capture = LivePhotoCapture()
    
    if capture.start_camera():
        person_name = "test_person"
        save_dir = f"data/images/{person_name}"
        os.makedirs(save_dir, exist_ok=True)
        
        photo_count = 0
        photos_captured = []
        
        try:
            while photo_count < capture.recommended_photos:
                frame = capture.capture_frame()
                if frame is not None:
                    instruction = capture.get_capture_instructions(photo_count)
                    quality_info = capture.detect_face_quality(frame)
                    
                    # Add overlay
                    display_frame = capture.get_frame_with_overlay(frame, quality_info, instruction)
                    
                    cv2.imshow('Live Photo Capture', display_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(' '):  # Spacebar to capture
                        save_path = os.path.join(save_dir, f"{person_name}_{photo_count + 1:03d}.jpg")
                        success, capture_info = capture.capture_photo_to_file(save_path, instruction)
                        
                        if success:
                            photos_captured.append(capture_info)
                            photo_count += 1
                            print(f"Photo {photo_count} captured successfully!")
                        else:
                            print(f"Photo capture failed: {capture_info.get('recommendations', ['Unknown error'])}")
                    
                    elif key == ord('q'):  # Q to quit
                        break
                        
        except KeyboardInterrupt:
            pass
        finally:
            capture.stop_camera()
            cv2.destroyAllWindows()
            
            # Save session info
            capture.save_capture_session_info(person_name, photos_captured, save_dir)
    
    print("Live photo capture demo completed!")

if __name__ == "__main__":
    main()
