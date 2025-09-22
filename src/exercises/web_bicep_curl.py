import cv2
import numpy as np
from .base_web_exercise import BaseWebExercise

class WebBicepCurl(BaseWebExercise):
    def __init__(self, username):
        super().__init__(username, "bicep_curl")
        self.dir_right = 0
        self.dir_left = 0
        self.count_right = 0
        self.count_left = 0
        self.smoothed_r_angle = None
        self.smoothed_l_angle = None
        self.SMOOTHING_ALPHA = 0.2
        
    def process_frame(self, frame):
        """Process frame for bicep curl detection"""
        # First do face recognition
        if self.face_recognizer:
            try:
                self.face_results = self.face_recognizer.recognize_faces_in_frame(frame)
                
                # Use professional drawing if available, otherwise use basic drawing
                if hasattr(self.face_recognizer, 'draw_professional_results'):
                    frame = self.face_recognizer.draw_professional_results(frame, self.face_results)
                elif hasattr(self.face_recognizer, 'draw_recognition_results'):
                    frame = self.face_recognizer.draw_recognition_results(frame, self.face_results)
                
                # Update face recognition status with enhanced information
                with self.data_lock:
                    if self.face_results:
                        recognized_faces = [r for r in self.face_results if r['name'] == self.username]
                        if recognized_faces:
                            best_match = max(recognized_faces, key=lambda x: x.get('confidence', 0))
                            confidence = best_match.get('confidence', 0)
                            quality = best_match.get('quality', 0)
                            self.exercise_data['face_recognition_status'] = f'✅ {self.username} verified ({confidence:.1f}% conf, {quality:.2f} qual)'
                        else:
                            unknown_faces = [r for r in self.face_results if r['name'] == 'Unknown']
                            if unknown_faces:
                                self.exercise_data['face_recognition_status'] = '⚠ Unknown person detected'
                            else:
                                self.exercise_data['face_recognition_status'] = 'Face detected'
                    else:
                        self.exercise_data['face_recognition_status'] = 'No face detected'
            except Exception as e:
                print(f"❌ Face recognition error: {e}")
                self.exercise_data['face_recognition_status'] = 'Face recognition error'
        
        # Then do pose detection
        frame = self.detector.find_pose(frame, draw=True)
        lm = self.detector.get_landmark_positions(frame)

        if lm:
            with self.data_lock:
                # Check if countdown is running
                if self.exercise_data['countdown'] > 0:
                    self.exercise_data['status'] = f"Get ready... {self.exercise_data['countdown']}"
                else:
                    self.exercise_data['is_ready'] = True
                    self.exercise_data['status'] = "Curling"
                    
                    if self.exercise_data['countdown'] == 0:
                        # RIGHT ARM LOGIC
                        r_shoulder, r_elbow, r_wrist = lm[12], lm[14], lm[16]
                        if r_elbow[2] > r_shoulder[2]:
                            raw_r_angle = self.detector.find_angle(r_shoulder, r_elbow, r_wrist, frame, draw=False)
                            
                            if self.smoothed_r_angle is None:
                                self.smoothed_r_angle = raw_r_angle
                            else:
                                self.smoothed_r_angle = (self.SMOOTHING_ALPHA * raw_r_angle) + ((1 - self.SMOOTHING_ALPHA) * self.smoothed_r_angle)

                            r_per = np.interp(self.smoothed_r_angle, (30, 160), (100, 0))
                            
                            if r_per >= 95 and self.dir_right == 0:
                                self.count_right += 1
                                self.dir_right = 1
                            if r_per <= 5 and self.dir_right == 1:
                                self.dir_right = 0

                        # LEFT ARM LOGIC
                        l_shoulder, l_elbow, l_wrist = lm[11], lm[13], lm[15]
                        if l_elbow[2] > l_shoulder[2]:
                            raw_l_angle = self.detector.find_angle(l_shoulder, l_elbow, l_wrist, frame, draw=False)
                            
                            if self.smoothed_l_angle is None:
                                self.smoothed_l_angle = raw_l_angle
                            else:
                                self.smoothed_l_angle = (self.SMOOTHING_ALPHA * raw_l_angle) + ((1 - self.SMOOTHING_ALPHA) * self.smoothed_l_angle)
                            
                            l_per = np.interp(self.smoothed_l_angle, (30, 160), (100, 0))
                            
                            if l_per >= 95 and self.dir_left == 0:
                                self.count_left += 1
                                self.dir_left = 1
                            if l_per <= 5 and self.dir_left == 1:
                                self.dir_left = 0
                        
                        # Update total reps - FIXED: now shows combined total
                        total_reps = self.count_left + self.count_right
                        self.exercise_data['reps'] = total_reps
                        self.exercise_data['current_set_reps'] = total_reps
            
            # Draw information on frame
            cv2.putText(frame, f'Left Reps: {self.count_left}', (30, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(frame, f'Right Reps: {self.count_right}', (30, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f'Total: {self.count_left + self.count_right}', (30, 160), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return frame
    
    def save_set_data(self, reps=None, score=None):
        """Override to save bicep curl data with both arms"""
        super().save_set_data(reps, score, self.count_left, self.count_right)
        
        # Reset individual counters after saving
        self.count_left = 0
        self.count_right = 0
        
        with self.data_lock:
            self.exercise_data['reps'] = 0
            self.exercise_data['current_set_reps'] = 0
