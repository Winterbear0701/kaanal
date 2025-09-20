import cv2
import numpy as np
from .base_web_exercise import BaseWebExercise

class WebPullup(BaseWebExercise):
    def __init__(self, username):
        super().__init__(username, "pullup")
        self.down = False
        
    def process_frame(self, frame):
        """Process frame for pullup detection"""
        # First do face recognition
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
                    self.exercise_data['status'] = "Pull-ups ready"
                    
                    if self.exercise_data['countdown'] == 0:
                        # Get landmarks for pullup detection
                        l_shoulder, l_elbow, l_wrist = lm[11], lm[13], lm[15]
                        r_shoulder, r_elbow, r_wrist = lm[12], lm[14], lm[16]
                        
                        # Calculate average elbow angle
                        l_elbow_angle = self.detector.find_angle(l_shoulder, l_elbow, l_wrist)
                        r_elbow_angle = self.detector.find_angle(r_shoulder, r_elbow, r_wrist)
                        avg_elbow_angle = (l_elbow_angle + r_elbow_angle) / 2
                        
                        # Pullup detection logic (opposite of pushup)
                        per = np.interp(avg_elbow_angle, (40, 160), (100, 0))
                        
                        if per >= 95 and not self.down:
                            self.down = True
                        if per <= 15 and self.down:
                            self.down = False
                            self.exercise_data['current_set_reps'] += 1
                            self.exercise_data['reps'] += 1
            
            # Draw information on frame
            cv2.putText(frame, f'Pull-ups: {self.exercise_data["reps"]}', (30, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 3)
            
            color = (0, 255, 0) if self.exercise_data['is_ready'] else (0, 0, 255)
            cv2.putText(frame, f"Status: {self.exercise_data['status']}", (30, 150), 
                       cv2.FONT_HERSHEY_PLAIN, 2, color, 2)
            
            rep_state = "Up" if self.down else "Down"
            cv2.putText(frame, f"State: {rep_state}", (30, 200), 
                       cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

        return frame
