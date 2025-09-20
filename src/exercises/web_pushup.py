import cv2
import numpy as np
from .base_web_exercise import BaseWebExercise

class WebPushup(BaseWebExercise):
    def __init__(self, username):
        super().__init__(username, "pushup")
        self.down = False
        
    def process_frame(self, frame):
        """Process frame for pushup detection"""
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
            # Get landmarks
            l_shoulder, l_elbow, l_wrist = lm[11], lm[13], lm[15]
            r_shoulder, r_elbow, r_wrist = lm[12], lm[14], lm[16]
            l_hip, r_hip = lm[23], lm[24]
            l_ankle, r_ankle = lm[27], lm[28]

            # Calculate body alignment
            l_body_angle = self.detector.find_angle(l_shoulder, l_hip, l_ankle)
            r_body_angle = self.detector.find_angle(r_shoulder, r_hip, r_ankle)
            avg_body_angle = (l_body_angle + r_body_angle) / 2

            with self.data_lock:
                # Check if countdown is running
                if self.exercise_data['countdown'] > 0:
                    self.exercise_data['status'] = f"Get ready... {self.exercise_data['countdown']}"
                elif (l_wrist[2] > l_shoulder[2] and r_wrist[2] > r_shoulder[2]) and (avg_body_angle > 150):
                    self.exercise_data['status'] = "Valid Position"
                    self.exercise_data['is_ready'] = True
                    
                    if self.exercise_data['countdown'] == 0:
                        # Calculate elbow angles for rep counting
                        l_elbow_angle = self.detector.find_angle(l_shoulder, l_elbow, l_wrist)
                        r_elbow_angle = self.detector.find_angle(r_shoulder, r_elbow, r_wrist)
                        avg_elbow_angle = (l_elbow_angle + r_elbow_angle) / 2
                        per = np.interp(avg_elbow_angle, (90, 160), (100, 0))
                        
                        if per >= 95 and not self.down:
                            self.down = True
                        if per <= 5 and self.down:
                            self.down = False
                            self.exercise_data['current_set_reps'] += 1
                            self.exercise_data['reps'] += 1
                else:
                    self.exercise_data['status'] = "Invalid Position - Get in plank position"
                    self.exercise_data['is_ready'] = False
            
            # Draw information on frame
            cv2.putText(frame, f'Reps: {self.exercise_data["reps"]}', (30, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 3)
            
            color = (0, 255, 0) if self.exercise_data['is_ready'] else (0, 0, 255)
            cv2.putText(frame, f"Status: {self.exercise_data['status']}", (30, 150), 
                       cv2.FONT_HERSHEY_PLAIN, 2, color, 2)
            
            rep_state = "Down" if self.down else "Up"
            cv2.putText(frame, f"State: {rep_state}", (30, 200), 
                       cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

        return frame
