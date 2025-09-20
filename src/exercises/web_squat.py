import cv2
import time  
import numpy as np
from .base_web_exercise import BaseWebExercise

class WebSquat(BaseWebExercise):
    def __init__(self, username):
        super().__init__(username, "squat")
        self.down = False
        self.ready_timer_start = None
        self.READY_HOLD_TIME_SECONDS = 1.5
        self.min_knee_angle_in_rep = 180
        
    def process_frame(self, frame):
        """Process frame for squat detection"""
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
            l_shoulder, l_hip, l_knee, l_ankle = lm[11], lm[23], lm[25], lm[27]
            r_shoulder, r_hip, r_knee, r_ankle = lm[12], lm[24], lm[26], lm[28]
            
            l_knee_angle = self.detector.find_angle(l_hip, l_knee, l_ankle)
            r_knee_angle = self.detector.find_angle(r_hip, r_knee, r_ankle)
            avg_knee_angle = (l_knee_angle + r_knee_angle) / 2
            
            l_hip_angle = self.detector.find_angle(l_shoulder, l_hip, l_knee)
            r_hip_angle = self.detector.find_angle(r_shoulder, r_hip, r_knee)
            avg_hip_angle = (l_hip_angle + r_hip_angle) / 2
            
            per = np.interp(avg_knee_angle, (70, 170), (100, 0))

            with self.data_lock:
                # Check if countdown is running
                if self.exercise_data['countdown'] > 0:
                    self.exercise_data['status'] = f"Get ready... {self.exercise_data['countdown']}"
                elif not self.exercise_data['is_ready']:
                    self.exercise_data['status'] = "Stand Up Straight"
                    if avg_knee_angle > 165 and avg_hip_angle > 170:
                        if self.ready_timer_start is None:
                            self.ready_timer_start = time.time()
                        elif time.time() - self.ready_timer_start >= self.READY_HOLD_TIME_SECONDS:
                            self.exercise_data['is_ready'] = True
                            self.exercise_data['status'] = "Ready - Start squatting!"
                    else:
                        self.ready_timer_start = None
                
                if self.exercise_data['is_ready'] and self.exercise_data['countdown'] == 0:
                    if not self.down:  # In 'Up' state
                        if per >= 50:  # Start of a downward motion
                            self.down = True
                            self.min_knee_angle_in_rep = avg_knee_angle
                    
                    if self.down:  # In 'Down' state
                        self.exercise_data['status'] = "Squatting"
                        self.min_knee_angle_in_rep = min(self.min_knee_angle_in_rep, avg_knee_angle)
                        if per <= 5:
                            self.down = False
                            self.exercise_data['current_set_reps'] += 1
                            self.exercise_data['reps'] += 1
                            
                            # Calculate score based on depth
                            depth_score = np.interp(self.min_knee_angle_in_rep, (90, 70), (50, 100))
                            self.exercise_data['last_rep_score'] = min(100, depth_score)
                            self.exercise_data['scores'].append(self.exercise_data['last_rep_score'])
            
            # Draw information on frame
            cv2.putText(frame, f'Reps: {self.exercise_data["reps"]}', (30, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 3)
            cv2.putText(frame, f"Score: {self.exercise_data['last_rep_score']:.0f}/100", (30, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            color = (0, 255, 0) if self.exercise_data['is_ready'] else (0, 0, 255)
            cv2.putText(frame, f"Status: {self.exercise_data['status']}", (30, 180), 
                       cv2.FONT_HERSHEY_PLAIN, 2, color, 2)
            
            rep_state = "Down" if self.down else "Up"
            cv2.putText(frame, f"State: {rep_state}", (30, 230), 
                       cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)
            cv2.putText(frame, f"Knee Angle: {int(avg_knee_angle)}", (30, 280), 
                       cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

        return frame
