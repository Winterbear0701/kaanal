import cv2
import mediapipe as mp
import math

class PoseDetector:
    def __init__(self, mode=False, complexity=1, smooth=True,
                 enable_segmentation=False, smooth_segmentation=True,
                 detectionCon=0.5, trackCon=0.5):
        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(mode, complexity, smooth,
                                     enable_segmentation, smooth_segmentation,
                                     detectionCon, trackCon)

    def find_pose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)
        if self.results.pose_landmarks and draw:
            self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)
        return img

    def get_landmark_positions(self, img):
        positions = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, _ = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                positions.append((id, cx, cy))
        return positions

    def find_angle(self, p1, p2, p3, img=None, draw=False):
        # Get coordinates
        _, x1, y1 = p1
        _, x2, y2 = p2
        _, x3, y3 = p3

        # Calculate angle using cosine rule
        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                             math.atan2(y1 - y2, x1 - x2))
        angle = abs(angle)
        if angle > 180:
            angle = 360 - angle

        if draw and img is not None:
            cv2.putText(img, str(int(angle)), (x2 - 50, y2 - 20),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)
        return angle
