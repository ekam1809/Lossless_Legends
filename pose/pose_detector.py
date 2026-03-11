import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose

class PoseDetector:

    def __init__(self):
        self.pose = mp_pose.Pose()

    def detect(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        landmarks = []

        if results.pose_landmarks:
            h, w = frame.shape[:2]

            for lm in results.pose_landmarks.landmark:
                x = int(lm.x * w)
                y = int(lm.y * h)
                landmarks.append((x, y))

        return landmarks