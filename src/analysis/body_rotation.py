import numpy as np

class BodyRotationAnalyzer:
    def __init__(self):
        pass

    def calculate_angle(self, p1, p2):
        """
        Calculate the angle of the line p1-p2 relative to the horizontal axis (X-axis).
        Args:
            p1, p2: numpy arrays (x, y) or (x, y, z)
        Returns:
            angle in degrees
        """
        delta_y = p2[1] - p1[1]
        delta_x = p2[0] - p1[0]
        angle_rad = np.arctan2(delta_y, delta_x)
        return np.degrees(angle_rad)

    def analyze_frame(self, landmarks):
        """
        Analyze body rotation for a single frame.
        Args:
            landmarks: numpy array of shape (33, 4) or (33, 3)
        Returns:
            dict: Rotation angles (shoulder, hip, x_factor)
        """
        if landmarks is None:
            return None

        # MediaPipe landmarks:
        # 11: left_shoulder, 12: right_shoulder
        # 23: left_hip, 24: right_hip
        
        left_shoulder = landmarks[11, :2]
        right_shoulder = landmarks[12, :2]
        left_hip = landmarks[23, :2]
        right_hip = landmarks[24, :2]
        
        shoulder_angle = self.calculate_angle(right_shoulder, left_shoulder)
        hip_angle = self.calculate_angle(right_hip, left_hip)
        
        # X-Factor is the difference between shoulder and hip rotation
        # We need to handle the periodicity or range, but for simple difference:
        x_factor = shoulder_angle - hip_angle
        
        return {
            "shoulder_angle": shoulder_angle,
            "hip_angle": hip_angle,
            "x_factor": x_factor
        }
