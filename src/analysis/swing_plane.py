import numpy as np

class SwingPlaneAnalyzer:
    def __init__(self):
        self.hand_positions = []

    def update(self, landmarks):
        """
        Update with new landmarks.
        Args:
            landmarks: numpy array of shape (33, 4) or (33, 3)
        """
        if landmarks is None:
            return

        # MediaPipe landmarks: 15 (left wrist), 16 (right wrist)
        left_wrist = landmarks[15, :3]
        right_wrist = landmarks[16, :3]
        
        # Midpoint of hands
        hands_center = (left_wrist + right_wrist) / 2.0
        self.hand_positions.append(hands_center)

    def analyze(self):
        """
        Analyze the swing plane based on collected hand positions.
        Returns:
            dict: Analysis results (normal vector, error, etc.)
        """
        if len(self.hand_positions) < 10:
            return None

        points = np.array(self.hand_positions)
        
        # Fit a plane to the points: ax + by + cz + d = 0
        # We use SVD to find the normal vector (eigenvector corresponding to smallest eigenvalue)
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        
        u, s, vh = np.linalg.svd(centered_points)
        normal = vh[2, :] # The last row of Vh corresponds to the smallest singular value
        
        # Calculate deviation of points from the plane
        distances = np.abs(np.dot(centered_points, normal))
        mean_deviation = np.mean(distances)
        
        return {
            "plane_normal": normal,
            "plane_centroid": centroid,
            "mean_deviation": mean_deviation
        }

    def reset(self):
        self.hand_positions = []
