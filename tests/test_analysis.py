import unittest
import numpy as np
from smartSwing.src.analysis.swing_plane import SwingPlaneAnalyzer
from smartSwing.src.analysis.body_rotation import BodyRotationAnalyzer

class TestAnalysis(unittest.TestCase):
    def test_swing_plane_analyzer(self):
        analyzer = SwingPlaneAnalyzer()
        
        # Simulate points on a plane z = 0
        for i in range(20):
            # Landmarks shape (33, 4)
            landmarks = np.zeros((33, 4))
            # Set wrists (15, 16)
            # Center will be (i, i, 0)
            landmarks[15, :3] = [i, i, 0]
            landmarks[16, :3] = [i, i, 0]
            analyzer.update(landmarks)
            
        result = analyzer.analyze()
        self.assertIsNotNone(result)
        # Normal should be close to (0, 0, 1) or (0, 0, -1) since points are on z=0
        normal = result['plane_normal']
        # Check if z-component is dominant
        self.assertTrue(abs(normal[2]) > 0.9)
        self.assertLess(result['mean_deviation'], 1e-5)

    def test_body_rotation_analyzer(self):
        analyzer = BodyRotationAnalyzer()
        
        # Landmarks shape (33, 4)
        landmarks = np.zeros((33, 4))
        
        # Shoulders (11, 12) aligned on x-axis -> angle 0
        landmarks[11, :2] = [0, 0] # Left
        landmarks[12, :2] = [1, 0] # Right (Wait, right is usually > left in x if facing camera? No, depends on coord system)
        # If image coords, x increases to right.
        # Right shoulder (12) is on the right of the person, so it's on the LEFT of the image if facing camera.
        # Let's assume standard image coords: (0,0) top-left.
        # Person facing camera: Left shoulder (11) is on right side of image (larger x). Right shoulder (12) is on left side (smaller x).
        # Let's just check the calculation logic: angle(p1, p2) = atan2(y2-y1, x2-x1)
        # p1=Right(12), p2=Left(11)
        
        landmarks[12, :2] = [0, 0] # Right shoulder
        landmarks[11, :2] = [1, 0] # Left shoulder
        # Angle should be 0
        
        # Hips (23, 24) rotated 45 degrees
        landmarks[24, :2] = [0, 0] # Right hip
        landmarks[23, :2] = [1, 1] # Left hip
        # Angle should be 45
        
        result = analyzer.analyze_frame(landmarks)
        self.assertAlmostEqual(result['shoulder_angle'], 0.0)
        self.assertAlmostEqual(result['hip_angle'], 45.0)
        self.assertAlmostEqual(result['x_factor'], -45.0)

if __name__ == '__main__':
    unittest.main()
