import unittest
import numpy as np
import torch
from smartSwing.src.models.pose_estimator import PoseEstimator
from smartSwing.src.models.event_detector import SwingEventDetector

class TestModels(unittest.TestCase):
    def test_pose_estimator_initialization(self):
        """Test if PoseEstimator initializes correctly."""
        pe = PoseEstimator()
        self.assertIsNotNone(pe.pose)

    def test_pose_estimator_dummy_frame(self):
        """Test PoseEstimator with a dummy black frame."""
        pe = PoseEstimator(static_image_mode=True)
        # Create a dummy black image (height, width, channels)
        dummy_frame = np.zeros((160, 160, 3), dtype=np.uint8)
        landmarks = pe.extract_landmarks(dummy_frame)
        # Even with black frame, it might return None or empty, but shouldn't crash
        # If it returns None, that's valid behavior for no detection
        if landmarks is not None:
            self.assertEqual(landmarks.shape, (33, 4))

    def test_event_detector_forward(self):
        """Test SwingEventDetector forward pass with dummy data."""
        batch_size = 2
        seq_len = 64
        input_size = 33 * 4 # 132
        num_classes = 8 # Assuming 8 events as per GolfDB
        
        model = SwingEventDetector(input_size=input_size, num_classes=num_classes)
        
        # Input shape: (batch, seq_len, input_size)
        dummy_input = torch.randn(batch_size, seq_len, input_size)
        
        output = model(dummy_input)
        
        # Expected output shape: (batch, seq_len, num_classes)
        self.assertEqual(output.shape, (batch_size, seq_len, num_classes))

if __name__ == '__main__':
    unittest.main()
