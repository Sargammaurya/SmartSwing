import mediapipe as mp
import cv2
import numpy as np

class PoseEstimator:
    def __init__(self, static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        print("Initializing PoseEstimator...", flush=True)
        self.mp_pose = mp.solutions.pose
        print("mp.solutions.pose accessed", flush=True)
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        print("PoseEstimator initialized", flush=True)

    def extract_landmarks(self, frame):
        """
        Extracts pose landmarks from a single video frame.
        Args:
            frame: A numpy array representing the image (BGR).
        Returns:
            A list of landmarks (x, y, z, visibility) or None if no landmarks detected.
        """
        # Convert the BGR image to RGB.
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the image and find the pose landmarks.
        results = self.pose.process(image_rgb)
        
        if results.pose_landmarks:
            landmarks = []
            for lm in results.pose_landmarks.landmark:
                landmarks.append([lm.x, lm.y, lm.z, lm.visibility])
            return np.array(landmarks)
        else:
            return None

    def extract_landmarks_from_video(self, video_path):
        """
        Extracts pose landmarks from a video file.
        Args:
            video_path: Path to the video file.
        Returns:
            A numpy array of shape (num_frames, num_landmarks, 4).
        """
        cap = cv2.VideoCapture(video_path)
        all_landmarks = []
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            landmarks = self.extract_landmarks(frame)
            if landmarks is not None:
                all_landmarks.append(landmarks)
            else:
                # If no landmarks detected, append zeros or previous frame's landmarks
                # For now, let's append zeros to maintain shape
                all_landmarks.append(np.zeros((33, 4)))
                
        cap.release()
        return np.array(all_landmarks)

if __name__ == "__main__":
    print("Testing PoseEstimator...", flush=True)
    pe = PoseEstimator()
    print("PoseEstimator instantiated.", flush=True)
