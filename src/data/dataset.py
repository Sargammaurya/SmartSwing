import os
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from smartSwing.src.models.pose_estimator import PoseEstimator

class GolfDBDataset(Dataset):
    def __init__(self, data_dir, csv_file, seq_len=None, transform=None):
        """
        Args:
            data_dir (string): Directory with all the videos.
            csv_file (string): Path to the csv file with annotations.
            seq_len (int, optional): Fixed length for the sequence. If None, returns full sequence.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_dir = data_dir
        self.annotations = pd.read_csv(csv_file)
        self.seq_len = seq_len
        self.transform = transform
        self.pose_estimator = PoseEstimator()
        
        # Event mapping
        self.event_names = ['Address', 'Toe-up', 'Mid-backswing', 'Top', 'Mid-downswing', 'Impact', 'Mid-follow-through', 'Finish']
        self.num_events = len(self.event_names)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        video_id = self.annotations.iloc[idx, 0] # Assuming first column is id, but let's check column names
        # Actually in the CSV view: ,id,player,sex,club,view,slow,events,bbox
        # Line 2: 0,0,SANDRA GAL,...
        # So iloc[idx, 1] is likely the 'id' which corresponds to filename.
        # Let's use column name 'id'.
        
        video_name = str(self.annotations.iloc[idx]['id']) + '.mp4'
        video_path = os.path.join(self.data_dir, video_name)
        
        # Extract landmarks
        # Note: This is expensive to do on-the-fly. For a real app, we should cache this.
        # For this assignment, we'll do it here or maybe we should have a preprocessing step.
        # Let's assume on-the-fly for now but it might be slow.
        landmarks = self.pose_estimator.extract_landmarks_from_video(video_path)
        
        # Get events
        events_str = self.annotations.iloc[idx]['events']
        # events_str is like "[0, 47, 65, ...]"
        events_frame_indices = [int(x) for x in events_str.strip('[]').split(', ')]
        
        # Create target sequence
        # Shape: (seq_len, num_events + 1) -> +1 for background/no-event
        # Or just return the frame indices?
        # For TCN/LSTM training, we usually want a target per frame.
        # Let's create a label sequence where each frame has a class index (0=background, 1..8=events)
        
        num_frames = landmarks.shape[0]
        labels = np.zeros(num_frames, dtype=int)
        
        for i, frame_idx in enumerate(events_frame_indices):
            if frame_idx < num_frames:
                labels[frame_idx] = i + 1 # 1-based index for events
        
        # Handle sequence length
        if self.seq_len:
            if num_frames > self.seq_len:
                # Truncate or sample? Let's truncate for now
                landmarks = landmarks[:self.seq_len]
                labels = labels[:self.seq_len]
            else:
                # Pad
                padding_len = self.seq_len - num_frames
                landmarks = np.pad(landmarks, ((0, padding_len), (0, 0), (0, 0)), mode='constant')
                labels = np.pad(labels, (0, padding_len), mode='constant')

        sample = {'landmarks': torch.from_numpy(landmarks).float(), 'labels': torch.from_numpy(labels).long()}

        if self.transform:
            sample = self.transform(sample)

        return sample
