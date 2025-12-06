import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

def draw_landmarks(frame, landmarks):
    """
    Draw landmarks on the frame.
    Args:
        frame: BGR image
        landmarks: numpy array (33, 4)
    Returns:
        Image with landmarks drawn
    """
    frame_copy = frame.copy()
    h, w, _ = frame.shape
    
    # Connections for MediaPipe Pose
    CONNECTIONS = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
        (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (28, 30),
        (29, 31), (30, 32), (27, 31), (28, 32)
    ]
    
    # Draw connections
    for start_idx, end_idx in CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            start_point = (int(landmarks[start_idx][0] * w), int(landmarks[start_idx][1] * h))
            end_point = (int(landmarks[end_idx][0] * w), int(landmarks[end_idx][1] * h))
            cv2.line(frame_copy, start_point, end_point, (255, 255, 255), 2)
            
    # Draw points
    for i, lm in enumerate(landmarks):
        cx, cy = int(lm[0] * w), int(lm[1] * h)
        cv2.circle(frame_copy, (cx, cy), 4, (0, 255, 0), -1)
        
    return frame_copy

def plot_metrics(metrics_history):
    """
    Plot analysis metrics over time.
    Args:
        metrics_history: list of dicts
    """
    if not metrics_history:
        return
    
    shoulder_angles = [m['shoulder_angle'] for m in metrics_history]
    hip_angles = [m['hip_angle'] for m in metrics_history]
    x_factors = [m['x_factor'] for m in metrics_history]
    frames = range(len(metrics_history))
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(frames, shoulder_angles, label='Shoulder Rotation')
    ax.plot(frames, hip_angles, label='Hip Rotation')
    ax.plot(frames, x_factors, label='X-Factor', linestyle='--')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Angle (degrees)')
    ax.legend()
    ax.grid(True)
    
    st.pyplot(fig)
