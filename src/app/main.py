import streamlit as st
import cv2
import tempfile
import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from smartSwing.src.models.pose_estimator import PoseEstimator
from smartSwing.src.analysis.body_rotation import BodyRotationAnalyzer
from smartSwing.src.app.dashboard import draw_landmarks, plot_metrics

st.set_page_config(page_title="SmartSwing Golf Analyzer", layout="wide")

st.title("SmartSwing Golf Analyzer")
st.sidebar.header("Settings")

@st.cache_resource
def load_models():
    pose_estimator = PoseEstimator()
    rotation_analyzer = BodyRotationAnalyzer()
    return pose_estimator, rotation_analyzer

pose_estimator, rotation_analyzer = load_models()

uploaded_file = st.sidebar.file_uploader("Upload Golf Swing Video", type=['mp4', 'mov', 'avi'])

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    video_path = tfile.name
    
    st.video(video_path)
    
    if st.button("Analyze Swing"):
        st.text("Processing video...")
        cap = cv2.VideoCapture(video_path)
        
        st_frame = st.empty()
        metrics_history = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Pose Estimation
            landmarks = pose_estimator.extract_landmarks(frame)
            
            # Analysis
            metrics = rotation_analyzer.analyze_frame(landmarks)
            if metrics:
                metrics_history.append(metrics)
            
            # Visualization
            if landmarks is not None:
                frame_out = draw_landmarks(frame, landmarks)
            else:
                frame_out = frame
                
            # Display
            st_frame.image(frame_out, channels="BGR")
            
        cap.release()
        st.success("Analysis Complete!")
        
        # Plot metrics
        st.subheader("Swing Metrics")
        plot_metrics(metrics_history)
