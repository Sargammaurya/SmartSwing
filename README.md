# SmartSwing Project Documentation

## 1. Project Overview
**SmartSwing** is an AI-powered application designed to analyze golf swings from video recordings. It leverages computer vision and deep learning to extract biomechanical data, detect key swing events, and provide actionable feedback to golfers.

## 2. System Architecture
The system follows a modular pipeline architecture:

```mermaid
graph LR
    A[Video Input] --> B[Pose Estimation];
    B --> C{Analysis Engine};
    C --> D[Swing Event Detector];
    C --> E[Swing Plane Analyzer];
    C --> F[Body Rotation Analyzer];
    D --> G[Dashboard];
    E --> G;
    F --> G;
```

## 3. Core Components

### 3.1 Data Pipeline (`src/data`)
- **Dataset**: Handles loading of the `GolfDB` dataset, including video paths and annotations.
- **Loader**: Provides PyTorch `DataLoader` instances for efficient batch processing during training or inference.
- **Preprocessing**: Resizes and normalizes video frames to match model input requirements (e.g., 160x160 resolution).

### 3.2 Core Models (`src/models`)
- **PoseEstimator**:
    - **Technology**: Built on top of **MediaPipe Pose**.
    - **Function**: Extracts 33 3D landmarks from each video frame.
    - **Output**: Keypoints for body joints (shoulders, hips, wrists, etc.) with visibility scores.
- **SwingEventDetector**:
    - **Technology**: A **Temporal Convolutional Network (TCN)**.
    - **Function**: Analyzes the sequence of pose landmarks to detect swing phases (Address, Toe-up, Mid-backswing, Top, Mid-downswing, Impact, Mid-follow-through, Finish).
    - **Architecture**: Uses dilated causal convolutions to capture long-range temporal dependencies without future data leakage.

### 3.3 Analysis Engine (`src/analysis`)
- **SwingPlaneAnalyzer**:
    - **Method**: Fits a 3D plane to the trajectory of the hands/club during the swing using Singular Value Decomposition (SVD).
    - **Metric**: Calculates the deviation of the swing path from the ideal plane.
- **BodyRotationAnalyzer**:
    - **Method**: Computes the angle of the shoulder line and hip line relative to the stance.
    - **Metric**: **X-Factor** (difference between shoulder and hip rotation), a key indicator of power generation.

### 3.4 User Interface (`src/app`)
- **Streamlit Dashboard**:
    - **Video Player**: Allows users to upload and view their swing videos.
    - **Visualizations**: Overlays pose landmarks and swing planes on the video in real-time.
    - **Metrics**: Displays dynamic charts for shoulder/hip rotation and event timing.

## 4. Workflow
1. **Upload**: User uploads a video via the Streamlit sidebar.
2. **Processing**:
    - The video is processed frame-by-frame.
    - `PoseEstimator` extracts landmarks for each frame.
    - `BodyRotationAnalyzer` computes angles immediately.
3. **Event Detection**: The full sequence of landmarks is passed to the `SwingEventDetector` to identify key moments (e.g., Impact).
4. **Plane Analysis**: The `SwingPlaneAnalyzer` aggregates hand positions across the swing to compute the swing plane.
5. **Visualization**: Results are rendered on the dashboard, showing the video with overlays and side-by-side metric graphs.

## 5. Future Improvements
- **Club Tracking**: Fine-tune a custom object detection model to track the club head specifically, as MediaPipe focuses on body pose.
- **3D Trajectory**: Visualize the swing path in a 3D interactive plot.
- **Coaching Feedback**: Use LLMs to generate personalized coaching tips based on the calculated metrics (e.g., "Increase your X-Factor for more power").
