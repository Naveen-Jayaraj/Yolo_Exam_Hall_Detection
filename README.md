# Classroom Integrity Analytics

A powerful, two-stage, multi-student video analytics pipeline designed for detecting suspicious classroom behavior, primarily focused on monitoring exam integrity. It provides a full-featured web interface for managing exams, analyzing videos, viewing detected events, and generating comprehensive reports.

## Overview

The system employs a smart, resource-efficient, two-stage machine learning architecture:
1. **Stage 1 (Behavior Classification):** Utilizes Google's MediaPipe for lightweight, real-time extraction of body, hand, and face landmarks. Custom features (such as head pose, gaze angle, hand metrics, and body lean) are computed from these landmarks and fed into a trained Scikit-Learn `BehaviorClassifier`. This stage continuously monitors all tracked individuals for states like `normal`, `suspicious`, or `cheating`.
2. **Stage 2 (Object Detection):** To conserve computational resources, the heavy YOLO object detector is only triggered when Stage 1 flags a student's behavior as `suspicious` or `cheating`. YOLO then scans the region of interest for restricted objects (e.g., mobile phones, notes).

## Implementation Details & Technical Architecture

The architecture relies on several interdependent modules to isolate frame analysis, tracking, and inference while maintaining high performance. 

### 1. Student Detection and Tracking (`pipeline.py`, `tracker.py`)
- **Detection Cycle:** Every `N` frames (`detection_interval`, usually 5), the input frame is analyzed by a primary person detector. This is either leveraging a YOLO person tracker (`best_pose.pt`) or an OpenCV `cv2.HOGDescriptor` fallback.
- **Centroid Tracking:** The `CentroidTracker` calculates the geometric centroid of all detected bounding boxes. As students move or are temporarily obscured, the tracker associates bounding boxes between successive frames based on Euclidean distance optimization. It seamlessly maintains student identity (e.g., "Student 3") for up to `max_disappeared` frames if occlusion occurs.

### 2. Feature Extraction Pipeline (`features.py`)
After locating individuals, their bounding boxes are slightly padded and passed to **MediaPipe Holistic**, generating `face`, `pose`, and `hand` landmarks.
- **Head Pose & Movement:** Extracts the nose tip and eye corners to project a 2D proxy of 3D facial orientation utilizing trigonometry (`math.atan2`) to compute `yaw`, `pitch`, and `roll`.
- **Gaze Angle Analysis:** Finds the iris landmarks and calculates their respective offset relative to the inner and outer corners of the eyes. This determines horizontal gaze deviation, even without explicit head movement.
- **Kinematic Hand Metrics:** Measures wrist locations frame-by-frame (`fps`). Utilizing the `TrackState` buffer, it computes hand velocity and acceleration.
- **Postural Kinematics:** Computes distances from wrists to shoulders to identify "reach", relative shoulder angles, torso rotation, and overall body lean (the vector formed by mid-hips and mid-shoulders relative to a strict vertical axis).
- **Temporal Memory:** Measurements like head yaw and hand velocity are stored in a rolling queue buffer, generating standard deviation values (`head_pitch_std`, `hand_velocity_std`) to represent rapid, jittery movements mathematically typical of suspicious behaviour.

### 3. Classification Engine (`classifier.py`)
- All structural features combine into an ordered 14-element feature vector.
- The vector is sent into a pretrained **Random Forest Model** via `joblib`.
- To prevent flickering classifications (e.g., classifying a 1-frame anomaly as "cheating"), the raw outputs are pushed onto a temporal window. Based on the past 7 evaluations, a `majority_vote` smoothing filter establishes the final label.

### 4. Stage 2 Target Verification (`yolo_stage.py`)
- If the first stage smoothed label is marked as `suspicious` or `cheating`, the `YoloStage` wakes up.
- The cropped frame of the individual is passed to the Ultralytics YOLOv8/v11 model (`best_cheat.pt`).
- It scours the localized cropped image specifically for mobile devices, watches, or unauthorized materials. A bounding box and confidence score are generated if contraband is detected, effectively verifying the ML-behaviour prediction.

### 5. Media Rendering and Event Notification
- For every frame, bounding boxes and corresponding behaviour tags are dynamically drawn using OpenCV overlay operations.
- If a verified cheating behavior is found, the system saves an original high-resolution frame image (`_save_event_snapshot`) to log the event immediately. A cooldown timer blocks log-spamming.
- Concurrently, SMTP bindings inside `pipeline.py` generate an automated email alerting faculty with the incident details and snapshot attached. 
- At the end of the analysis loop, `subprocess` commands execute FFmpeg (`libx264` format with `faststart` and `yuv420p` encoding) to multiplex the resulting video specifically for modern browser streaming. 

### 6. Security and Database Orchestration (`app.py`)
- Utilizes **Flask Web Application**, wrapped internally to parse routes requiring session tokens (`_login_required`).
- Stores historical events and customizable SMTP configurations statically inside an SQLite 3 schema (`app.db`).
- Exam definitions compute the current timeframe and allow dynamically generating stylized PDF exports by injecting records line by line.

## Key Features

- **Multi-Student Tracking:** Uses a persistent `CentroidTracker` to maintain identity across frames, handling multiple students simultaneously.
- **Advanced Posture & Gaze Analysis:** Computes sophisticated metrics such as gaze angle (via iris landmarks), head pitch/yaw/roll, body lean, and rapid hand movements to determine intent.
- **Web Dashboard:** A complete Flask-based web application providing a user-friendly frontend to upload videos, manage exam schedules, and adjust settings.
- **Incident Snapshots & Logging:** Automatically records specific events (e.g., "Phone detected," "Suspicious gaze pattern") and saves frame snapshots surrounding the incident for manual review.
- **Automated Reporting:** Generates downloadable PDF reports summarizing the events of an exam.
- **Email Notifications:** Configurable SMTP-based email alerts notify faculty or administrators immediately when suspicious activity is detected.
- **Video Transcoding:** Processes uploaded exam videos and automatically transcodes output visualizations (with drawn bounding boxes and alerts) to web-friendly formats for browser playback.

## Project Structure

```text
├── app.py               # Flask web server, UI routes, and SQLite database management
├── pipeline.py          # Core video processing loop (tracking, feature extraction, ML inference)
├── features.py          # Mathematical extraction of features (angles, velocity, posture) from MediaPipe landmarks
├── tracker.py           # Centroid-based temporal tracker for students and track state management
├── classifier.py        # Wrapper for the trained Scikit-Learn Random Forest behavior model
├── yolo_stage.py        # Stage-2 YOLO wrapper for detecting illicit objects on demand
├── models/              # Directory for trained models (e.g., behavior_classifier.pkl, label_encoder.pkl, best_pose.pt)
├── templates/           # HTML templates for the Flask application (login, dashboard, exams, settings, etc.)
├── uploads/             # Temporary storage for user-uploaded videos
├── results/             # Directory where processed videos and event snapshots are saved
├── app.db               # SQLite database storing exam configurations, history, and settings
└── requirements.txt     # Python package dependencies
```

## Setup & Installation

### 1. Prerequisites
- **Python 3.11.9** (Recommended for compatibility with the specific MediaPipe version used).
- **FFmpeg** installed on your system (for video transcoding).

Using `pyenv` is highly recommended:
```bash
pyenv install -s 3.11.9
pyenv local 3.11.9
python -V
```

### 2. Virtual Environment
Create a virtual environment and install the required packages:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

*(Note: The project relies on the legacy `mp.solutions` API, using `mediapipe==0.10.15` and `numpy<2` as specified in the `requirements.txt`. The bundled classifier was trained with Scikit-Learn 1.6.1; ensuring version compatibility is important).*

### 3. Model Files
Place your trained machine learning models in the `models/` directory:
- `behavior_classifier.pkl` (The Scikit-Learn behavior model)
- `label_encoder.pkl` (Mappings for classification labels)
- `best_pose.pt` (YOLOv8/v11 model for object detection / person detection)

*(If `best_pose.pt` is missing, the pipeline will seamlessly fall back to an OpenCV HOG person detector).*

### 4. GPU Acceleration (Optional)
By default, the setup is optimized for CPU usage. To enable CUDA acceleration for the YOLO stage:
1. Ensure you have Nvidia drivers and CUDA installed.
2. Install a CUDA-enabled version of PyTorch:
   ```bash
   pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124 torchvision==0.20.1+cu124
   ```
3. Set the environment variable `YOLO_DEVICE=cuda`.

## Usage

1. **Start the server:**
   ```bash
   python app.py
   ```
2. **Access the Web Dashboard:**
   Open a web browser and navigate to `http://localhost:5000`.
3. **Login:**
   Use the default credentials (can be overridden via environment variables `DEFAULT_FACULTY_ID` and `DEFAULT_FACULTY_PASSWORD`).
   - Default user: `faculty`
   - Default password: `ChangeMe123`
4. **Run Analysis:**
   - Create an Exam via the dashboard.
   - Upload a classroom video.
   - The server will execute the pipeline, classify behavior, and extract snapshots from the processed video.
   - Review incidents directly on the web page or download the PDF report.

## Configuration

You can configure several aspects of the application either via the web **Settings** page or through environment variables:
- `MAX_UPLOAD_MB`: Maximum video upload size (default: 1500).
- `SECRET_KEY`: Flask session secret key.
- SMTP Settings (`SMTP_HOST`, `SMTP_PORT`, etc.) for email notifications.
- Faculty credentials (`DEFAULT_FACULTY_ID`, `DEFAULT_FACULTY_PASSWORD`).
