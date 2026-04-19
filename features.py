import math
from typing import Dict, Optional, Tuple

import numpy as np

# MediaPipe landmark indices
FACE_NOSE_TIP = 1
FACE_LEFT_EYE_OUTER = 33
FACE_RIGHT_EYE_OUTER = 263
FACE_LEFT_EYE_INNER = 133
FACE_RIGHT_EYE_INNER = 362
FACE_LEFT_EAR = 234
FACE_RIGHT_EAR = 454

POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_HIP = 23
POSE_RIGHT_HIP = 24
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

LEFT_IRIS_IDXS = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDXS = [473, 474, 475, 476, 477]


def _lm_to_point(landmarks, idx: int, width: int, height: int) -> Optional[Tuple[float, float]]:
    if landmarks is None or idx >= len(landmarks.landmark):
        return None
    lm = landmarks.landmark[idx]
    if lm is None:
        return None
    return (lm.x * width, lm.y * height)


def _mean_point(points):
    if not points:
        return None
    xs, ys = zip(*points)
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _distance(a, b) -> float:
    if a is None or b is None:
        return 0.0
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_deg(a, b) -> float:
    # Angle of line AB relative to horizontal axis.
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _normalize_angle(angle: float) -> float:
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def compute_head_pose(face_landmarks, width: int, height: int) -> Optional[Tuple[float, float, float]]:
    """Approximate head pose (pitch, yaw, roll) from face landmarks."""
    nose = _lm_to_point(face_landmarks, FACE_NOSE_TIP, width, height)
    left_eye = _lm_to_point(face_landmarks, FACE_LEFT_EYE_OUTER, width, height)
    right_eye = _lm_to_point(face_landmarks, FACE_RIGHT_EYE_OUTER, width, height)

    if nose is None or left_eye is None or right_eye is None:
        return None

    eye_mid = ((left_eye[0] + right_eye[0]) / 2.0, (left_eye[1] + right_eye[1]) / 2.0)
    eye_dist = _distance(left_eye, right_eye) + 1e-6

    roll = _angle_deg(left_eye, right_eye)
    yaw = math.degrees(math.atan2(nose[0] - eye_mid[0], eye_dist))
    # In image coordinates, increasing y is downward, so invert for pitch
    pitch = -math.degrees(math.atan2(nose[1] - eye_mid[1], eye_dist))

    return (pitch, yaw, roll)


def compute_gaze_angle(face_landmarks, width: int, height: int, head_yaw: float) -> float:
    """Estimate gaze angle from iris landmarks when available; fallback to head yaw."""
    if face_landmarks is None or len(face_landmarks.landmark) < 478:
        return head_yaw

    left_eye_inner = _lm_to_point(face_landmarks, FACE_LEFT_EYE_INNER, width, height)
    left_eye_outer = _lm_to_point(face_landmarks, FACE_LEFT_EYE_OUTER, width, height)
    right_eye_inner = _lm_to_point(face_landmarks, FACE_RIGHT_EYE_INNER, width, height)
    right_eye_outer = _lm_to_point(face_landmarks, FACE_RIGHT_EYE_OUTER, width, height)

    left_eye_center = _mean_point([left_eye_inner, left_eye_outer]) if left_eye_inner and left_eye_outer else None
    right_eye_center = _mean_point([right_eye_inner, right_eye_outer]) if right_eye_inner and right_eye_outer else None

    left_iris = [_lm_to_point(face_landmarks, idx, width, height) for idx in LEFT_IRIS_IDXS]
    right_iris = [_lm_to_point(face_landmarks, idx, width, height) for idx in RIGHT_IRIS_IDXS]
    left_iris = [p for p in left_iris if p is not None]
    right_iris = [p for p in right_iris if p is not None]

    left_iris_center = _mean_point(left_iris)
    right_iris_center = _mean_point(right_iris)

    gaze_angles = []
    if left_eye_center and left_iris_center and left_eye_inner and left_eye_outer:
        eye_width = _distance(left_eye_inner, left_eye_outer) + 1e-6
        offset = (left_iris_center[0] - left_eye_center[0]) / eye_width
        gaze_angles.append(offset * 30.0)
    if right_eye_center and right_iris_center and right_eye_inner and right_eye_outer:
        eye_width = _distance(right_eye_inner, right_eye_outer) + 1e-6
        offset = (right_iris_center[0] - right_eye_center[0]) / eye_width
        gaze_angles.append(offset * 30.0)

    if not gaze_angles:
        return head_yaw

    return sum(gaze_angles) / len(gaze_angles)


def compute_hand_metrics(
    pose_landmarks,
    left_hand_landmarks,
    right_hand_landmarks,
    prev_wrist,
    prev_velocity: float,
    width: int,
    height: int,
    fps: float,
) -> Tuple[float, float, float, Optional[Tuple[float, float]]]:
    """Compute hand velocity, acceleration, and distance from body."""
    left_wrist = None
    right_wrist = None

    if left_hand_landmarks is not None and len(left_hand_landmarks.landmark) > 0:
        left_wrist = _lm_to_point(left_hand_landmarks, 0, width, height)
    if right_hand_landmarks is not None and len(right_hand_landmarks.landmark) > 0:
        right_wrist = _lm_to_point(right_hand_landmarks, 0, width, height)

    if left_wrist is None and pose_landmarks is not None:
        left_wrist = _lm_to_point(pose_landmarks, POSE_LEFT_WRIST, width, height)
    if right_wrist is None and pose_landmarks is not None:
        right_wrist = _lm_to_point(pose_landmarks, POSE_RIGHT_WRIST, width, height)

    wrist_candidates = [p for p in [left_wrist, right_wrist] if p is not None]
    if not wrist_candidates:
        return 0.0, 0.0, 0.0, None

    wrist_pos = _mean_point(wrist_candidates)

    if prev_wrist is None:
        velocity = 0.0
    else:
        velocity = _distance(wrist_pos, prev_wrist) * fps

    acceleration = (velocity - prev_velocity) * fps

    distance_from_body = 0.0
    if pose_landmarks is not None:
        left_shoulder = _lm_to_point(pose_landmarks, POSE_LEFT_SHOULDER, width, height)
        right_shoulder = _lm_to_point(pose_landmarks, POSE_RIGHT_SHOULDER, width, height)

        distances = []
        if left_wrist and left_shoulder:
            distances.append(_distance(left_wrist, left_shoulder))
        if right_wrist and right_shoulder:
            distances.append(_distance(right_wrist, right_shoulder))
        if not distances and left_shoulder and right_shoulder:
            shoulder_mid = _mean_point([left_shoulder, right_shoulder])
            distances.append(_distance(wrist_pos, shoulder_mid))

        if distances:
            distance_from_body = sum(distances) / len(distances)

    return velocity, acceleration, distance_from_body, wrist_pos


def compute_shoulder_angle(pose_landmarks, width: int, height: int) -> float:
    left_shoulder = _lm_to_point(pose_landmarks, POSE_LEFT_SHOULDER, width, height)
    right_shoulder = _lm_to_point(pose_landmarks, POSE_RIGHT_SHOULDER, width, height)
    if left_shoulder is None or right_shoulder is None:
        return 0.0
    return _angle_deg(left_shoulder, right_shoulder)


def compute_torso_rotation(pose_landmarks, width: int, height: int) -> float:
    left_shoulder = _lm_to_point(pose_landmarks, POSE_LEFT_SHOULDER, width, height)
    right_shoulder = _lm_to_point(pose_landmarks, POSE_RIGHT_SHOULDER, width, height)
    left_hip = _lm_to_point(pose_landmarks, POSE_LEFT_HIP, width, height)
    right_hip = _lm_to_point(pose_landmarks, POSE_RIGHT_HIP, width, height)

    if None in (left_shoulder, right_shoulder, left_hip, right_hip):
        return 0.0

    shoulder_angle = _angle_deg(left_shoulder, right_shoulder)
    hip_angle = _angle_deg(left_hip, right_hip)
    rotation = _normalize_angle(shoulder_angle - hip_angle)
    return abs(rotation)


def compute_body_lean(pose_landmarks, width: int, height: int) -> float:
    left_shoulder = _lm_to_point(pose_landmarks, POSE_LEFT_SHOULDER, width, height)
    right_shoulder = _lm_to_point(pose_landmarks, POSE_RIGHT_SHOULDER, width, height)
    left_hip = _lm_to_point(pose_landmarks, POSE_LEFT_HIP, width, height)
    right_hip = _lm_to_point(pose_landmarks, POSE_RIGHT_HIP, width, height)

    if None in (left_shoulder, right_shoulder, left_hip, right_hip):
        return 0.0

    shoulder_mid = _mean_point([left_shoulder, right_shoulder])
    hip_mid = _mean_point([left_hip, right_hip])

    # Vector from hips to shoulders
    vec = (shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
    norm = math.hypot(vec[0], vec[1]) + 1e-6
    # Vertical axis pointing up
    dot = (-vec[1]) / norm
    dot = max(-1.0, min(1.0, dot))
    angle = math.degrees(math.acos(dot))
    return angle


def compute_feature_vector(
    holistic_results,
    state,
    fps: float,
    width: int,
    height: int,
    gaze_threshold_deg: float = 20.0,
) -> Optional[Tuple[list, Dict[str, float]]]:
    """
    Compute ordered feature vector for classifier.
    Returns (features, debug) or None if landmarks are missing.
    """
    face_landmarks = holistic_results.face_landmarks
    pose_landmarks = holistic_results.pose_landmarks
    left_hand_landmarks = holistic_results.left_hand_landmarks
    right_hand_landmarks = holistic_results.right_hand_landmarks

    if face_landmarks is None or pose_landmarks is None:
        return None

    head_pose = compute_head_pose(face_landmarks, width, height)
    if head_pose is None:
        return None

    pitch, yaw, roll = head_pose
    gaze_angle = compute_gaze_angle(face_landmarks, width, height, yaw)

    if abs(gaze_angle) > gaze_threshold_deg:
        state.gaze_duration_frames += 1
    else:
        state.reset_gaze()

    gaze_duration = state.gaze_duration_frames / max(fps, 1.0)

    hand_velocity, hand_acceleration, hand_distance_from_body, wrist_pos = compute_hand_metrics(
        pose_landmarks,
        left_hand_landmarks,
        right_hand_landmarks,
        state.prev_wrist,
        state.prev_velocity,
        width,
        height,
        fps,
    )

    shoulder_angle = compute_shoulder_angle(pose_landmarks, width, height)
    torso_rotation = compute_torso_rotation(pose_landmarks, width, height)
    body_lean = compute_body_lean(pose_landmarks, width, height)

    # Update temporal buffers
    state.feature_buffer["head_pitch"].append(pitch)
    state.feature_buffer["head_yaw"].append(yaw)
    state.feature_buffer["hand_velocity"].append(hand_velocity)

    head_pitch_std = float(np.std(state.feature_buffer["head_pitch"])) if len(state.feature_buffer["head_pitch"]) > 1 else 0.0
    head_yaw_std = float(np.std(state.feature_buffer["head_yaw"])) if len(state.feature_buffer["head_yaw"]) > 1 else 0.0
    hand_velocity_std = float(np.std(state.feature_buffer["hand_velocity"])) if len(state.feature_buffer["hand_velocity"]) > 1 else 0.0

    # Update previous motion state
    state.prev_wrist = wrist_pos
    state.prev_velocity = hand_velocity

    features = [
        pitch,
        yaw,
        roll,
        gaze_angle,
        gaze_duration,
        hand_velocity,
        hand_acceleration,
        hand_distance_from_body,
        shoulder_angle,
        torso_rotation,
        body_lean,
        head_pitch_std,
        head_yaw_std,
        hand_velocity_std,
    ]

    debug = {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "gaze_angle": gaze_angle,
        "gaze_duration": gaze_duration,
        "shoulder_angle": shoulder_angle,
        "torso_rotation": torso_rotation,
        "body_lean": body_lean,
    }

    return features, debug
