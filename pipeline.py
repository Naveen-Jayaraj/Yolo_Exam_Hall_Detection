import csv
import os
import shutil
import smtplib
import ssl
import subprocess
import time
from email.message import EmailMessage
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from classifier import BehaviorClassifier
from features import compute_feature_vector
from tracker import CentroidTracker, TrackState
from yolo_stage import YoloStage


def _non_max_suppression(boxes: List[Tuple[int, int, int, int]], overlap_thresh: float = 0.3):
    if len(boxes) == 0:
        return []

    boxes_np = np.array(boxes, dtype="float")
    x1 = boxes_np[:, 0]
    y1 = boxes_np[:, 1]
    x2 = boxes_np[:, 2]
    y2 = boxes_np[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = y2.argsort()

    pick = []
    while order.size > 0:
        last = order[-1]
        pick.append(last)

        xx1 = np.maximum(x1[last], x1[order[:-1]])
        yy1 = np.maximum(y1[last], y1[order[:-1]])
        xx2 = np.minimum(x2[last], x2[order[:-1]])
        yy2 = np.minimum(y2[last], y2[order[:-1]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / areas[order[:-1]]
        order = order[np.where(overlap <= overlap_thresh)[0]]

    return boxes_np[pick].astype("int").tolist()


def detect_students(frame, hog_detector) -> List[Tuple[int, int, int, int]]:
    rects, _weights = hog_detector.detectMultiScale(
        frame,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )
    boxes = []
    for (x, y, w, h) in rects:
        boxes.append((x, y, x + w, y + h))
    return _non_max_suppression(boxes)


def clamp_bbox(bbox, width: int, height: int):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(0, min(width - 1, int(x2)))
    y2 = max(0, min(height - 1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def pad_bbox(bbox, width: int, height: int, pad_ratio: float = 0.1):
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    return clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)


def majority_vote(labels: List[str]) -> str:
    if not labels:
        return "unknown"
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(counts.items(), key=lambda item: item[1])[0]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_recipients(raw: str) -> List[str]:
    if not raw:
        return []
    parts = []
    for chunk in raw.replace(";", ",").split(","):
        cleaned = chunk.strip()
        if cleaned:
            parts.append(cleaned)
    return parts


def _load_email_config():
    if not _env_bool("NOTIFY_ENABLED", True):
        return None, "Notifications disabled via NOTIFY_ENABLED."

    host = os.getenv("SMTP_HOST", "").strip()
    recipients = _parse_recipients(os.getenv("NOTIFY_TO", ""))
    if not host or not recipients:
        return None, "Missing SMTP_HOST or NOTIFY_TO."

    port = _env_int("SMTP_PORT", 587)
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    sender = os.getenv("NOTIFY_FROM", "").strip() or user or "no-reply@localhost"
    use_ssl = _env_bool("SMTP_USE_SSL", False)
    use_tls = _env_bool("SMTP_USE_TLS", True)
    timeout = _env_int("SMTP_TIMEOUT", 15)
    subject_prefix = os.getenv("NOTIFY_SUBJECT_PREFIX", "[ADS_Better]").strip()

    return (
        {
            "host": host,
            "port": port,
            "user": user,
            "password": password,
            "sender": sender,
            "recipients": recipients,
            "use_ssl": use_ssl,
            "use_tls": use_tls,
            "timeout": timeout,
            "subject_prefix": subject_prefix,
        },
        None,
    )


def _send_email(config: dict, subject: str, body: str, attachment_path: Optional[str] = None):
    msg = EmailMessage()
    subject_prefix = config.get("subject_prefix", "").strip()
    if subject_prefix:
        msg["Subject"] = f"{subject_prefix} {subject}".strip()
    else:
        msg["Subject"] = subject
    msg["From"] = config["sender"]
    msg["To"] = ", ".join(config["recipients"])
    msg.set_content(body)

    if attachment_path and os.path.exists(attachment_path):
        with open(attachment_path, "rb") as handle:
            data = handle.read()
        filename = os.path.basename(attachment_path)
        msg.add_attachment(data, maintype="image", subtype="jpeg", filename=filename)

    context = ssl.create_default_context()
    try:
        if config["use_ssl"]:
            server = smtplib.SMTP_SSL(config["host"], config["port"], timeout=config["timeout"], context=context)
        else:
            server = smtplib.SMTP(config["host"], config["port"], timeout=config["timeout"])
        with server:
            if config["use_tls"] and not config["use_ssl"]:
                server.starttls(context=context)
            if config["user"] and config["password"]:
                server.login(config["user"], config["password"])
            server.send_message(msg)
        return True, None
    except Exception as exc:
        return False, str(exc)


def _save_event_snapshot(frame, results_dir: str, base_name: str, frame_index: int, track_id: int):
    if not results_dir:
        return None
    os.makedirs(results_dir, exist_ok=True)
    filename = f"{base_name}_event_{frame_index:06d}_student_{track_id}.jpg"
    path = os.path.join(results_dir, filename)
    ok = cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return filename if ok else None


def _transcode_for_browser(path: str) -> None:
    if not path or not os.path.exists(path):
        return
    if shutil.which("ffmpeg") is None:
        return

    tmp_path = f"{path}.tmp.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        path,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-an",
        tmp_path,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return

    try:
        if os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, path)
        else:
            os.remove(tmp_path)
    except OSError:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def analyze_video(
    video_path: str,
    output_path: str,
    models_dir: str = "models",
    detection_interval: int = 5,
    window_size: int = 30,
    gaze_threshold_deg: float = 20.0,
    max_disappeared: int = 30,
    event_cooldown_frames: int = 30,
    bbox_padding: float = 0.08,
) -> Dict[str, object]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    classifier = BehaviorClassifier(
        os.path.join(models_dir, "behavior_classifier.pkl"),
        os.path.join(models_dir, "label_encoder.pkl"),
    )
    classifier_used = False
    yolo_device = os.getenv("YOLO_DEVICE", "cpu")

    pose_model_path = os.path.join(models_dir, "best_pose.pt")
    cheat_model_path = os.path.join(models_dir, "best_cheat.pt")
    pose_yolo = None
    cheat_yolo = None
    pose_used = False
    stage2_used = False
    hog = None
    if os.path.exists(pose_model_path):
        pose_yolo = YoloStage(
            pose_model_path,
            device=yolo_device,
            conf=_env_float("POSE_CONF", 0.25),
            iou=_env_float("POSE_IOU", 0.45),
            class_filter={"person"},
        )
    else:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    if os.path.exists(cheat_model_path):
        cheat_yolo = YoloStage(
            cheat_model_path,
            device=yolo_device,
            conf=_env_float("CHEAT_CONF", 0.25),
            iou=_env_float("CHEAT_IOU", 0.45),
        )


    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    if output_path:
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if output_path:
        results_dir = os.path.dirname(output_path) or "."
        base_name = os.path.splitext(os.path.basename(output_path))[0]
    else:
        results_dir = os.path.dirname(video_path) or "."
        base_name = os.path.splitext(os.path.basename(video_path))[0]

    angles_csv_path = None
    angles_csv_file = None
    angles_writer = None
    if output_path:
        angles_filename = f"{base_name}_angles.csv"
        angles_csv_path = os.path.join(results_dir, angles_filename)
        try:
            angles_csv_file = open(angles_csv_path, "w", newline="")
            angles_writer = csv.writer(angles_csv_file)
            angles_writer.writerow(
                [
                    "student_id",
                    "frame",
                    "timestamp_sec",
                    "head_pitch_deg",
                    "head_yaw_deg",
                    "head_roll_deg",
                    "gaze_angle_deg",
                    "shoulder_angle_deg",
                    "torso_rotation_deg",
                    "body_lean_deg",
                ]
            )
        except OSError:
            angles_csv_file = None
            angles_writer = None
            angles_csv_path = None

    tracker = CentroidTracker(max_disappeared=max_disappeared, max_distance=120.0)
    track_states: Dict[int, TrackState] = {}
    seen_students = set()

    suspicious_events = []
    detected_objects = set()
    mediapipe_flagged = False
    stage2_detected = False

    notify_config, notify_issue = _load_email_config()
    notify_on_event = _env_bool("NOTIFY_ON_EVENT", True)
    notify_on_any = _env_bool("NOTIFY_ON_ANY", True)
    notifications = {
        "enabled": bool(notify_config),
        "issue": notify_issue,
        "event_emails_sent": 0,
        "summary_email_sent": False,
        "errors": [],
    }

    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            "MediaPipe 'solutions' not available. Use a supported Python version (3.9-3.12) "
            "or install a compatible mediapipe wheel."
        )

    mp_holistic = mp.solutions.holistic
    try:
        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            refine_face_landmarks=True,
            enable_segmentation=False,
        )
    except TypeError:
        # Older MediaPipe builds may not support refine_face_landmarks.
        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
        )

    frame_index = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if detection_interval > 0 and frame_index % detection_interval == 0:
            if pose_yolo is not None:
                pose_used = True
                detections = []
                for det in pose_yolo.predict(frame):
                    bbox = clamp_bbox(det["bbox"], width, height)
                    if bbox is not None:
                        detections.append(bbox)
            else:
                detections = detect_students(frame, hog)
        else:
            detections = []

        tracks = tracker.update(detections)

        # Remove state for vanished tracks
        for track_id in list(track_states.keys()):
            if track_id not in tracks:
                track_states.pop(track_id, None)

        for track_id, bbox in tracks.items():
            seen_students.add(track_id)
            if track_id not in track_states:
                track_states[track_id] = TrackState(window_size)

            bbox = pad_bbox(bbox, width, height, pad_ratio=bbox_padding) if bbox_padding > 0 else clamp_bbox(bbox, width, height)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            results = holistic.process(crop_rgb)

            feature_output = compute_feature_vector(
                results,
                track_states[track_id],
                fps=fps,
                width=crop.shape[1],
                height=crop.shape[0],
                gaze_threshold_deg=gaze_threshold_deg,
            )

            label = "unknown"
            debug = {}
            if feature_output is not None:
                features, debug = feature_output
                try:
                    classifier_used = True
                    label = classifier.predict(features)
                except Exception:
                    label = "unknown"

            state = track_states[track_id]
            state.label_history.append(label)
            smoothed_label = majority_vote(list(state.label_history))
            if smoothed_label in ("suspicious", "cheating"):
                mediapipe_flagged = True

            detections_stage2 = []
            verified_by_cheat = False
            if cheat_yolo is not None and smoothed_label in ("suspicious", "cheating"):
                stage2_used = True
                detections_stage2 = cheat_yolo.predict(crop)
                if detections_stage2:
                    stage2_detected = True
                    detected_objects.update(d["class"] for d in detections_stage2)
                    verified_by_cheat = True

            should_log = (
                smoothed_label in ("suspicious", "cheating")
                and verified_by_cheat
                and (
                    state.last_label not in ("suspicious", "cheating")
                    or frame_index - state.last_event_frame >= event_cooldown_frames
                )
            )

            # Annotation: student bbox and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label_text = f"Student {track_id} | {smoothed_label}"
            cv2.putText(
                frame,
                label_text,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 0),
                2,
                )

            if should_log:
                snapshot_filename = _save_event_snapshot(
                    frame,
                    results_dir=results_dir,
                    base_name=base_name,
                    frame_index=frame_index,
                    track_id=track_id,
                )
                suspicious_events.append(
                    {
                        "student_id": int(track_id),
                        "frame": int(frame_index),
                        "timestamp": float(frame_index / max(fps, 1.0)),
                        "behavior": smoothed_label,
                        "objects": [d["class"] for d in detections_stage2],
                        "snapshot": snapshot_filename,
                    }
                )
                state.last_event_frame = frame_index

                if notify_config and notify_on_event:
                    attachment_path = (
                        os.path.join(results_dir, snapshot_filename) if snapshot_filename else None
                    )
                    subject = f"Suspicious event: Student {track_id}"
                    body = (
                        "A suspicious event was detected.\n\n"
                        f"Student ID: {track_id}\n"
                        f"Frame: {frame_index}\n"
                        f"Timestamp: {frame_index / max(fps, 1.0):.2f}s\n"
                        f"Behavior: {smoothed_label}\n"
                        f"Objects: {', '.join([d['class'] for d in detections_stage2]) or 'None'}\n"
                    )
                    ok, err = _send_email(
                        notify_config,
                        subject=subject,
                        body=body,
                        attachment_path=attachment_path,
                    )
                    if ok:
                        notifications["event_emails_sent"] += 1
                    else:
                        notifications["errors"].append(err or "Unknown email error")

            state.last_label = smoothed_label

            # Optional debug info
            if debug.get("gaze_angle") is not None:
                gaze_text = f"gaze: {debug['gaze_angle']:.1f}"
                cv2.putText(
                    frame,
                    gaze_text,
                    (x1, min(height - 5, y2 + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (50, 180, 255),
                    1,
                )

            if angles_writer is not None and debug.get("pitch") is not None:
                angles_writer.writerow(
                    [
                        int(track_id),
                        int(frame_index),
                        float(frame_index / max(fps, 1.0)),
                        float(debug.get("pitch", 0.0)),
                        float(debug.get("yaw", 0.0)),
                        float(debug.get("roll", 0.0)),
                        float(debug.get("gaze_angle", 0.0)),
                        float(debug.get("shoulder_angle", 0.0)),
                        float(debug.get("torso_rotation", 0.0)),
                        float(debug.get("body_lean", 0.0)),
                    ]
                )

        if writer is not None:
            writer.write(frame)

        frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()
    if angles_csv_file is not None:
        angles_csv_file.close()
    holistic.close()
    if output_path:
        _transcode_for_browser(output_path)

    total_time = time.time() - start_time

    if notify_config and notify_on_any and (mediapipe_flagged or stage2_detected or suspicious_events):
        subject = "Detection summary"
        body = (
            "Analysis completed with detections.\n\n"
            f"Suspicious events: {len(suspicious_events)}\n"
            f"MediaPipe flagged behavior: {'Yes' if mediapipe_flagged else 'No'}\n"
            f"Stage-2 objects detected: {'Yes' if stage2_detected else 'No'}\n"
            f"Objects: {', '.join(sorted(detected_objects)) or 'None'}\n"
        )
        ok, err = _send_email(notify_config, subject=subject, body=body)
        if ok:
            notifications["summary_email_sent"] = True
        else:
            notifications["errors"].append(err or "Unknown email error")

    return {
        "total_frames": frame_index,
        "number_of_students_detected": len(seen_students),
        "suspicious_events": suspicious_events,
        "detected_objects": sorted(detected_objects),
        "timestamps": [event["timestamp"] for event in suspicious_events],
        "processing_time_sec": total_time,
        "angles_csv": os.path.basename(angles_csv_path) if angles_csv_path else None,
        "stage2_enabled": bool(cheat_yolo),
        "pose_used": pose_used,
        "classifier_used": classifier_used,
        "stage2_used": stage2_used,
        "all_models_used": pose_used and classifier_used and stage2_used,
        "notifications": notifications,
    }
