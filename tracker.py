import math
from typing import Dict, List, Tuple

import numpy as np


class CentroidTracker:
    """Lightweight centroid tracker for persistent student IDs."""

    def __init__(
        self,
        max_disappeared: int = 30,
        max_distance: float = 80.0,
    ) -> None:
        self.next_object_id = 0
        self.objects: Dict[int, Tuple[int, int, int, int]] = {}
        self.centroids: Dict[int, Tuple[float, float]] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, bbox: Tuple[int, int, int, int]) -> None:
        self.objects[self.next_object_id] = bbox
        self.centroids[self.next_object_id] = self._centroid_from_bbox(bbox)
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id: int) -> None:
        self.objects.pop(object_id, None)
        self.centroids.pop(object_id, None)
        self.disappeared.pop(object_id, None)

    def update(self, rects: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return dict(self.objects)

        input_centroids = np.zeros((len(rects), 2), dtype="float")
        for i, bbox in enumerate(rects):
            input_centroids[i] = self._centroid_from_bbox(bbox)

        if len(self.objects) == 0:
            for bbox in rects:
                self.register(bbox)
            return dict(self.objects)

        object_ids = list(self.centroids.keys())
        object_centroids = np.array(list(self.centroids.values()))

        distances = self._compute_distances(object_centroids, input_centroids)
        rows = distances.min(axis=1).argsort()
        cols = distances.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if distances[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = rects[col]
            self.centroids[object_id] = input_centroids[col]
            self.disappeared[object_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(distances.shape[0])).difference(used_rows)
        unused_cols = set(range(distances.shape[1])).difference(used_cols)

        if distances.shape[0] >= distances.shape[1]:
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
        else:
            for col in unused_cols:
                self.register(rects[col])

        return dict(self.objects)

    @staticmethod
    def _centroid_from_bbox(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _compute_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Euclidean distance matrix between centroids.
        diff = a[:, None, :] - b[None, :, :]
        return np.sqrt((diff ** 2).sum(axis=2))


class TrackState:
    """Per-student state container."""

    def __init__(self, window_size: int) -> None:
        from collections import deque

        self.feature_buffer = {
            "head_pitch": deque(maxlen=window_size),
            "head_yaw": deque(maxlen=window_size),
            "hand_velocity": deque(maxlen=window_size),
        }
        self.label_history = deque(maxlen=7)
        self.gaze_duration_frames = 0
        self.prev_wrist = None
        self.prev_velocity = 0.0
        self.last_event_frame = -10**9
        self.last_label = "unknown"

    def reset_gaze(self) -> None:
        self.gaze_duration_frames = 0
