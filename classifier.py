import os
from typing import List

import joblib
import numpy as np

# Ensure joblib has a writable temp folder for multiprocessing.
_default_joblib_dir = os.path.join(os.getcwd(), ".joblib")
os.environ.setdefault("JOBLIB_TEMP_FOLDER", _default_joblib_dir)
os.makedirs(os.environ["JOBLIB_TEMP_FOLDER"], exist_ok=True)


class BehaviorClassifier:
    """Wrapper around a trained sklearn classifier and label encoder."""

    def __init__(self, model_path: str, encoder_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Behavior classifier not found: {model_path}")
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Label encoder not found: {encoder_path}")

        self.classifier = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)

    def predict(self, features: List[float]) -> str:
        features = np.array(features, dtype="float32").reshape(1, -1)
        prediction = self.classifier.predict(features)
        label = self.label_encoder.inverse_transform(prediction)
        return str(label[0])
