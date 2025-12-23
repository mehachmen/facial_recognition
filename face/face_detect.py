import cv2
import dlib
import numpy as np
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
shape_predictor_path = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"

if not shape_predictor_path.exists():
    raise FileNotFoundError(f"Файл модели не найден: {shape_predictor_path}")

shape_predictor = dlib.shape_predictor(str(shape_predictor_path))
detector = dlib.get_frontal_face_detector()

def load_image(path: Path) -> tuple:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Невозможно открыть изображение {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, np.ascontiguousarray(rgb, dtype=np.uint8)

def detect_faces(rgb: np.ndarray, upsample_num_times: int = 1) -> list:
    return detector(rgb, upsample_num_times)

def get_landmarks(rgb: np.ndarray, rect) -> dlib.full_object_detection:
    return shape_predictor(rgb, rect)

