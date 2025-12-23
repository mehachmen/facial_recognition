import dlib
import numpy as np
from pathlib import Path
from face.face_angles import normalize_face

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "dlib_face_recognition_resnet_model_v1.dat"
face_rec_model = dlib.face_recognition_model_v1(str(MODEL_PATH))

def get_embedding(rgb, shape, use_normalize=True):
    # Возвращает 128-d embedding для лица.
    # - rgb: исходное RGB uint8 изображение
    # - shape: dlib.full_object_detection (ключевые точки для этого лица)
    # - use_normalize: если True - сначала выравнивается лицо (normalize_face), затем вычисляется embedding
    if use_normalize:
        aligned, M = normalize_face(rgb, shape, output_size=(150, 150))
        if aligned is None:
            face_descriptor = face_rec_model.compute_face_descriptor(rgb, shape)
            return np.array(face_descriptor, dtype=np.float32)

        detector = dlib.get_frontal_face_detector()
        sp = dlib.shape_predictor(str(Path(__file__).resolve().parent.parent / "models" / "shape_predictor_68_face_landmarks.dat"))
        rects = detector(aligned, 1)
        if len(rects) > 0:
            s2 = sp(aligned, rects[0])
            face_descriptor = face_rec_model.compute_face_descriptor(aligned, s2)
            return np.array(face_descriptor, dtype=np.float32)
        else:
            face_descriptor = face_rec_model.compute_face_descriptor(rgb, shape)
            return np.array(face_descriptor, dtype=np.float32)
    else:
        face_descriptor = face_rec_model.compute_face_descriptor(rgb, shape)
        return np.array(face_descriptor, dtype=np.float32)

