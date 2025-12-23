import cv2
import numpy as np
from typing import Tuple, Optional
import dlib

def _get_eye_centers(shape):
    # Возвращает (left_eye_center, right_eye_center) как numpy.array(dtype=float32)
    # shape - dlib.full_object_detection (68 точек)

    # индексы точек глаз в 68-point модели: левый 36-41, правый 42-47
    left_pts = [(shape.part(i).x, shape.part(i).y) for i in range(36, 42)]
    right_pts = [(shape.part(i).x, shape.part(i).y) for i in range(42, 48)]

    left = np.array(left_pts, dtype=np.float32)
    right = np.array(right_pts, dtype=np.float32)

    left_center = left.mean(axis=0)   # shape (2,)
    right_center = right.mean(axis=0)

    return left_center, right_center


def _normalize_output_size(output_size):
    #Возвращает (w,h) из int или tuple
    if isinstance(output_size, (tuple, list)):
        if len(output_size) == 2:
            return int(output_size[0]), int(output_size[1])
        raise ValueError("output_size tuple must be (w,h)")
    elif isinstance(output_size, int):
        return output_size, output_size
    else:
        raise ValueError("output_size must be int or (w,h) tuple")


def normalize_face(rgb: np.ndarray,
                   shape: dlib.full_object_detection,
                   output_size: Optional[Tuple[int,int]] = (150, 150),
                   eye_y_offset_ratio: float = 0.35) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:

    # Выравнивает лицо по глазам и вернуть (aligned_rgb, M).
    # - rgb: исходное изображение в RGB uint8
    # - shape: dlib.full_object_detection для этого лица
    # - output_size: int или (w,h). По умолчанию (150,150)
    # - eye_y_offset_ratio: вертикальный сдвиг глаз в итоговом кадре (пример: 0.35)Возвращает (aligned_rgb (RGB uint8) или None, transform_matrix M или None).

    try:
        # корректирует output_size
        out_w, out_h = _normalize_output_size(output_size)

        # centres eyes
        left_eye, right_eye = _get_eye_centers(shape)  # numpy float32 arrays (x,y)
        # направление между центрами глаз
        eye_dir = right_eye - left_eye
        angle = np.degrees(np.arctan2(float(eye_dir[1]), float(eye_dir[0])))

        # центр между глазами - как float, затем в int для cv2
        eyes_center_f = (left_eye + right_eye) / 2.0
        eyes_center = (int(round(float(eyes_center_f[0]))), int(round(float(eyes_center_f[1]))))

        # поворачивает изображение чтобы линия глаз была горизонтальна
        M_rot = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        rotated = cv2.warpAffine(rgb, M_rot, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR)

        # после поворота нужно найти новую bbox лица
        # получает координаты ключевых точек на rotated: применим M_rot к каждой точке shape.part(i)
        pts = np.array([[shape.part(i).x, shape.part(i).y, 1.0] for i in range(68)], dtype=np.float32)  # (68,3)
        pts_rot = (M_rot @ pts.T).T  # (68,2)

        xs = pts_rot[:, 0]
        ys = pts_rot[:, 1]
        x1, x2 = int(np.min(xs)), int(np.max(xs))
        y1, y2 = int(np.min(ys)), int(np.max(ys))

        # небольшой padding вокруг bbox
        w = x2 - x1
        h = y2 - y1
        pad_x = max(5, int(0.25 * w))
        pad_y = max(5, int(0.25 * h))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(rotated.shape[1], x2 + pad_x)
        y2 = min(rotated.shape[0], y2 + pad_y)

        # обрезание
        cropped = rotated[y1:y2, x1:x2]
        if cropped.size == 0 or cropped.shape[0] == 0 or cropped.shape[1] == 0:
            return None, None

        # масштабирует кроп в нужный размер (out_w, out_h)
        aligned = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        # составляет общую аффинную матрицу которая переводит координаты исходного rgb -> aligned
        # M_rot применяет поворот к исходному, затем смещение (x1,y1) и масштаб. Чтобы получить M_full:
        # сначала M_rot (2x3), затем перевод на (-x1, -y1), затем масштаб по (sx, sy)
        # это все как 3 на 3 матрицы:
        M_rot3 = np.vstack([M_rot, [0,0,1]])               # 3x3
        T = np.array([[1,0,-x1],[0,1,-y1],[0,0,1]], dtype=np.float32)
        sx = out_w / float(cropped.shape[1])
        sy = out_h / float(cropped.shape[0])
        S = np.array([[sx,0,0],[0,sy,0],[0,0,1]], dtype=np.float32)
        M_full = (S @ T @ M_rot3)[:2,:]   # финальная 2x3 матрица для warpAffine-style

        return aligned, M_full

    except Exception as exc:
        # безопасный fallback
        # print("normalize_face error:", exc)
        return None, None
