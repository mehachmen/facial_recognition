import cv2
import dlib
import numpy as np
from pathlib import Path

file_path = Path(r"C:\Users\mox\PycharmProjects\facial_recognition\test-img\img2.jpg")

if not file_path.exists():
    print(f"файл {file_path} не найден")
    exit()

print(f"обработка изображения: {file_path.name}")

bgr_image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)

if bgr_image is None:
    print("не удалось открыть изображение")
    exit()

rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
rgb_image = np.ascontiguousarray(rgb_image, dtype=np.uint8)

print(f"тип данных: {rgb_image.dtype}, форма: {rgb_image.shape}")
print(f"C_CONTIGUOUS: {rgb_image.flags['C_CONTIGUOUS']}")

detector = dlib.get_frontal_face_detector()

try:
    faces = detector(rgb_image, 1)
except Exception as e:
    print(f"ошибка при вызове dlib: {e}")
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    faces = detector(gray, 1)

print(f"найдено лиц: {len(faces)}")

for rect in faces:
    x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
    cv2.rectangle(bgr_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imshow("face_recognition", bgr_image)
cv2.waitKey(0)
cv2.destroyAllWindows()



