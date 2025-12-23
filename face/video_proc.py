import cv2
import dlib
from pathlib import Path
from face.face_detect import detect_faces, get_landmarks
from face.face_embedding import get_embedding


def process_video(video_path: str, face_recognizer, detect_scale=0.20, window_scale=0.6):
    video_path = Path(video_path)

    if not video_path.exists():
        print(f"Видео не найдено: {video_path}")
        return

    print(f"Открыто видео: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Ошибка: не удалось открыть видео")
        return

    frame_count = 0
    last_name = "..."  # чтоб текст не исчезал
    last_dist = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Видео закончено")
            break

        frame_count += 1

        # Все для производительности:
        if frame_count % 2 != 0:
            continue

        small = cv2.resize(frame, (0, 0), fx=detect_scale, fy=detect_scale)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        rects = detect_faces(rgb_small)

        # окно вывода
        show = cv2.resize(
            frame,
            (int(frame.shape[1] * window_scale), int(frame.shape[0] * window_scale))
        )

        for rect in rects:
            # перевод координат в full-resolution
            x1 = int(rect.left() / detect_scale)
            y1 = int(rect.top() / detect_scale)
            x2 = int(rect.right() / detect_scale)
            y2 = int(rect.bottom() / detect_scale)

            rect_full = dlib.rectangle(x1, y1, x2, y2)

            # embedding считает только на каждом четвертом кадре
            if frame_count % 4 == 0:
                rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                shape = get_landmarks(rgb_full, rect_full)
                emb = get_embedding(rgb_full, shape)

                last_name, last_dist = face_recognizer.recognize(emb)

            # подготовка координат для отображения
            sx = sy = window_scale
            X1, Y1 = int(x1 * sx), int(y1 * sy)
            X2, Y2 = int(x2 * sx), int(y2 * sy)

            # квадратики
            cv2.rectangle(show, (X1, Y1), (X2, Y2), (0, 255, 0), 2)
            cv2.putText(show, last_name, (X1, Y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face Recognition Video", show)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
