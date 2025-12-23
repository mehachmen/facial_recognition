import cv2
from pathlib import Path
from face.video_proc import process_video
from face.face_detect import load_image, detect_faces, get_landmarks
from face.face_embedding import get_embedding
from face.face_db import FaceDB
from face_recognition import FaceRecognizer

face_db = FaceDB()
face_recognizer = FaceRecognizer(face_db)

def process_photo(path: str):
    print("\n=== ОБРАБОТКА ФОТО ===")

    img, rgb = load_image(Path(path))
    rects = detect_faces(rgb, 2)

    if len(rects) == 0:
        print("Лицо не найдено")
        return

    for rect in rects:
        shape = get_landmarks(rgb, rect)
        embedding = get_embedding(rgb, shape)

        name, dist = face_recognizer.recognize(embedding)
        print(f"Распознано как: {name} (dist={dist:.3f})")

        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def add_face_to_db(path: str):
    print("\n=== ДОБАВЛЕНИЕ ЛИЦА В БАЗУ ===")

    img, rgb = load_image(Path(path))
    rects = detect_faces(rgb, 2)

    if len(rects) == 0:
        print("Лицо не найдено")
        return

    print(f"Найдено лиц: {len(rects)}")

    for i, rect in enumerate(rects):
        print(f"\n--- Лицо #{i+1} ---")
        shape = get_landmarks(rgb, rect)
        embedding = get_embedding(rgb, shape)

        name = input(f"Введите имя для лица #{i+1}: ").strip()
        face_db.add_face(name, embedding)
        print(f"Лицо #{i+1} сохранено под именем: {name}")

def show_saved_faces():
    print("\n=== СОХРАНЕННЫЕ ЛИЦА ===")
    names = face_db.get_all_names()
    if not names:
        print("В базе данных нет сохраненных лиц.")
    else:
        print("Список сохраненных лиц:")
        for i, name in enumerate(names, start=1):
            print(f"{i}. {name}")

def remove_face_from_db():
    print("\n=== УДАЛЕНИЕ ЛИЦА ИЗ БАЗЫ ===")
    names = face_db.get_all_names()
    if not names:
        print("В базе данных нет сохраненных лиц.")
        return
    print("Список сохраненных лиц:")
    for i, name in enumerate(names, start=1):
        print(f"{i}. {name}")
    try:
        choice = int(input("Введите номер лица для удаления (0 для отмены): ").strip())
        if choice == 0:
            return
        if 1 <= choice <= len(names):
            name = names[choice - 1]
            if face_db.remove_face(name):
                print(f"Лицо '{name}' удалено из базы данных.")
            else:
                print(f"Ошибка при удалении лица '{name}'.")
        else:
            print("Неверный номер.")
    except ValueError:
        print("Ошибка ввода. Пожалуйста, введите число.")

def main():
    while True:
        print("\n====== МЕНЮ ======")
        print("1 — обработать фото")
        print("2 — обработать видео")
        print("3 — добавить лицо в базу данных")
        print("4 — показать сохраненные лица")
        print("5 — удалить лицо из базы данных")
        print("0 — выйти")

        choice = input("Выбор: ").strip()

        if choice == "1":
            path = input("Введите путь к фото: ").strip()
            process_photo(path)

        elif choice == "2":
            path = input("Введите путь к видео: ").strip()
            process_video(path, face_recognizer)

        elif choice == "3":
            path = input("Введите путь к фото: ").strip()
            add_face_to_db(path)

        elif choice == "4":
            show_saved_faces()

        elif choice == "5":
            remove_face_from_db()

        elif choice == "0":
            print("Выход.")
            break

        else:
            print("Неверный выбор.")

if __name__ == "__main__":
    main()
