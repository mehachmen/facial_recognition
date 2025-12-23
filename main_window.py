import sys
import cv2
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QPushButton, QLabel, QWidget, QFileDialog, QMessageBox, QListWidget, QInputDialog, QHBoxLayout)
from PyQt6.QtGui import QPixmap, QImage
from face.video_proc import process_video
from face.face_detect import load_image, detect_faces, get_landmarks
from face.face_embedding import get_embedding
from face.face_db import FaceDB
from face_recognition import FaceRecognizer

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QHBoxLayout()
        self.central_widget.setLayout(self.layout)

        # Левая панель с кнопками
        self.left_panel = QWidget()
        self.left_layout = QVBoxLayout()
        self.left_panel.setLayout(self.left_layout)

        self.label = QLabel("Выберите:")
        self.left_layout.addWidget(self.label)

        self.process_photo_button: QPushButton = QPushButton("Обработать фото")
        self.process_photo_button.clicked.connect(self.process_photo)
        self.left_layout.addWidget(self.process_photo_button)

        self.statusBar().showMessage("Обработка...")

        self.process_video_button: QPushButton = QPushButton("Обработать видео")
        self.process_video_button.clicked.connect(self.process_video)
        self.left_layout.addWidget(self.process_video_button)

        self.add_face_button: QPushButton = QPushButton("Запомнить лицо")
        self.add_face_button.clicked.connect(self.add_face_to_db)
        self.left_layout.addWidget(self.add_face_button)

        self.show_faces_button: QPushButton = QPushButton("Показать сохраненные лица")
        self.show_faces_button.clicked.connect(self.show_saved_faces)
        self.left_layout.addWidget(self.show_faces_button)

        self.remove_face_button: QPushButton = QPushButton("Забыть лицо")
        self.remove_face_button.clicked.connect(self.remove_face_from_db)
        self.left_layout.addWidget(self.remove_face_button)

        self.faces_list = QListWidget()
        self.left_layout.addWidget(self.faces_list)

        self.description = QLabel(
            "★ Программа распознавания лиц ★\n"
            "* Фото (только .jpg)\n"
            "* Видео (только .mp4) (Звука нет тк мне никто не заплатил) (Скорость может себя странно вести)\n"
            "* Для закрытия видео - ESC \n"
            "* Пишите на английском для запоминания лица\n"
            "* Для лучшей обработки загружайте фото/видео в нормальном качестве и с хорошим освещением!\n" ""

        )
        self.description.setWordWrap(True)
        self.left_layout.insertWidget(0, self.description)

        self.statusBar().showMessage("Готово")

        # Правая панель для отображения изображений
        self.right_panel = QWidget()
        self.right_layout = QVBoxLayout()
        self.right_panel.setLayout(self.right_layout)

        self.image_label = QLabel()
        self.right_layout.addWidget(self.image_label)

        self.image_label.setScaledContents(True)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.layout.addWidget(self.left_panel)
        self.layout.addWidget(self.right_panel)

        self.face_db = FaceDB()
        self.face_recognizer = FaceRecognizer(self.face_db)

        self.statusBar().showMessage("Готово")
        self.process_photo_button.setToolTip("Распознать лица на изображении")
        self.process_video_button.setToolTip("Распознавание лиц в видео")
        self.add_face_button.setToolTip("Добавить новое лицо в базу")
        self.show_faces_button.setToolTip("Показать сохранённые лица")
        self.remove_face_button.setToolTip("Удалить лицо из базы")


    def process_photo(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите фото", "", "Images (*.png *.xpm *.jpg *.jpeg)")
        if file_path:
            try:
                img, rgb = load_image(Path(file_path))
                rects = detect_faces(rgb, 2)

                if len(rects) == 0:
                    QMessageBox.warning(self, "Ошибка", "Лицо не найдено")
                    return

                for rect in rects:
                    shape = get_landmarks(rgb, rect)
                    embedding = get_embedding(rgb, shape)

                    name, dist = self.face_recognizer.recognize(embedding)
                    print(f"Распознано как: {name} (dist={dist:.3f})")

                    x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                self.display_image(img)

            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Произошла ошибка: {e}")

    def process_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите видео", "", "Videos (*.mp4 *.avi *.mkv)")
        if file_path:
            try:
                process_video(file_path, self.face_recognizer)
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Произошла ошибка: {e}")

    def add_face_to_db(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Выберите фото", "", "Images (*.png *.xpm *.jpg *.jpeg)")
        if file_path:
            try:
                img, rgb = load_image(Path(file_path))
                rects = detect_faces(rgb, 2)

                if len(rects) == 0:
                    QMessageBox.warning(self, "Ошибка", "Лицо не найдено")
                    return

                name, ok = QInputDialog.getText(self, "Добавление лица", "Введите имя для лица:")
                if ok and name:
                    for rect in rects:
                        shape = get_landmarks(rgb, rect)
                        embedding = get_embedding(rgb, shape)
                        self.face_db.add_face(name, embedding)
                    QMessageBox.information(self, "Запомнил!", f"Лицо сохранено под именем: {name}")

            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Произошла ошибка: {e}")

    def show_saved_faces(self):
        self.faces_list.clear()
        names = self.face_db.get_all_names()
        if not names:
            QMessageBox.information(self, "Информация", "В базе данных нет сохраненных лиц")
        else:
            self.faces_list.addItems(names)

    def remove_face_from_db(self):
        selected_items = self.faces_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "Ошибка", "Выберите лицо для удаления")
            return

        name = selected_items[0].text()
        if self.face_db.remove_face(name):
            QMessageBox.information(self, "Успех", f"Лицо '{name}' удалено из базы данных")
            self.show_saved_faces()
        else:
            QMessageBox.warning(self, "Ошибка", f"Ошибка при удалении лица '{name}'")

    def display_image(self, img):
        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.image_label.setPixmap(pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
