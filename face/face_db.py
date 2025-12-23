import os
import pickle
import numpy as np
from typing import Dict, List

class FaceDB:
    def __init__(self, db_path: str = "face_db.pkl"):
        self.db_path = db_path
        self.db: Dict[str, List[np.ndarray]] = {}
        self.load_db()

    def load_db(self) -> None:
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'rb') as f:
                    self.db = pickle.load(f)
            except Exception as e:
                print(f"Ошибка при загрузке базы данных: {e}")
                self.db = {}

    def save_db(self) -> None:
        try:
            with open(self.db_path, 'wb') as f:
                pickle.dump(self.db, f, protocol=pickle.HIGHEST_PROTOCOL)  # type: ignore
        except Exception as e:
            print(f"Ошибка при сохранении базы данных: {e}")

    def add_face(self, name: str, embedding: np.ndarray) -> None:
        if name in self.db:
            self.db[name].append(embedding)
        else:
            self.db[name] = [embedding]
        self.save_db()

    def get_embeddings(self, name: str) -> List[np.ndarray]:
        return self.db.get(name, [])

    def get_all_names(self) -> List[str]:
        return list(self.db.keys())

    def remove_face(self, name: str) -> bool:
        if name in self.db:
            del self.db[name]
            self.save_db()
            return True
        return False


face_db = FaceDB()
