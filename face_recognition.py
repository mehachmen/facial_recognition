import numpy as np

class FaceRecognizer:
    def __init__(self, face_db, threshold: float = 0.6):
        self.face_db = face_db
        self.threshold = threshold

    def recognize(self, new_embedding):
        best_name = "Unknown"
        best_distance = 999

        for name, embeddings in self.face_db.db.items():
            for emb in embeddings:
                dist = np.linalg.norm(new_embedding - emb)
                if dist < best_distance:
                    best_distance = dist
                    best_name = name

        if best_distance > self.threshold:
            return "Unknown", best_distance

        return best_name, best_distance
