import numpy as np
import pickle
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

with open("embeddings.pickle", "rb") as f:
    data = pickle.load(f)

THRESHOLD = 0.30


def recognize_faces(image):

    faces = app.get(image)

    results = []

    if len(faces) == 0:
        return [("Unknown", None)]

    for face in faces:

        embedding = face.embedding
        embedding = embedding / np.linalg.norm(embedding)

        best_name = "Unknown"
        best_score = -1

        for name, db_embedding in data.items():

            score = np.dot(db_embedding, embedding)

            if score > best_score:
                best_score = score
                best_name = name

        if best_score < THRESHOLD:
            best_name = "Unknown"

        results.append((best_name, best_score))

    return results