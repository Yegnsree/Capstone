import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

dataset_path = "dataset"
data = {}

for person in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    images = os.listdir(person_path)

    if len(images) == 0:
        continue

    # 👉 take only first image
    img_path = os.path.join(person_path, images[0])

    image = cv2.imread(img_path)

    if image is None:
        continue

    faces = app.get(image)

    if len(faces) == 0:
        continue

    emb = faces[0].embedding
    emb = emb / np.linalg.norm(emb)

    data[person] = emb

    print(f"✅ {person} embedding created")

with open("embeddings.pickle", "wb") as f:
    pickle.dump(data, f)

print("🔥 Embeddings generated successfully!")