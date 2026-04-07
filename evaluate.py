import os
import cv2
from recognize import recognize_face

dataset_path = "dataset"

total = 0
correct = 0

print("Evaluating system...\n")

# Test known students
for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        predicted_name, score = recognize_face(img)

        total += 1

        if predicted_name == person:
            correct += 1
        else:
            print(f"Wrong prediction: {person} → Predicted: {predicted_name}")

accuracy = (correct / total) * 100

print("\nTotal samples:", total)
print("Correct predictions:", correct)
print("Accuracy: {:.2f}%".format(accuracy))