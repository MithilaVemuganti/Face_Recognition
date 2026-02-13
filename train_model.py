import cv2
import os
import numpy as np

dataset_path = "dataset"

faces = []
labels = []
label_ids = {}
current_id = 0

for root, dirs, files in os.walk(dataset_path):
    for dir_name in dirs:
        label_ids[dir_name] = current_id
        current_id += 1

for person in label_ids:
    person_folder = os.path.join(dataset_path, person)

    for image_name in os.listdir(person_folder):
        image_path = os.path.join(person_folder, image_name)

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        faces.append(img)
        labels.append(label_ids[person])

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

recognizer.save("trainer.yml")

print("Model trained and saved as trainer.yml 🚀")
