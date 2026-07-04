import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()

dataset_path = "dataset/Chandra"

faces = []
labels = []

for image_name in os.listdir(dataset_path):

    image_path = os.path.join(dataset_path, image_name)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    faces.append(image)
    labels.append(1)

recognizer.train(faces, np.array(labels))

recognizer.save("trainer.yml")

print("Model trained successfully!")