import cv2

print("OpenCV Version:", cv2.__version__)

print("Has CascadeClassifier?",
      hasattr(cv2, "CascadeClassifier"))

print(cv2.CascadeClassifier)