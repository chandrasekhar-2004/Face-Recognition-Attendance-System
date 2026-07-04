import cv2
import os

# Load the face detector
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Folder to save face images
dataset_path = "dataset/Chandra"
os.makedirs(dataset_path, exist_ok=True)

# Open the webcam
cap = cv2.VideoCapture(0)

# Image counter
count = 0

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Loop through each detected face
    for (x, y, w, h) in faces:

        count += 1

        # Crop the face
        face = gray[y:y+h, x:x+w]

        # Save the face image
        filename = os.path.join(dataset_path, f"img{count}.jpg")
        cv2.imwrite(filename, face)

        # Draw rectangle around the face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show image count
        cv2.putText(
            frame,
            f"Images: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # Show the webcam
    cv2.imshow("Collecting Faces", frame)

    # Stop after 100 images or when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 100:
        break

# Release the webcam
cap.release()
cv2.destroyAllWindows()

print("Dataset collection completed!")