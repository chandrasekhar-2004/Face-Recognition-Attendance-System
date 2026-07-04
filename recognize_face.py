import cv2

# Load the face detector
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Create the face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load the trained model
recognizer.read("trainer.yml")

# Open the webcam
cap = cv2.VideoCapture(0)

while True:
    # Read a frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    # Convert frame to grayscale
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

        # Crop the face
        face = gray[y:y+h, x:x+w]

        # Predict the face
        label, confidence = recognizer.predict(face)

        # If confidence is good, display the name
        if confidence < 70:
            name = "Chandra Sekhar G"
        else:
            name = "Unknown"

        # Draw rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Display the name
        cv2.putText(
            frame,
            name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    # Show the webcam
    cv2.imshow("Face Recognition", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam
cap.release()
cv2.destroyAllWindows()