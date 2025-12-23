import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("vision/face_emotion_model.h5")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    "vision/haarcascade_frontalface_default.xml"
)

# Emotion labels (IMPORTANT ORDER)
emotion_labels = [
    "Angry", "Disgusted", "Fearful",
    "Happy", "Neutral", "Sad", "Surprised"
]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]          # grayscale
        face = cv2.resize(face, (64, 64)) # model input size
        face = face / 255.0
        face = np.reshape(face, (1, 64, 64, 1))  # RGB input


        preds = model.predict(face, verbose=0)
        emotion = emotion_labels[np.argmax(preds)]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("QUREXA – Vision Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
