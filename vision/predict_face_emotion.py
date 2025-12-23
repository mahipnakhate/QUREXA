import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load Haarcascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Load your trained face emotion model
# (Change path if your model name is different)
model = load_model("vision/face_emotion_model.h5")

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

def predict_face_emotion():
    cap = cv2.VideoCapture(0)

    face_emotion = "neutral"
    face_conf = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi / 255.0
            roi = roi.reshape(1, 48, 48, 1)

            preds = model.predict(roi, verbose=0)[0]
            idx = np.argmax(preds)

            face_emotion = EMOTIONS[idx]
            face_conf = float(preds[idx])

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(
                frame,
                f"{face_emotion} ({face_conf:.2f})",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,255,0),
                2
            )

        cv2.imshow("QUREXA - Face Emotion Detection", frame)

        # Press Q to capture emotion and exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    return face_emotion, face_conf
