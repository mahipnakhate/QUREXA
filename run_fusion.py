import time
import cv2

from memory.emotion_memory import EmotionMemory
from companion.response_engine import generate_response
from vision.predict_face import detect_face_emotion_from_frame
from audio.live_audio_emotion import predict_live_emotion
from fusion.emotion_fusion import fuse_emotions

print("🚀 QUREXA CONTINUOUS LIVE FUSION STARTED")

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

last_audio_time = 0
audio_interval = 5   # seconds

audio_emotion = "neutral"
audio_conf = 0.4

emotion_memory = EmotionMemory(max_length=50)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ---------------- FACE EMOTION ----------------
    face_emotion = detect_face_emotion_from_frame(frame)

    # ---------------- AUDIO EMOTION (EVERY 5s) ----------------
    current_time = time.time()
    audio_updated = False

    if current_time - last_audio_time >= audio_interval:
        print("\n🎙️ Listening for audio...")
        audio_emotion, audio_conf = predict_live_emotion(return_conf=True)
        last_audio_time = current_time
        audio_updated = True

    # ---------------- FUSION ----------------
    final_emotion = fuse_emotions(
        face_emotion,
        audio_emotion,
        vision_weight=0.6,
        audio_weight=audio_conf
    )

    # ---------------- MEMORY (ONLY WHEN AUDIO UPDATES) ----------------
    if audio_updated:
        emotion_memory.add(final_emotion)

    state = emotion_memory.emotional_state()
    response = generate_response(state)
    
    print("QUREXA:", response)

    # ---------------- DISPLAY ----------------
    cv2.putText(frame, f"Face: {face_emotion}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Audio: {audio_emotion}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    cv2.putText(frame, f"FINAL: {final_emotion}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.putText(frame, f"State: {state}", (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    
    cv2.putText(frame, f"QUREXA: {response}", (10, 180),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (200, 200, 255), 2)
    


    cv2.imshow("QUREXA - LIVE EMOTION FUSION", frame)

    # ---------------- EXIT ----------------
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
