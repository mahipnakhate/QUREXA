import streamlit as st
import cv2
import time

from memory.emotion_memory import EmotionMemory
from vision.predict_face import detect_face_emotion_from_frame
from audio.live_audio_emotion import predict_live_emotion
from fusion.emotion_fusion import fuse_emotions
from companion.response_engine import generate_response

# ---------------- STREAMLIT CONFIG ----------------
st.set_page_config(page_title="QUREXA", layout="centered")

st.title("🧠 QUREXA – Mental Health Companion")
st.caption("Real-time Vision + Audio Emotion Detection")

# ---------------- SESSION STATE ----------------
if "running" not in st.session_state:
    st.session_state.running = False

# ---------------- START / STOP ----------------
col1, col2 = st.columns(2)

with col1:
    if st.button("▶ Start QUREXA"):
        st.session_state.running = True

with col2:
    if st.button("⏹ Stop"):
        st.session_state.running = False

# ---------------- PLACEHOLDERS ----------------
video_placeholder = st.empty()
status_placeholder = st.empty()
response_placeholder = st.empty()

# ---------------- MEMORY ----------------
emotion_memory = EmotionMemory(max_length=50)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

last_audio_time = 0
audio_interval = 5
audio_emotion = "neutral"
audio_conf = 0.4

# ---------------- MAIN LOOP ----------------
while st.session_state.running:
    ret, frame = cap.read()
    if not ret:
        st.error("Camera not accessible")
        break

    # Face emotion
    face_emotion = detect_face_emotion_from_frame(frame)

    # Audio emotion every 5 sec
    current_time = time.time()
    if current_time - last_audio_time >= audio_interval:
        audio_emotion, audio_conf = predict_live_emotion(return_conf=True)
        last_audio_time = current_time
        emotion_memory.add(face_emotion)

    # Fusion
    final_emotion = fuse_emotions(
        face_emotion,
        audio_emotion,
        vision_weight=0.6,
        audio_weight=audio_conf
    )

    state = emotion_memory.emotional_state()
    response = generate_response(state)

    # ---------------- DISPLAY ----------------
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    video_placeholder.image(frame, channels="RGB")

    status_placeholder.markdown(
        f"""
        **Face Emotion:** {face_emotion}  
        **Audio Emotion:** {audio_emotion}  
        **Final Emotion:** {final_emotion}  
        **Emotional State:** {state}
        """
    )

    response_placeholder.success(f"💬 QUREXA: {response}")

# ---------------- CLEANUP ----------------
cap.release()





