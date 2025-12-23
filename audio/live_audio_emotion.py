import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from tensorflow.keras.models import load_model
from audio.audio_features import extract_features

# ---------------- CONFIG ----------------
EMOTIONS = [
    "neutral", "calm", "happy", "sad",
    "angry", "fear", "disgust", "surprise"
]

model = load_model("audio/audio_emotion_model.h5")

# ---------------- RECORD AUDIO ----------------
def record_audio(filename="live.wav", duration=3, fs=22050):
    print("🎙️ Speak now...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write(filename, fs, audio)
    print("✅ Recording finished")

# ---------------- PREDICT LIVE EMOTION ----------------
def predict_live_emotion(return_conf=False):
    record_audio()

    features = extract_features("live.wav")
    features = features.reshape(1, -1)

    prediction = model.predict(features)[0]
    idx = np.argmax(prediction)

    emotion = EMOTIONS[idx]
    confidence = float(prediction[idx])

    if return_conf:
        return emotion, confidence

    return emotion

# ---------------- TEST ----------------
if __name__ == "__main__":
    emo, conf = predict_live_emotion(return_conf=True)
    print("🎧 Emotion:", emo, "| Confidence:", conf)
