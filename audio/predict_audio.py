import numpy as np
from tensorflow.keras.models import load_model
from audio.audio_features import extract_features

emotions = [
    "neutral", "calm", "happy", "sad",
    "angry", "fear", "disgust", "surprise"
]

model = load_model("audio/audio_emotion_model.h5")

def predict_emotion(file_path):
    features = extract_features(file_path)
    features = features.reshape(1, -1)
    prediction = model.predict(features)
    return EMOTIONS[np.argmax(prediction)]


test_file = "audio/ravdess/Actor_01/03-01-05-01-01-01-01.wav"
print("🎧 Predicted Emotion:", predict_emotion(test_file))
