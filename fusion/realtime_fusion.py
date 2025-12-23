import time

# ---------------------------------------
# Emotion priority (mental-health focused)
# ---------------------------------------
PRIORITY = {
    "angry": 5,
    "fear": 5,
    "sad": 4,
    "disgust": 4,
    "surprise": 3,
    "happy": 2,
    "neutral": 1,
    "calm": 1
}

def normalize_audio_emotion(emotion):
    if emotion == "calm":
        return "neutral"
    return emotion

def fuse_emotions(vision_emotion, audio_emotion):
    audio_emotion = normalize_audio_emotion(audio_emotion)

    if vision_emotion is None:
        return audio_emotion

    if audio_emotion is None:
        return vision_emotion

    v_score = PRIORITY.get(vision_emotion, 1)
    a_score = PRIORITY.get(audio_emotion, 1)

    if v_score >= a_score:
        return vision_emotion
    else:
        return audio_emotion
