def fuse_emotions(face_emotion, audio_emotion,
                  vision_weight=0.6, audio_weight=0.4):
    """
    Rule-based emotion fusion
    """

    # If both agree → perfect
    if face_emotion == audio_emotion:
        return face_emotion

    # Vision gets more priority
    if vision_weight >= audio_weight:
        return face_emotion
    else:
        return audio_emotion
