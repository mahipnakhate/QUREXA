import random

# -----------------------------
# EMPATHETIC RESPONSE BANK
# -----------------------------
RESPONSES = {
    "happy": [
        "I'm really glad to see you feeling happy 😊",
        "Your positive energy is shining today!",
        "Keep smiling — you deserve this moment 🌟"
    ],

    "sad": [
        "I'm here with you. You don’t have to go through this alone 🤍",
        "It’s okay to feel sad sometimes. Take a deep breath.",
        "Would you like to talk about what’s bothering you?"
    ],

    "angry": [
        "I can sense some frustration. Let’s slow down together.",
        "Take a deep breath with me — this feeling will pass.",
        "Your emotions are valid. Let’s calm the moment."
    ],

    "fear": [
        "You’re safe right now. I’m here with you.",
        "It’s okay to feel afraid — let’s focus on the present.",
        "Try grounding yourself with slow breathing."
    ],

    "disgust": [
        "That seems uncomfortable. Let’s redirect your thoughts.",
        "You don’t have to hold onto this feeling.",
        "Try focusing on something neutral around you."
    ],

    "surprise": [
        "That was unexpected! Take a moment to process it.",
        "Sudden emotions can feel intense — pause and breathe.",
        "Let’s ground ourselves together."
    ],

    "neutral": [
        "I’m here with you whenever you need me.",
        "How are you feeling right now?",
        "Let’s check in with your thoughts."
    ]
}

# -----------------------------
# RESPONSE FUNCTION
# -----------------------------
def generate_response(emotion_state):
    """
    Returns a supportive mental health response
    based on emotional state
    """
    if emotion_state not in RESPONSES:
        emotion_state = "neutral"

    return random.choice(RESPONSES[emotion_state])
