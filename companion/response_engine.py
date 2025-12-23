# companion/response_engine.py

def generate_response(emotion_state):
    """
    Rule-based mental health companion responses
    """

    if emotion_state == "happy":
        return "I'm really glad to see you feeling happy 😊 Keep enjoying the moment."

    elif emotion_state == "neutral":
        return "You seem calm right now. I'm here with you if you want to talk."

    elif emotion_state == "sad":
        return "I sense you're feeling low 😔 You're not alone — I'm here to support you."

    elif emotion_state == "fear":
        return "It looks like something might be worrying you. Take a slow breath, you're safe here."

    elif emotion_state == "angry":
        return "I can feel some frustration. Let's pause for a moment and breathe together."

    elif emotion_state == "disgust":
        return "That seems uncomfortable. Want to talk about what's bothering you?"

    elif emotion_state == "surprise":
        return "That was unexpected! How are you feeling about it?"

    else:
        return "I'm here with you, no matter how you're feeling."
