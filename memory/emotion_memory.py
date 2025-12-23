from collections import deque
from datetime import datetime

class EmotionMemory:
    def __init__(self, max_length=50):
        # Stores last N emotions
        self.memory = deque(maxlen=max_length)

    def add(self, emotion):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.memory.append({
            "time": timestamp,
            "emotion": emotion
        })

    def get_recent(self, n=5):
        return list(self.memory)[-n:]

    def dominant_emotion(self):
        if not self.memory:
            return "neutral"

        count = {}
        for item in self.memory:
            emo = item["emotion"]
            count[emo] = count.get(emo, 0) + 1

        return max(count, key=count.get)

    def emotional_state(self):
        """
        High-level interpretation (agentic reasoning)
        """
        dominant = self.dominant_emotion()

        if dominant in ["sad", "angry", "fear", "disgust"]:
            return "distressed"
        elif dominant in ["happy", "surprise"]:
            return "positive"
        else:
            return "neutral"
