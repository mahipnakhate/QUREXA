import os
import pandas as pd
import numpy as np
from PIL import Image

# Paths
CSV_PATH = "datasets/fer2013.csv"
OUTPUT_DIR = "datasets/FER2013"

# Emotion mapping (FER2013 standard)
emotion_map = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

# Create folders
for split in ["train", "test"]:
    for emotion in emotion_map.values():
        os.makedirs(os.path.join(OUTPUT_DIR, split, emotion), exist_ok=True)

# Load CSV
data = pd.read_csv(CSV_PATH)

train_count = 0
test_count = 0

for idx, row in data.iterrows():
    emotion = emotion_map[row["emotion"]]
    pixels = np.array(row["pixels"].split(), dtype=np.uint8)
    image = pixels.reshape(48, 48)

    img = Image.fromarray(image).convert("RGB")

    if row["Usage"] == "Training":
        filename = f"img_{train_count}.jpg"
        path = os.path.join(OUTPUT_DIR, "train", emotion, filename)
        train_count += 1
    elif row["Usage"] == "PublicTest":
        filename = f"img_{test_count}.jpg"
        path = os.path.join(OUTPUT_DIR, "test", emotion, filename)
        test_count += 1
    else:
        continue

    img.save(path)

print("✅ FER2013 CSV converted to images successfully!")
