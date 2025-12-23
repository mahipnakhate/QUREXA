import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from audio.audio_features import extract_features

DATASET_PATH = "audio/ravdess"

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}

X, y = [], []

for actor in os.listdir(DATASET_PATH):
    actor_path = os.path.join(DATASET_PATH, actor)
    for file in os.listdir(actor_path):
        emotion_code = file.split("-")[2]
        emotion = emotion_map.get(emotion_code)

        if emotion:
            features = extract_features(os.path.join(actor_path, file))
            X.append(features)
            y.append(emotion)

X = np.array(X)
y = LabelEncoder().fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation="relu", input_shape=(X.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(8, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=30)

model.save("audio/audio_emotion_model.h5")
print("✅ Audio model trained successfully")
