import pandas as pd
import numpy as np

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

def load_fer2013(csv_path):
    data = pd.read_csv(csv_path)

    images = []
    labels = []

    for i, row in data.iterrows():
        pixels = np.array(row['pixels'].split(), dtype='float32')
        image = pixels.reshape(48, 48, 1)
        images.append(image)
        labels.append(row['emotion'])

    images = np.array(images) / 255.0
    labels = np.array(labels)

    print("✅ FER2013 Loaded")
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

    return images, labels


if __name__ == "__main__":
    load_fer2013("vision/datasets/fer2013.csv")
