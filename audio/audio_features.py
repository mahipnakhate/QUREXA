import sounddevice as sd
import numpy as np
import librosa
from scipy.io.wavfile import write

def record_audio(filename="live.wav", duration=3, sr=22050):
    print("🎙️ Speak now...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    write(filename, sr, audio)
    print("✅ Recording saved")

def extract_features(file_path, n_mfcc=40):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)
