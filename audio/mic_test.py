import sounddevice as sd
import numpy as np

duration = 3  # seconds
fs = 44100

print("Recording...")
audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
sd.wait()
print("Recording complete!")

print("Audio shape:", audio.shape)
