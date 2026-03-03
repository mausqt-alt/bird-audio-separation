import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


stem_dir = Path("stems/test")
stems = sorted(stem_dir.glob("stem_*.wav"))

for p in stems:
    y, sr = librosa.load(p, sr=None)
    plt.figure(figsize=(8,3))
    S = librosa.amplitude_to_db(abs(librosa.stft(y)), ref=np.max)
    librosa.display.specshow(S, sr=sr, x_axis='time', y_axis='hz')
    plt.title(p.name)
    plt.colorbar()
    plt.tight_layout()
    plt.show()
