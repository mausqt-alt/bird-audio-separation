from pathlib import Path
import soundfile as sf
import numpy as np

def load(path):
    y, sr = sf.read(path)
    if y.ndim == 2:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr

def mix(signals):
    L = min(len(s) for s in signals)
    out = np.zeros(L, dtype=np.float32)
    for s in signals:
        out += s[:L]
    out = out / (np.max(np.abs(out)) + 1e-12)
    return out

stem_dir = Path("stems/test")
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)

# 👇 Ajusta aquí según decisión
bird_files = ["stem_0.wav"]  # prueba primero solo stem_0
noise_files = ["stem_1.wav", "stem_3.wav", "stem_2.wav"]

bird_signals = []
noise_signals = []

for f in bird_files:
    y, sr = load(stem_dir / f)
    bird_signals.append(y)

for f in noise_files:
    y, sr = load(stem_dir / f)
    noise_signals.append(y)

bird = mix(bird_signals)
noise = mix(noise_signals)

sf.write(out_dir / "Bird.wav", bird, sr)
sf.write(out_dir / "Noise.wav", noise, sr)

print("✅ Bird.wav y Noise.wav generados")
