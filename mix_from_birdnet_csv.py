from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

STEM_DIR = Path(r"stems\test")
BIRDNET_CSV = Path(r"outputs\birdnet_test\BirdNET_CombinedTable.csv")
OUT_DIR = Path("outputs")

# Ajustes clave
MIN_CONF = 0.5          # detecciones consideradas
MIN_COUNT = 4           # mínimo nº detecciones para decir "este stem es pájaro"
STRONG_CONF = 0.85      # o si hay una detección muy fuerte
MAX_BIRD_STEMS = 2      # como mucho 1-2 stems para bird




def load_wav_mono(path: Path):
    y, sr = sf.read(path)
    if y.ndim == 2:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr

def mix(signals):
    if not signals:
        return None
    L = min(len(s) for s in signals)
    out = np.zeros(L, dtype=np.float32)
    for s in signals:
        out += s[:L]
    m = np.max(np.abs(out)) + 1e-12
    return 0.98 * out / m

def main():
    if not BIRDNET_CSV.exists():
        raise FileNotFoundError(f"No existe {BIRDNET_CSV.resolve()}")

    stems = sorted(STEM_DIR.glob("stem_*.wav"))
    if not stems:
        raise FileNotFoundError(f"No hay stems en {STEM_DIR.resolve()}")

    df = pd.read_csv(BIRDNET_CSV)

    # columnas típicas en tu caso ya las vimos:
    file_col = "File"
    conf_col = "Confidence"
    if file_col not in df.columns or conf_col not in df.columns:
        raise RuntimeError(f"CSV no tiene columnas esperadas. Columnas: {list(df.columns)}")

    df[conf_col] = pd.to_numeric(df[conf_col], errors="coerce")
    df = df.dropna(subset=[file_col, conf_col])

    # Solo detecciones por encima del umbral
    df_thr = df[df[conf_col] >= MIN_CONF].copy()

    # Si no hay detecciones, todo a ruido
    if df_thr.empty:
        print("[WARN] No hay detecciones por encima de MIN_CONF.")
        noise = mix([load_wav_mono(p)[0] for p in stems])
        sr0 = load_wav_mono(stems[0])[1]
        OUT_DIR.mkdir(exist_ok=True)
        sf.write(OUT_DIR / "Noise.wav", noise, sr0)
        return

    # Score por stem
    g = df_thr.groupby(file_col)[conf_col]
    score_table = pd.DataFrame({
        "count": g.size(),
        "mean_conf": g.mean(),
        "max_conf": g.max()
    }).sort_values(["count", "max_conf", "mean_conf"], ascending=False)

    print("== Scores por stem ==")
    print(score_table)

    # Regla de selección: deben cumplir condición
    candidates = score_table[
        (score_table["count"] >= MIN_COUNT) | (score_table["max_conf"] >= STRONG_CONF)
    ]

    if candidates.empty:
        # fallback: elegir solo el top1 aunque no cumpla, para no quedarte sin bird
        candidates = score_table.head(1)

    # limitar número de bird stems
    bird_files = list(candidates.head(MAX_BIRD_STEMS).index)
    bird_set = set(Path(f).name for f in bird_files)

    bird_signals, noise_signals = [], []
    sr0 = None

    for p in stems:
        y, sr = load_wav_mono(p)
        sr0 = sr0 or sr
        if p.name in bird_set:
            bird_signals.append(y)
        else:
            noise_signals.append(y)

    OUT_DIR.mkdir(exist_ok=True)

    bird = mix(bird_signals)
    noise = mix(noise_signals) if noise_signals else np.zeros_like(bird)

    sf.write(OUT_DIR / "Bird.wav", bird, sr0)
    sf.write(OUT_DIR / "Noise.wav", noise, sr0)

    print("\n[OK] Generados outputs/Bird.wav y outputs/Noise.wav")
    print("Bird stems:", [p.name for p in stems if p.name in bird_set])
    print("Noise stems:", [p.name for p in stems if p.name not in bird_set])

if __name__ == "__main__":
    main()
