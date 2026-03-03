from pathlib import Path
import shutil
import glob

import bioacoustics_model_zoo as bmz

def find_ckpt_prefix(output_sources_dir: Path) -> Path:
    # Busca el .index y quita SOLO ".index" del final (sin liar sufijos raros de Path)
    idx_files = sorted(output_sources_dir.glob("*.index"))
    if not idx_files:
        raise FileNotFoundError(f"No hay archivos .index en {output_sources_dir}")

    idx = idx_files[0]  # normalmente solo hay uno
    prefix_str = str(idx)[:-len(".index")]  # quita el texto ".index"
    return Path(prefix_str)

def main():
    in_wav = Path("input_wavs/test.wav")
    if not in_wav.exists():
        raise FileNotFoundError(f"No existe {in_wav.resolve()}")

    output_sources_dir = Path(r"C:\Bird\checkpoints\bird_mixit_model_checkpoints\output_sources4")
    if not output_sources_dir.exists():
        raise FileNotFoundError(f"No existe: {output_sources_dir}")

    ckpt_prefix = find_ckpt_prefix(output_sources_dir)

    index_path = Path(str(ckpt_prefix) + ".index")
    data_path = Path(str(ckpt_prefix) + ".data-00000-of-00001")

    if not index_path.exists():
        raise FileNotFoundError(f"No encuentro {index_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"No encuentro {data_path}")

    out_dir = Path("stems") / in_wav.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_wav = out_dir / in_wav.name
    if temp_wav.resolve() != in_wav.resolve():
        shutil.copy2(in_wav, temp_wav)

    print("[INFO] Usando checkpoint prefix:", ckpt_prefix)
    model = bmz.SeparationModel(checkpoint=str(ckpt_prefix))

    print("[INFO] Separando...")
    model.load_separate_write(str(temp_wav))

    produced = sorted(glob.glob(str(out_dir / f"{in_wav.stem}_stem*.wav")))
    if not produced:
        raise RuntimeError(f"No se generaron stems en {out_dir}")

    for p in produced:
        stem_idx = Path(p).stem.split("stem")[-1]
        new_name = out_dir / f"stem_{stem_idx}.wav"
        Path(p).rename(new_name)
        print("  -", new_name)

    if temp_wav.exists():
        temp_wav.unlink()

    print(f"[OK] Stems listos en: {out_dir}")

if __name__ == "__main__":
    main()
