"""Lädt die Modelldateien (einmalig, etwa 60 GB). Aufruf: python -m thumbify.download

Alle Modelle sind frei nutzbar, auch kommerziell:
- Qwen-Image-2512 (Apache 2.0), aufgeteilt von Comfy-Org
- Qwen-Image-2512-Lightning von lightx2v (Apache 2.0), für die schnelle Vorschau
- OpenCV YuNet und SFace (MIT / Apache 2.0) für den Set-Check, PP-OCRv3 (Apache 2.0) für Text im Thumbnail-Check
"""
from __future__ import annotations

import os
import shutil
import sys
import urllib.request
from pathlib import Path

from . import config

HF = [
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/diffusion_models/qwen_image_2512_bf16.safetensors", config.DIT),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", config.VAE),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors", config.TEXT_ENCODER),
    ("lightx2v/Qwen-Image-2512-Lightning", "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors", config.LIGHTNING),
]
OPENCV = [
    ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     config.YUNET),
    ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
     config.SFACE),
    ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx",
     config.TEXTFINDER),
]


def main() -> int:
    from huggingface_hub import hf_hub_download

    config.ensure_dirs()
    free = shutil.disk_usage(config.MODELS).free / 2 ** 30
    missing = [x for x in HF if not x[2].exists()]
    print(f"Modelle nach {config.MODELS} ({free:.0f} GB frei)")
    if missing and free < 70:
        print("Achtung: unter 70 GB frei. Die Modelle brauchen etwa 60 GB.")
    for url, dst in OPENCV:
        if not dst.exists():
            print(f"- {dst.name}")
            urllib.request.urlretrieve(url, dst)
            if dst.stat().st_size < 10_000:  # Git-LFS-Zeiger statt Datei
                dst.unlink()
                print(f"  Download fehlgeschlagen: {dst.name}")
                return 1
    for repo, file, dst in HF:
        if dst.exists():
            print(f"- {dst.name} ist schon da")
            continue
        print(f"- {dst.name} (von {repo})")
        p = Path(hf_hub_download(repo, file, local_dir=config.MODELS / ".hf"))
        p.replace(dst)
    # Kleine Dateien, die sonst erst beim ersten Einsatz geladen würden (landen in HF_HOME im Datenordner):
    # Prozessor für die Bildbeschreibungen, Tokenizer und Prozessor für musubi-tuner
    from huggingface_hub import snapshot_download

    snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", allow_patterns=["*.json", "*.txt", "merges.txt", "vocab.json"])
    snapshot_download("Qwen/Qwen-Image", allow_patterns=["tokenizer/*"])
    snapshot_download("Qwen/Qwen-Image-Edit", allow_patterns=["processor/*"])
    shutil.rmtree(config.MODELS / ".hf", ignore_errors=True)
    # Zwischenspeicher der großen Downloads (Xet-Blöcke) wird nicht mehr gebraucht
    shutil.rmtree(Path(os.environ["HF_HOME"]) / "xet", ignore_errors=True)
    print("Fertig.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
