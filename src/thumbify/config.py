"""Pfade und Einstellungen.

Alles Nutzerbezogene (Fotos, LoRAs, Thumbnails, Modelle) liegt unter einem Datenordner,
standardmäßig ``<repo>/data``. Mit der Umgebungsvariable THUMBIFY_DATA lässt er sich verlegen,
zum Beispiel auf eine große zweite SSD.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("THUMBIFY_DATA", REPO / "data")).resolve()
# Hugging-Face-Cache (Downloads, Tokenizer) im Datenordner statt im Benutzerprofil auf C:.
# Muss gesetzt sein, bevor huggingface_hub oder transformers importiert werden; Unterprozesse erben es.
os.environ.setdefault("HF_HOME", str(DATA / "cache" / "huggingface"))

MODELS = DATA / "models"
SETS = DATA / "sets"
LORAS = DATA / "loras"
THUMBS = DATA / "thumbs"
JOBS = DATA / "jobs"
MUSUBI = Path(os.environ.get("THUMBIFY_MUSUBI", DATA / "musubi-tuner")).resolve()

# Modelldateien (Comfy-Org-Aufteilung von Qwen-Image-2512, Apache 2.0)
DIT = MODELS / "qwen_image_2512_bf16.safetensors"
VAE = MODELS / "qwen_image_vae.safetensors"
TEXT_ENCODER = MODELS / "qwen_2.5_vl_7b.safetensors"
LIGHTNING = MODELS / "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"
TEXTFINDER = MODELS / "text_detection_en_ppocrv3_2023may.onnx"

PYTHON = Path(sys.executable)


@dataclass
class Settings:
    """Einstellungen, die die Oberfläche ändern darf (gespeichert in data/settings.json)."""

    train_steps: int = 2000
    save_every: int = 250
    rank: int = 32
    learning_rate: str = "1e-4"
    resolution: int = 1024
    # Block-Swap nur beim Training: unter ROCm/Windows liefert die Bildgenerierung mit Swap kaputte Bilder.
    train_blocks_to_swap: int = 4
    final_steps: int = 25
    final_cfg: float = 4.0
    preview_steps: int = 8
    # Trainingszustand mit jedem Zwischenstand sichern, damit ein unterbrochenes Training fortgesetzt werden kann.
    # Kostet Platte für die zwei neuesten Zustände (je die LoRA-Gewichte und die AdamW-Werte dazu, zusammen ein paar GB),
    # nach dem Training werden sie gelöscht.
    save_state: bool = True
    thumb_size: tuple[int, int] = (1664, 928)
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Settings":
        p = DATA / "settings.json"
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw["thumb_size"] = tuple(raw.get("thumb_size", (1664, 928)))
            return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        return cls()

    def save(self) -> None:
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "settings.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def ensure_dirs() -> None:
    for d in (MODELS, SETS, LORAS, THUMBS, JOBS):
        d.mkdir(parents=True, exist_ok=True)
