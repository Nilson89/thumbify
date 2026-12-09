"""Bildbeschreibungen fürs Training, lokal mit Qwen2.5-VL (dieselbe Datei wie der Text-Encoder von Qwen-Image).

Die Beschreibung nennt nur, was sich zwischen den Fotos ändert: Ausdruck, Haltung, Kleidung, Hintergrund.
So lernt das LoRA unter dem Triggerwort das Gesicht und nicht das Shirt oder den Raum.

Aufruf (läuft als eigener Prozess, weil es die Grafikkarte braucht):
    python -m thumbify.captions --dir <ordner> --trigger n1lsn --klasse man
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROMPT = (
    "Describe this photo of a person for an image training dataset. "
    "Answer with ONE short line of comma-separated phrases, no full sentences, in this order: "
    "facial expression, head direction or gesture, clothing (color, type, visible print), background or location, lighting. "
    "Do not describe the face shape, hair, beard, age, skin or eye color. Do not mention the person's name or any brand names. "
    "Example: big smile, looking at the camera, wearing a navy t-shirt with a green print, in front of a green screen, soft studio light"
)


def clean(text: str) -> str:
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = re.sub(r"^(caption|description)\s*:\s*", "", text, flags=re.I)
    text = text.strip(" .\"'")
    # Merkmale, die zum Gesicht gehören, nicht in die Beschreibung (sonst lernt das Triggerwort sie nicht)
    parts = [p.strip() for p in text.split(",") if p.strip()]
    banned = ("beard", "hair", "bald", "eyes", "skin", "year-old", "years old", "stubble", "mustache")
    parts = [p for p in parts if not any(b in p.lower() for b in banned)]
    return ", ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--klasse", default="man")
    ap.add_argument("--nur-fehlende", action="store_true", help="vorhandene .txt nicht überschreiben")
    a = ap.parse_args()

    from . import config  # setzt HF_HOME, daher vor transformers
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    from .facecheck import IMAGE_EXT, load_rgb

    if (config.MUSUBI / "src").exists():
        sys.path.insert(0, str(config.MUSUBI / "src"))
    from musubi_tuner.qwen_image.qwen_image_utils import load_qwen2_5_vl

    folder = Path(a.dir)
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXT)
    if a.nur_fehlende:
        files = [f for f in files if not f.with_suffix(".txt").exists()]
    print(json.dumps({"event": "start", "total": len(files)}), flush=True)
    if not files:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)
    _, model = load_qwen2_5_vl(str(config.TEXT_ENCODER), dtype=torch.bfloat16, device=dev, disable_mmap=True)
    model.eval()
    for i, f in enumerate(files, 1):
        img: Image.Image = load_rgb(f)
        img.thumbnail((1024, 1024))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[img], return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        answer = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        desc = clean(answer)
        caption = f"a photo of {a.trigger} {a.klasse}" + (f", {desc}" if desc else "")
        f.with_suffix(".txt").write_text(caption, encoding="utf-8")
        print(json.dumps({"event": "progress", "done": i, "total": len(files), "bild": f.name, "caption": caption},
                         ensure_ascii=False), flush=True)
    print(json.dumps({"event": "done"}), flush=True)


if __name__ == "__main__":
    main()
