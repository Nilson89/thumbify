"""Bringt LoRA-Dateien auf die Schlüssel, die musubi-tuner beim Mergen erwartet.

musubi sucht pro Modell-Gewicht ``lora_unet_<modul mit _>.lora_down.weight``. LoRAs aus anderen Trainern heißen oft
anders: Lightning von lightx2v ``transformer_blocks.0.attn.to_q.lora_down.weight`` (ohne Präfix), Diffusers/PEFT
``transformer.transformer_blocks.0.attn.to_q.lora_A.weight``. Solche Schlüssel überspringt musubi mit einer
Warnung im Log, das Bild entsteht dann ohne das LoRA.

Umgeschrieben wird nur der Kopf der safetensors-Datei (die Namen), die Gewichte werden Byte für Byte kopiert.
Das braucht weder PyTorch noch die Grafikkarte und dauert für die 810 MB von Lightning ein bis zwei Sekunden.

Aufruf zum Prüfen: python -m thumbify.lorakeys <datei.safetensors> [ziel.safetensors]
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

_PREFIXES = ("diffusion_model.", "transformer.", "model.diffusion_model.")
_MAX_HEADER = 100 * 2 ** 20  # wie safetensors selbst: größere Köpfe sind keine gültige Datei


def to_musubi_key(k: str) -> str | None:
    """Ein Schlüssel im musubi-Format, oder None, wenn er nicht zu einem LoRA gehört."""
    if k.startswith("lora_unet_"):
        return k
    body = k.replace(".default.", ".")
    for p in _PREFIXES:
        if body.startswith(p):
            body = body[len(p):]
            break
    for old, new in ((".lora_A.weight", ".lora_down.weight"), (".lora_B.weight", ".lora_up.weight")):
        if body.endswith(old):
            body = body[: -len(old)] + new
    for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha"):
        if body.endswith(suffix):
            module = body[: -len(suffix)]
            return "lora_unet_" + module.replace(".", "_") + suffix
    return None


def _header(path: Path) -> tuple[dict, int]:
    """Kopf einer safetensors-Datei und die Stelle, an der die Gewichte beginnen."""
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"{path.name}: keine safetensors-Datei")
        n = struct.unpack("<Q", raw)[0]
        if n > _MAX_HEADER:
            raise ValueError(f"{path.name}: keine safetensors-Datei")
        try:
            head = json.loads(f.read(n))
        except ValueError as exc:
            raise ValueError(f"{path.name}: keine safetensors-Datei") from exc
    return head, 8 + n


def is_current(src: Path, dst: Path) -> bool:
    """Ob ``dst`` vollständig ist und aus genau diesem ``src`` stammt (Größe der Quelle steht im Kopf)."""
    try:
        head, start = _header(dst)
        meta = head.get("__metadata__") or {}
        end = max(t["data_offsets"][1] for k, t in head.items() if k != "__metadata__")
        return dst.stat().st_size == start + end and meta.get("quelle_bytes") == str(src.stat().st_size)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def convert(src: Path, dst: Path) -> int:
    """Schreibt ``dst`` (über ``dst.new``) und gibt die Zahl der LoRA-Module zurück.

    Fehlt alpha, rechnet musubi mit alpha = Rang (Skala 1, wie bei PEFT); es muss also nichts ergänzt werden.
    Schlüssel, die zu keinem LoRA gehören, behalten ihren Namen: Der Datenteil bleibt so lückenlos gültig.
    """
    head, start = _header(src)
    meta = dict(head.pop("__metadata__", None) or {})
    out: dict = {}
    for k, t in head.items():
        nk = to_musubi_key(k) or k
        if nk in out:
            raise ValueError(f"{src.name}: zwei Schlüssel werden zu {nk}")
        out[nk] = t
    modules = sum(1 for k in out if k.startswith("lora_unet_") and k.endswith(".lora_down.weight"))
    if not modules:
        raise ValueError(f"{src.name}: keine LoRA-Schlüssel gefunden")
    meta.update(umgeschrieben_aus=src.name, quelle_bytes=str(src.stat().st_size))
    raw = json.dumps({"__metadata__": meta, **out}, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)  # safetensors richtet den Datenteil auf 8 Byte aus
    tmp = dst.with_name(dst.name + ".new")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        fout.write(struct.pack("<Q", len(raw)) + raw)
        fin.seek(start)
        shutil.copyfileobj(fin, fout, 16 * 2 ** 20)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp, dst)
    return modules


def ensure(src: Path, dst: Path) -> bool:
    """Legt ``dst`` an, wenn es fehlt, unvollständig ist oder zu einer anderen Quelle gehört. True = neu geschrieben."""
    if is_current(src, dst):
        return False
    if not src.exists():
        raise FileNotFoundError(f"{src.name} fehlt im Modellordner (python -m thumbify.download lädt es)")
    convert(src, dst)
    return True


def main() -> int:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".musubi.safetensors")
    n = convert(src, dst)
    print(f"{n} Module, geschrieben nach {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
