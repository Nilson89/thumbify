"""Wählt die Grafikkarte, auf der thumbify rechnet.

PyTorch mit ROCm zählt auch die Prozessorgrafik eines Ryzen als Gerät mit (oft als Gerät 0 und mit viel
geteiltem Speicher). Darum: die dedizierte Karte mit dem meisten Speicher nehmen und sie per
HIP_VISIBLE_DEVICES bzw. CUDA_VISIBLE_DEVICES für alle Unterprozesse festlegen.

Aufruf zum Prüfen: python -m thumbify.geraet
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

_LIST = r"""
import json, torch
out = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append({"index": i, "name": p.name, "gb": round(p.total_memory / 2**30, 1),
                    "integriert": bool(getattr(p, "is_integrated", 0))})
print(json.dumps({"hip": bool(torch.version.hip), "geraete": out}))
"""

_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def list_devices() -> dict:
    r = subprocess.run([sys.executable, "-c", _LIST], capture_output=True, text=True, timeout=180,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return json.loads(r.stdout.strip().splitlines()[-1])


def choose(info: dict) -> dict | None:
    devs = info["geraete"]
    if not devs:
        return None
    dedicated = [d for d in devs if not d["integriert"]]
    return max(dedicated or devs, key=lambda d: d["gb"])


def apply() -> dict | None:
    """Legt die Karte für diesen Prozess und alle Unterprozesse fest. Vor dem ersten torch-Import aufrufen."""
    for v in _VARS:
        if os.environ.get(v) == "":
            del os.environ[v]  # leer gesetzt blendet sonst alle Karten aus
    if any(os.environ.get(v) for v in _VARS):
        return None  # vom Nutzer vorgegeben
    try:
        info = list_devices()
    except Exception:
        return None
    best = choose(info)
    if best is None or len(info["geraete"]) == 1:
        return best
    os.environ["HIP_VISIBLE_DEVICES" if info["hip"] else "CUDA_VISIBLE_DEVICES"] = str(best["index"])
    return best


def main() -> int:
    info = list_devices()
    best = choose(info)
    for d in info["geraete"]:
        mark = "->" if best and d["index"] == best["index"] else "  "
        art = "Prozessorgrafik" if d["integriert"] else "Grafikkarte"
        print(f"  {mark} [{d['index']}] {d['name']} ({d['gb']} GB, {art})")
    if best is None:
        print("  [WARNUNG] PyTorch sieht keine Grafikkarte. Treiber pruefen; ohne Karte laeuft thumbify nicht.")
        return 1
    if best["integriert"]:
        print("  [WARNUNG] Nur Prozessorgrafik gefunden. thumbify braucht eine Grafikkarte mit 32 GB.")
        return 1
    print(f"  thumbify rechnet auf: {best['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
