"""Live-Anzeige der Grafikkarte (Speicher und Auslastung), damit man sieht, was sie gerade leistet.

Unter Windows über die Leistungsindikatoren „GPU Adapter Memory“ und „GPU Engine“ (funktionieren mit AMD und NVIDIA).
Unter Linux über nvidia-smi (NVIDIA) oder die Dateien des Treibers amdgpu in sysfs (AMD).
Gelesen wird alle 3 Sekunden in einem eigenen Thread; die Oberfläche fragt nur den letzten Wert ab.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time

from . import config

_STATE: dict = {"name": None, "gesamt_gb": None, "belegt_gb": None, "ausgelagert_gb": None, "auslastung": None, "zeit": None}
_CARD = {"uuid": ""}  # Kennung der Karte, auf der thumbify rechnet (von PyTorch); unter Linux für nvidia-smi
_PS = r"""
$c = Get-Counter -Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage','\GPU Engine(*engtype_Compute*)\Utilization Percentage','\GPU Engine(*engtype_3D*)\Utilization Percentage' -ErrorAction SilentlyContinue
$m = @{}
foreach ($s in $c.CounterSamples) {
  if ($s.Path -match 'luid_(0x[0-9a-f]+_0x[0-9a-f]+)') { $l = $Matches[1] } else { continue }
  if (-not $m.ContainsKey($l)) { $m[$l] = @{d=0;s=0;c=0} }
  if ($s.Path -like '*dedicated usage*') { $m[$l].d += $s.CookedValue }
  elseif ($s.Path -like '*shared usage*') { $m[$l].s += $s.CookedValue }
  else { $m[$l].c = [math]::Max($m[$l].c, $s.CookedValue) }
}
$m | ConvertTo-Json -Compress
"""


def _device_info() -> None:
    try:
        r = subprocess.run([str(config.PYTHON), "-c",
                            "import torch,json;p=torch.cuda.get_device_properties(0);"
                            "print(json.dumps([p.name,p.total_memory,str(getattr(p,'uuid','') or '')]))"],
                           capture_output=True, text=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        name, total, uuid = json.loads(r.stdout.strip().splitlines()[-1])
        _STATE["name"], _STATE["gesamt_gb"] = name, round(total / 2 ** 30, 1)
        _CARD["uuid"] = uuid
    except Exception:
        pass


def _loop() -> None:
    _device_info()
    while True:
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", _PS], capture_output=True, text=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            data = json.loads(r.stdout) if r.stdout.strip() else {}
            if data:
                # die Karte mit dem meisten belegten Grafikspeicher ist die, auf der thumbify rechnet
                v = max(data.values(), key=lambda x: x["d"])
                _STATE.update(belegt_gb=round(v["d"] / 2 ** 30, 1), ausgelagert_gb=round(v["s"] / 2 ** 30, 1),
                              auslastung=round(min(100, v["c"])), zeit=time.time())
        except Exception:
            pass
        time.sleep(3)


def _read_nvidia_smi() -> dict | None:
    """Speicher und Auslastung der Karte, auf der thumbify rechnet, oder None ohne nvidia-smi.

    Gesucht wird über die Kennung der Karte, nicht über ihre Nummer: PyTorch zählt die Karten nach Leistung,
    nvidia-smi nach Steckplatz. Bei zwei verschiedenen Karten stünde sonst die falsche in der Statusleiste.
    """
    r = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        return None
    rows = []
    for line in r.stdout.strip().splitlines():
        uuid, used, util = (x.strip() for x in line.split(","))
        rows.append((uuid, float(used) / 1024, float(util) if util.replace(".", "").isdigit() else None))
    if not rows:
        return None
    mine = [x for x in rows if _CARD["uuid"] and x[0].removeprefix("GPU-") == _CARD["uuid"].removeprefix("GPU-")]
    # Kennung unbekannt: wie unter Windows die Karte mit dem meisten belegten Grafikspeicher
    _, used, util = mine[0] if mine else max(rows, key=lambda x: x[1])
    return {"belegt_gb": round(used, 1), "ausgelagert_gb": 0.0, "auslastung": util}


def _read_amd_sysfs() -> dict | None:
    """AMD unter Linux: Der Treiber amdgpu zeigt Speicher und Auslastung in sysfs, ohne zusätzliches Programm."""
    from pathlib import Path

    cards = sorted(p.parent for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
    if not cards:
        return None
    best = max(cards, key=lambda d: int((d / "mem_info_vram_total").read_text()))  # die große Karte, nicht die Prozessorgrafik
    used = int((best / "mem_info_vram_used").read_text()) / 2 ** 30
    busy = best / "gpu_busy_percent"
    return {"belegt_gb": round(used, 1), "ausgelagert_gb": 0.0,
            "auslastung": int(busy.read_text()) if busy.exists() else None}


def _loop_posix() -> None:
    _device_info()
    while True:
        try:
            v = None
            try:
                v = _read_nvidia_smi()
            except (OSError, ValueError, subprocess.SubprocessError):
                v = None  # kein nvidia-smi: AMD
            if v is None:
                v = _read_amd_sysfs()
            if v:
                _STATE.update(v, zeit=time.time())
        except Exception:
            pass
        time.sleep(3)


def start() -> None:
    target = _loop if os.name == "nt" else _loop_posix
    threading.Thread(target=target, daemon=True).start()


def state() -> dict:
    return dict(_STATE)
