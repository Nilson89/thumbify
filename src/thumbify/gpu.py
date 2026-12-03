"""Live-Anzeige der Grafikkarte (Speicher und Auslastung), damit man sieht, was sie gerade leistet.

Unter Windows über die Leistungsindikatoren „GPU Adapter Memory“ und „GPU Engine“ (funktionieren mit AMD und NVIDIA).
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
                            "import torch,json;p=torch.cuda.get_device_properties(0);print(json.dumps([p.name,p.total_memory]))"],
                           capture_output=True, text=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        name, total = json.loads(r.stdout.strip().splitlines()[-1])
        _STATE["name"], _STATE["gesamt_gb"] = name, round(total / 2 ** 30, 1)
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


def start() -> None:
    if os.name == "nt":
        threading.Thread(target=_loop, daemon=True).start()


def state() -> dict:
    return dict(_STATE)
