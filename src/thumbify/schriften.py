"""Installierte Schriften für den Text-Editor.

Die Oberfläche lädt die Schriftdatei selbst (FontFace) statt über den Namen. So stimmen Schnitte wie
„ExtraBold“ genau, und auch nur für den Benutzer installierte Schriften funktionieren.
"""
from __future__ import annotations

import hashlib
import os
import struct
import threading
from pathlib import Path

_EXT = {".ttf", ".otf", ".ttc", ".otc"}
_GEWICHTE = [(300, "Light"), (400, "Regular"), (600, "SemiBold"), (700, "Bold"), (800, "ExtraBold"), (900, "Black")]
_LOCK = threading.Lock()
_FILES: dict[str, tuple[Path, int]] = {}
_LISTE: list[dict] | None = None


def _pfade() -> list[Path]:
    """Dateien der installierten Schriften (Registry: für alle Benutzer und nur für diesen)."""
    if os.name != "nt":
        dirs = [Path("/usr/share/fonts"), Path.home() / ".fonts", Path.home() / ".local/share/fonts"]
        return sorted({p for d in dirs if d.exists() for p in d.rglob("*") if p.suffix.lower() in _EXT})
    import winreg

    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    out = set()
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts")
        except OSError:
            continue
        with key:
            for i in range(winreg.QueryInfoKey(key)[1]):
                wert = winreg.EnumValue(key, i)[1]
                if isinstance(wert, str) and Path(wert).suffix.lower() in _EXT:
                    out.add(fonts / wert)  # ein absoluter Pfad ersetzt den Ordner
    return sorted(p for p in out if p.is_file())


def _anzahl(p: Path) -> int:
    with p.open("rb") as f:
        kopf = f.read(12)
    return struct.unpack(">I", kopf[8:12])[0] if kopf[:4] == b"ttcf" else 1


def _lesen() -> list[dict]:
    from PIL import ImageFont

    familien: dict[str, dict[tuple[str, int], dict]] = {}
    for p in _pfade():
        try:
            n = _anzahl(p)
        except (OSError, struct.error):
            continue
        for i in range(n):
            try:
                font = ImageFont.truetype(str(p), 20, index=i)
                familie, schnitt = font.getname()
            except Exception:  # beschädigte oder nicht unterstützte Schrift
                continue
            if not familie or familie.startswith("@"):
                continue
            sid = hashlib.sha1(f"{p}|{i}".encode()).hexdigest()[:12]
            _FILES[sid] = (p, i)
            schnitte = familien.setdefault(familie, {})
            try:
                achse = next((a for a in font.get_variation_axes() if a["name"] in (b"Weight", "Weight")), None)
            except Exception:
                achse = None
            if achse:  # variable Schrift: eine Datei, mehrere Strichstärken
                lo, hi = int(achse["minimum"]), int(achse["maximum"])
                kursiv = " Italic" if "italic" in (schnitt or "").lower() else ""
                for g, name in _GEWICHTE:
                    if lo <= g <= hi:
                        schnitte.setdefault((name + kursiv, g), {"id": sid, "name": name + kursiv, "gewicht": g, "bereich": f"{lo} {hi}"})
            else:
                schnitte.setdefault((schnitt or "Regular", 0), {"id": sid, "name": schnitt or "Regular"})
    return [{"familie": f, "schnitte": list(s.values())} for f, s in sorted(familien.items(), key=lambda x: x[0].lower())]


def liste() -> list[dict]:
    """Alle Familien mit ihren Schnitten, beim ersten Aufruf gelesen."""
    global _LISTE
    with _LOCK:
        if _LISTE is None:
            _LISTE = _lesen()
        return _LISTE


def datei(sid: str) -> bytes:
    """Schriftdatei für den Browser. Aus Sammlungen (.ttc) wird die einzelne Schrift herausgelöst."""
    liste()
    if sid not in _FILES:
        raise FileNotFoundError("Schrift")
    p, i = _FILES[sid]
    d = p.read_bytes()
    if d[:4] != b"ttcf":
        return d
    start = struct.unpack_from(">I", d, 12 + 4 * i)[0]
    n = struct.unpack_from(">H", d, start + 4)[0]
    kopf, daten = bytearray(d[start:start + 12]), bytearray()
    basis = 12 + 16 * n
    for k in range(n):
        tag, pruef, off, laenge = struct.unpack_from(">4sIII", d, start + 12 + 16 * k)
        kopf += struct.pack(">4sIII", tag, pruef, basis + len(daten), laenge)
        daten += d[off:off + laenge] + b"\0" * (-laenge % 4)
    return bytes(kopf + daten)
