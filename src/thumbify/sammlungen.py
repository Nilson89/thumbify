"""Sammlungen von Vergleichsvideos für die Startseiten-Ansicht.

Die Oberfläche liest die Video-Links aus dem, was der Nutzer von YouTube kopiert und einfügt. Hier werden dazu
nur öffentliche Daten geladen: das Thumbnail (i.ytimg.com) sowie Titel und Kanal (oEmbed). Ohne Anmeldung, ohne Cookies.
Das eigene Thumbnail wird dabei nie übertragen.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import threading
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from . import config

ORDNER = config.DATA / "sammlungen"
MAX_VIDEOS = 60
_VID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_LOCK = threading.Lock()


def _pfad(name: str) -> Path:
    from .workflows import safe_name

    return ORDNER / safe_name(name)


def _lesen(d: Path) -> list[dict]:
    p = d / "sammlung.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _schreiben(d: Path, videos: list[dict]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "sammlung.json").write_text(json.dumps(videos, ensure_ascii=False, indent=1), encoding="utf-8")


def liste() -> list[dict]:
    if not ORDNER.exists():
        return []
    return [{"name": d.name, "videos": _lesen(d)} for d in sorted(ORDNER.iterdir()) if (d / "sammlung.json").exists()]


def _laden(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "thumbify"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read(8_000_000)


def _bild(daten: bytes, ziel: Path) -> None:
    with Image.open(io.BytesIO(daten)) as im:
        ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (1280, 720) if im.width >= 1280 else (640, 360)).save(ziel, quality=90)


def _holen(d: Path, v: dict) -> dict | None:
    vid = v["id"]
    for art in ("hq720", "mqdefault"):  # hq720 fehlt bei manchen älteren Videos
        try:
            _bild(_laden(f"https://i.ytimg.com/vi/{vid}/{art}.jpg"), d / f"{vid}.jpg")
            break
        except Exception:
            continue
    else:
        return None
    titel, kanal = str(v.get("titel") or ""), ""
    try:
        seite = urllib.parse.quote(f"https://www.youtube.com/watch?v={vid}", safe="")
        info = json.loads(_laden(f"https://www.youtube.com/oembed?format=json&url={seite}"))
        titel, kanal = info.get("title") or titel, info.get("author_name") or ""
    except Exception:
        pass  # Einbetten abgeschaltet: Titel aus der Zwischenablage behalten
    return {"id": vid, "datei": f"{vid}.jpg", "titel": titel[:200], "kanal": kanal[:100],
            **{k: str(v.get(k) or "")[:40] for k in ("dauer", "alter", "aufrufe")}}


def hinzufuegen(name: str, videos: list[dict]) -> dict:
    """Neue Videos vorn einfügen. Was schon da ist, bleibt unverändert."""
    d = _pfad(name)
    with _LOCK:
        alt = _lesen(d)
        bekannt, neu = {v["id"] for v in alt}, []
        for v in videos:
            if _VID.match(str(v.get("id", ""))) and v["id"] not in bekannt:
                bekannt.add(v["id"])
                neu.append(v)
        neu = neu[:MAX_VIDEOS]
        d.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            geladen = [v for v in pool.map(lambda v: _holen(d, v), neu) if v]
        if not geladen and not alt:
            shutil.rmtree(d, ignore_errors=True)
            raise ValueError("Keins der Videos ließ sich laden. Internetverbindung prüfen.")
        _schreiben(d, geladen + alt)
    return {"name": d.name, "neu": len(geladen), "fehlgeschlagen": len(neu) - len(geladen), "gesamt": len(geladen) + len(alt)}


def bilder(name: str, dateien: list[tuple[str, bytes]]) -> dict:
    """Eigene Bilder als Nachbarn (ganz ohne Internet). Der Dateiname wird zum Titel."""
    d = _pfad(name)
    neu = []
    with _LOCK:
        alt = _lesen(d)
        d.mkdir(parents=True, exist_ok=True)
        for datei, daten in dateien[:MAX_VIDEOS]:
            bid = f"bild-{uuid.uuid4().hex[:12]}"
            try:
                _bild(daten, d / f"{bid}.jpg")
            except Exception:
                continue
            neu.append({"id": bid, "datei": f"{bid}.jpg", "titel": Path(datei).stem.replace("_", " ")[:200], "kanal": "",
                        "dauer": "", "alter": "", "aufrufe": ""})
        if not neu and not alt:
            shutil.rmtree(d, ignore_errors=True)
            raise ValueError("Keine lesbaren Bilder dabei (JPG, PNG oder WEBP)")
        _schreiben(d, neu + alt)
    return {"name": d.name, "neu": len(neu), "fehlgeschlagen": len(dateien) - len(neu), "gesamt": len(neu) + len(alt)}


def entfernen(name: str, vid: str) -> None:
    d = _pfad(name)
    with _LOCK:
        videos = _lesen(d)
        weg = [v for v in videos if v["id"] == vid]
        if not weg:
            raise FileNotFoundError(vid)
        _schreiben(d, [v for v in videos if v["id"] != vid])
        for v in weg:
            (d / v["datei"]).unlink(missing_ok=True)


def loeschen(name: str) -> None:
    d = _pfad(name)
    if not (d / "sammlung.json").exists():
        raise FileNotFoundError(name)
    with _LOCK:
        shutil.rmtree(d)
