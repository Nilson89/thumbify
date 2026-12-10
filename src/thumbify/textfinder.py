"""Findet Text in Thumbnails (nur wo er steht, nicht was er heißt).

PP-OCRv3 aus dem OpenCV-Zoo (Apache 2.0, 2,4 MB), läuft mit OpenCV auf dem Prozessor, gut 0,15 s pro Bild.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from . import config

_LOCK = threading.Lock()
_NET = None
_W, _H = 1280, 736          # Eingabe muss durch 32 teilbar sein
_LUFT = 0.85                # die gefundenen Rahmen sind etwas höher als die Buchstaben


@dataclass
class Text:
    ecken: np.ndarray       # 4 Punkte, 0..1 relativ zum Bild
    hoehe: float            # Buchstabenhöhe / Bildhöhe
    zeichen: float          # grobe Schätzung aus Breite und Höhe

    @property
    def box(self) -> tuple[float, float, float, float]:
        (x0, y0), (x1, y1) = self.ecken.min(0), self.ecken.max(0)
        return float(x0), float(y0), float(x1), float(y1)


def verfuegbar() -> bool:
    return config.TEXTFINDER.exists()


def finde(bgr: np.ndarray) -> list[Text] | None:
    """Textstellen in einem 16:9-Bild, größte zuerst. None, wenn das Modell fehlt (ältere Installation)."""
    global _NET
    if not verfuegbar():
        return None
    with _LOCK:
        if _NET is None:
            # Datei selbst lesen: OpenCV scheitert unter Windows an Umlauten im Pfad
            net = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNetFromONNX(np.fromfile(config.TEXTFINDER, np.uint8)))
            net.setBinaryThreshold(0.3).setPolygonThreshold(0.5).setUnclipRatio(2.0).setMaxCandidates(200)
            net.setInputSize((_W, _H))
            net.setInputMean((123.675, 116.28, 103.53))
            net.setInputScale(1 / 255 / np.array([0.229, 0.224, 0.225]))
            _NET = net
        polys, _ = _NET.detect(cv2.resize(bgr, (_W, _H)))
    out = []
    for p in polys:
        p = np.asarray(p, np.float32) / [_W, _H]
        (_, (a, b), _) = cv2.minAreaRect((p * [1280, 720]).astype(np.float32))
        h, w = min(a, b) * _LUFT, max(a, b)
        if h > 1:
            out.append(Text(p, h / 720, max(1.0, w / (0.55 * h))))
    return sorted(out, key=lambda t: -t.hoehe)
