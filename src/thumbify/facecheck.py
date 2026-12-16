"""Bewertet ein Foto-Set für ein Gesichts-LoRA.

Nur freie Modelle: OpenCV YuNet (Gesichtserkennung) und SFace (Gesichtsmerkmale).
Pro Foto: Anzahl Gesichter, Gesichtsgröße, Schärfe und Belichtung im Gesicht, Kopfdrehung.
Fürs Set: Ausreißer (andere Person), Fast-Duplikate, Vielfalt von Kleidung, Hintergrund und Blickwinkel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # Fotos von Sony- und iPhone-Kameras (HEIF/HEIC)
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass

from . import config

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".hif", ".heif", ".heic")

# Schwellen, kalibriert an zwei Sets (ein Raum/ein Shirt gegen 15 Outfits/Orte), Dezember 2026
MIN_FACE_PX = 256          # Gesicht im Original mindestens so groß (kürzere Kante)
MIN_SHARPNESS = 60         # Laplace-Varianz im Gesicht, auf 256 px skaliert
MAX_CLIP = 0.10            # Anteil ausgefressener/abgesoffener Pixel im Gesicht
DUPLICATE = 0.95           # Kosinus der Gesichtsmerkmale
OTHER_PERSON = 0.5         # Kosinus zum Mittel des Sets
SIDE_VIEW = 0.3            # Nasenversatz relativ zum Augenabstand
MIN_VARIETY = 0.35         # 1 - mittlere Histogramm-Korrelation
SMALL_ONLY = 0.02          # nur Gesichter unter 2 % der Bildfläche gefunden: kleiner noch einmal suchen


def _iou(a, b) -> float:
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return float(inter / (aw * ah + bw * bh - inter + 1e-9))


@dataclass
class Photo:
    path: Path
    width: int = 0
    height: int = 0
    faces: int = 0
    face_px: int = 0
    sharpness: float = 0.0
    clip_pct: float = 0.0
    brightness: float = 0.0
    turn: float = 0.0
    identity: float = 0.0
    problems: list[str] = field(default_factory=list)
    box: tuple[float, float, float, float] | None = None
    _emb: np.ndarray | None = None
    _h_clothes: np.ndarray | None = None
    _h_back: np.ndarray | None = None

    def public(self) -> dict:
        return {
            "bild": self.path.name, "breite": self.width, "hoehe": self.height, "gesichter": self.faces,
            "gesicht_px": self.face_px, "schaerfe": round(self.sharpness), "clipping_pct": round(self.clip_pct, 1),
            "helligkeit": round(self.brightness), "drehung": round(self.turn, 2), "identitaet": round(self.identity, 3),
            "probleme": self.problems, "ok": not self.problems,
        }


class FaceModels:
    """Lädt YuNet und SFace einmal."""

    def __init__(self) -> None:
        self.det = cv2.FaceDetectorYN.create(str(config.YUNET), "", (320, 320), 0.8)
        self.rec = cv2.FaceRecognizerSF.create(str(config.SFACE), "")

    def detect(self, bgr: np.ndarray):
        faces = self._detect_once(bgr)
        h, w = bgr.shape[:2]
        if faces and max(f[2] * f[3] for f in faces) >= SMALL_ONLY * w * h:
            return faces
        # YuNet übersieht Gesichter, die einen großen Teil des Bildes füllen, und findet dann höchstens ein kleines
        # im Hintergrund (Plakat hinter einem Selfie). Darum sucht es kleiner noch einmal. Der zweite Durchgang
        # zählt nur, wenn er ein größeres Gesicht findet, das der erste nicht hatte. Was der erste gefunden hat,
        # bleibt mit seinen Koordinaten aus der vollen Auflösung erhalten.
        biggest = max((f[2] * f[3] for f in faces), default=0.0)
        for side in (800, 640, 400):
            s = side / max(h, w)
            if s >= 1:
                continue
            small = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            new = []
            for f in self._detect_once(small):
                f = f.copy()
                f[:14] = f[:14] / s  # Box (4) und fünf Landmarken (10) zurück auf die Originalgröße, der Score bleibt
                if all(_iou(f, g) < 0.3 for g in faces):
                    new.append(f)
            if new and max(f[2] * f[3] for f in new) > biggest:
                return new + faces
        return faces

    def _detect_once(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(bgr)
        return [] if faces is None else list(faces)

    def embed(self, bgr: np.ndarray, face) -> np.ndarray:
        e = self.rec.feature(self.rec.alignCrop(bgr, face)).flatten()
        return e / np.linalg.norm(e)


def load_rgb(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _hist(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], mask, [24, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def analyze(path: Path, fm: FaceModels, work_size: int = 1600) -> Photo:
    p = Photo(path=path)
    try:
        im = load_rgb(path)
    except Exception as exc:  # unlesbare Datei
        p.problems.append(f"unlesbar ({exc.__class__.__name__})")
        return p
    p.width, p.height = im.size
    scale = min(1.0, work_size / max(im.size))
    if scale < 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    faces = fm.detect(bgr)
    p.faces = len(faces)
    if not faces:
        p.problems.append("kein Gesicht gefunden")
        return p
    face = max(faces, key=lambda f: f[2] * f[3])
    if len(faces) > 1:
        # kleinere Gesichter im Hintergrund (Poster, Bildschirm) stören nur, wenn sie groß sind
        second = sorted(faces, key=lambda f: f[2] * f[3])[-2]
        if second[2] * second[3] > 0.25 * face[2] * face[3]:
            p.problems.append(f"{len(faces)} Gesichter")
    x, y, w, h = (int(v) for v in face[:4])
    lm = face[4:14].reshape(5, 2)  # Augen r/l, Nase, Mundwinkel r/l
    p.box = tuple(float(v) / scale for v in face[:4])
    p.face_px = int(min(w, h) / scale)
    if p.face_px < MIN_FACE_PX:
        p.problems.append("Gesicht zu klein")
    gray = cv2.cvtColor(bgr[max(0, y):y + h, max(0, x):x + w], cv2.COLOR_BGR2GRAY)
    if gray.size:
        p.sharpness = float(cv2.Laplacian(cv2.resize(gray, (256, 256)), cv2.CV_64F).var())
        p.clip_pct = float(((gray < 8) | (gray > 248)).mean()) * 100
        p.brightness = float(gray.mean())
    if p.sharpness < MIN_SHARPNESS:
        p.problems.append("Gesicht unscharf")
    if p.clip_pct > MAX_CLIP * 100 or p.brightness < 60 or p.brightness > 200:
        p.problems.append("Belichtung im Gesicht")
    eye_mid = (lm[0] + lm[1]) / 2
    p.turn = float((lm[2][0] - eye_mid[0]) / (np.linalg.norm(lm[0] - lm[1]) + 1e-6))
    p._emb = fm.embed(bgr, face)
    m_cl = np.zeros((H, W), np.uint8)
    m_cl[min(H - 1, y + int(1.3 * h)):H, max(0, x - w // 2):min(W, x + w + w // 2)] = 255
    m_bg = np.full((H, W), 255, np.uint8)
    m_bg[max(0, y - h // 2):H, max(0, x - w):min(W, x + 2 * w)] = 0
    p._h_clothes, p._h_back = _hist(bgr, m_cl), _hist(bgr, m_bg)
    return p


def _variety(hs: list[np.ndarray]) -> float | None:
    if len(hs) < 2:
        return None
    s = [cv2.compareHist(hs[i], hs[j], cv2.HISTCMP_CORREL) for i in range(len(hs)) for j in range(i + 1, len(hs))]
    return round(1 - float(np.mean(s)), 3)


def check_set(folder: Path, progress=None) -> dict:
    """Bewertet alle Fotos eines Ordners. ``progress(i, n)`` wird nach jedem Foto aufgerufen."""
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in IMAGE_EXT)
    fm = FaceModels()
    photos = []
    for i, f in enumerate(files):
        photos.append(analyze(f, fm))
        if progress:
            progress(i + 1, len(files))
    with_face = [p for p in photos if p._emb is not None]
    if with_face:
        E = np.stack([p._emb for p in with_face])
        mean = E.mean(0)
        mean /= np.linalg.norm(mean)
        for i, p in enumerate(with_face):
            p.identity = float(E[i] @ mean)
            if p.identity < OTHER_PERSON:
                p.problems.append("andere Person?")
            sims = E @ E[i]
            sims[i] = 0
            j = int(sims.argmax())
            if sims[j] > DUPLICATE and i > j:  # nur das zweite Foto eines Paars markieren
                p.problems.append(f"fast gleich wie {with_face[j].path.name}")
    usable = [p for p in photos if not p.problems]
    summary = {
        "bilder": len(photos),
        "brauchbar": len(usable),
        "vielfalt_kleidung": _variety([p._h_clothes for p in usable]),
        "vielfalt_hintergrund": _variety([p._h_back for p in usable]),
        "anteil_seitlich": round(float(np.mean([abs(p.turn) > SIDE_VIEW for p in usable])), 2) if usable else None,
    }
    summary["hinweise"] = hints(summary)
    summary["ampel"] = traffic_light(summary)
    return {"set": summary, "bilder": [p.public() for p in photos]}


def hints(s: dict) -> list[str]:
    out = []
    n = s["brauchbar"]
    if n < 15:
        out.append(f"Nur {n} brauchbare Fotos. Ideal sind 20 bis 30.")
    elif n > 40:
        out.append(f"{n} Fotos sind mehr als nötig. 20 bis 30 gute reichen, das Training wird sonst nur länger.")
    if s["vielfalt_kleidung"] is not None and s["vielfalt_kleidung"] < MIN_VARIETY:
        out.append("Fast überall die gleiche Kleidung. Das Modell lernt sie sonst mit: Fotos in anderen Outfits ergänzen.")
    if s["vielfalt_hintergrund"] is not None and s["vielfalt_hintergrund"] < MIN_VARIETY:
        out.append("Fast überall der gleiche Hintergrund. Das Modell lernt den Raum sonst mit: Fotos an anderen Orten ergänzen.")
    if s["anteil_seitlich"] is not None and s["anteil_seitlich"] < 0.15:
        out.append("Kaum seitliche Ansichten. Ergänze 4 bis 5 Fotos im Halbprofil.")
    return out


def traffic_light(s: dict) -> str:
    if s["brauchbar"] < 10:
        return "rot"
    if s["hinweise"]:
        return "gelb" if s["brauchbar"] >= 15 else "rot"
    return "gruen"


def autocrop(src: Path, dst: Path, fm: FaceModels, max_side: int = 2048) -> bool:
    """Schneidet auf Kopf und Schultern zu (Gesicht oben im Drittel), damit das Gesicht groß genug im Bild ist."""
    im = load_rgb(src)
    W, H = im.size
    s = min(1.0, 1600 / max(W, H))
    small = cv2.cvtColor(np.asarray(im.resize((int(W * s), int(H * s)))), cv2.COLOR_RGB2BGR)
    faces = fm.detect(small)
    if not faces:
        return False
    f = max(faces, key=lambda a: a[2] * a[3])
    x, y, w, h = (v / s for v in f[:4])
    cx, cy, fs = x + w / 2, y + h / 2, max(w, h)
    cw, ch = min(3.2 * fs, W), min(4.0 * fs, H)
    left = min(max(0, cx - cw / 2), W - cw)
    top = min(max(0, cy - 0.38 * ch), H - ch)
    crop = im.crop((int(left), int(top), int(left + cw), int(top + ch)))
    crop.thumbnail((max_side, max_side), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst, quality=95)
    return True


def similarity(reference_dir: Path, images: list[Path]) -> list[dict]:
    """Ähnlichkeit erzeugter Bilder zur echten Person (Kosinus zum Mittel der Referenzfotos).
    SFace: ab 0,363 gilt es als dieselbe Person, echte Fotos derselben Person liegen meist bei 0,85 bis 0,95."""
    fm = FaceModels()
    refs = []
    for f in sorted(Path(reference_dir).iterdir()):
        if f.suffix.lower() in IMAGE_EXT:
            p = analyze(f, fm)
            if p._emb is not None:
                refs.append(p._emb)
    if not refs:
        return []
    mean = np.mean(refs, 0)
    mean /= np.linalg.norm(mean)
    out = []
    for img in images:
        p = analyze(img, fm)
        out.append({"bild": img.name, "aehnlichkeit": None if p._emb is None else round(float(p._emb @ mean), 3)})
    return out
