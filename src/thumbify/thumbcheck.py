"""Thumbnail-Check: misst typische Muster guter YouTube-Thumbnails und gibt Hinweise.

Wichtig: Es gibt kein Richtig oder Falsch. Die Muster funktionieren in vielen Nischen, aber nicht in allen
(ein Tutorial mit Screenshot kann ohne Gesicht besser laufen als mit). Deshalb gibt der Check keine Note,
sondern zeigt, welche Muster ein Bild erfüllt, und schlägt vor, was man ausprobieren kann.

Alles läuft lokal mit OpenCV (YuNet/SFace wie beim Set-Check), ohne Grafikkarte, in Sekundenbruchteilen.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import textfinder
from .facecheck import FaceModels, load_rgb

# Arbeitsgröße 16:9 und die kleinste Ansicht auf YouTube (Vorschläge neben dem Video, Desktop)
W, H = 1280, 720
SMALL = (168, 94)

# Schwellen, kalibriert an 50 echten Thumbnails eines Tech-Kanals und erzeugten Bildern (Dezember 2026)
FACE_MIN = 0.20            # Gesichtshöhe / Bildhöhe: darunter wird es in der kleinsten Ansicht winzig
FACE_HUGE = 0.85           # darüber ist das Gesicht angeschnitten, kaum Platz für etwas anderes
FACE_TINY = 0.08           # kleinere Gesichter (Screenshots, Poster) zählen nicht als Gesichts-Thumbnail
SECOND_FACE = 0.30         # weiteres Gesicht ab diesem Flächenanteil des Hauptgesichts
SHARP_MIN = 60             # Laplace-Varianz im Gesicht (256 px)
SUBJECT_DELTA = 18.0       # Farbabstand (Lab) zwischen Motiv und Hintergrund
CONTRAST_MIN = 0.17        # Standardabweichung der Helligkeit (0..1)
COLOR_MIN = 35.0           # Farbigkeit nach Hasler & Süsstrunk (ab ~33 „deutlich farbig“)
BRIGHT_MIN, BRIGHT_MAX = 0.22, 0.80   # mittlere Helligkeit
FACE_BRIGHT_MIN = 0.30     # Gesicht nicht im Dunkeln
CLUTTER_MAX = 0.11         # Kantendichte im Hintergrund
CALM_ZONE = 0.05           # Kantendichte, ab der eine Zone als ruhig gilt (Platz für Text)
# Text: nach Lesbarkeit festgelegt, nicht an vorhandenen Thumbnails kalibriert
TEXT_MIN_PX = 7            # Buchstabenhöhe der größten Schrift in der kleinsten Ansicht
TEXT_READ_PX = 4           # kleinere Schrift (Screenshots, Aufdrucke) zählt nicht als Thumbnail-Text
TEXT_MAX_CHARS = 30        # grob 5 bis 6 Wörter
TEXT_FACE = 0.12           # verdeckter Anteil des Gesichts
DAUER = (0.80, 0.84)       # ab hier (x, y) liegt in kleinen Ansichten die Videolänge
SIMILAR_MIN = 0.36         # SFace: ab hier dieselbe Person


@dataclass
class Muster:
    id: str
    titel: str
    passt: bool | None      # None = nur Info, nicht messbar
    wert: str
    tipp: str

    def public(self) -> dict:
        status = "info" if self.passt is None else ("passt" if self.passt else "hinweis")
        # Prompt-Bausteine aus dem Tipp (englisch, in Anführungszeichen), zum Übernehmen in die Idee
        bausteine = re.findall(r'"([^"]+)"', self.tipp) if status == "hinweis" else []
        return {"id": self.id, "titel": self.titel, "status": status, "wert": self.wert,
                "tipp": self.tipp, "bausteine": bausteine}


def _colorfulness(rgb: np.ndarray) -> float:
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def _edges(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    e = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 80, 160) > 0
    if mask is None:
        return float(e.mean())
    return float(e[mask].mean()) if mask.any() else 0.0


def measure(path: Path, fm: FaceModels | None = None, reference: np.ndarray | None = None) -> dict:
    """Rohe Messwerte eines Bildes (für Kalibrierung und Anzeige)."""
    fm = fm or FaceModels()
    im = load_rgb(path)
    src_size = im.size
    # auf 16:9 bringen wie YouTube (mittig beschneiden), dann Arbeitsgröße
    w0, h0 = im.size
    if abs(w0 / h0 - 16 / 9) > 0.02:
        if w0 / h0 > 16 / 9:
            nw = int(h0 * 16 / 9)
            im = im.crop(((w0 - nw) // 2, 0, (w0 - nw) // 2 + nw, h0))
        else:
            nh = int(w0 * 9 / 16)
            im = im.crop((0, (h0 - nh) // 2, w0, (h0 - nh) // 2 + nh))
    im = im.resize((W, H), Image.LANCZOS)
    rgb = np.asarray(im)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    m: dict = {"quelle": list(src_size), "helligkeit": float(gray.mean() / 255), "kontrast": float(gray.std() / 255),
               "farbigkeit": _colorfulness(rgb)}
    faces = [f for f in sorted(fm.detect(bgr), key=lambda f: f[2] * f[3], reverse=True) if f[3] / H >= FACE_TINY]
    m["gesichter"] = len(faces)
    subject = np.zeros((H, W), bool)
    if faces:
        f = faces[0]
        x, y, w, h = (float(v) for v in f[:4])
        m["gesicht_box"] = [x / W, y / H, w / W, h / H]
        m["gesicht_hoehe"] = h / H
        m["gesicht_klein_px"] = round(h / H * SMALL[1])
        m["zweites_gesicht"] = any(g[2] * g[3] >= SECOND_FACE * w * h for g in faces[1:])
        xi, yi, wi, hi = int(max(0, x)), int(max(0, y)), int(w), int(h)
        fg = gray[yi:yi + hi, xi:xi + wi]
        m["schaerfe"] = float(cv2.Laplacian(cv2.resize(fg, (256, 256)), cv2.CV_64F).var()) if fg.size else 0.0
        m["gesicht_helligkeit"] = float(fg.mean() / 255) if fg.size else 0.0
        lm = f[4:14].reshape(5, 2)
        eye_mid = (lm[0] + lm[1]) / 2
        m["blick"] = float((lm[2][0] - eye_mid[0]) / (np.linalg.norm(lm[0] - lm[1]) + 1e-6))
        # Motiv grob: Kopf plus Oberkörper darunter
        subject[int(max(0, y - 0.35 * h)):H, int(max(0, x - 0.9 * w)):int(min(W, x + w + 0.9 * w))] = True
        if reference is not None:
            emb = fm.embed(bgr, f)
            m["aehnlichkeit"] = float(emb @ reference)
    else:
        # ohne Gesicht: Bildmitte als Motiv annehmen
        subject[int(0.2 * H):int(0.9 * H), int(0.3 * W):int(0.7 * W)] = True
    bg = ~subject
    m["motiv_abstand"] = float(np.linalg.norm(lab[subject].mean(0) - lab[bg].mean(0))) if bg.any() else 0.0
    m["unruhe"] = _edges(gray, bg)
    # ruhige Zone für Text: linkes/rechtes Drittel und oberes Viertel, jeweils ohne Motiv
    zones = {"links": (slice(0, H), slice(0, W // 3)), "rechts": (slice(0, H), slice(2 * W // 3, W)),
             "oben": (slice(0, H // 4), slice(0, W))}
    zd = {}
    for name, (ys, xs) in zones.items():
        mask = np.zeros((H, W), bool)
        mask[ys, xs] = True
        mask &= bg
        if mask.sum() > 0.08 * W * H:
            zd[name] = _edges(gray, mask)
    m["zonen"] = zd
    # Ecke unten rechts: dort blendet YouTube die Videolänge ein
    corner = np.zeros((H, W), bool)
    corner[int(0.84 * H):, int(0.80 * W):] = True
    m["ecke_motiv"] = float((corner & subject).sum() / corner.sum()) if faces else 0.0
    if faces:
        fx, fy, fw, fh = m["gesicht_box"]
        m["ecke_gesicht"] = fx + fw > 0.80 and fy + fh > 0.84
    else:
        m["ecke_gesicht"] = False
    texte = textfinder.finde(bgr)
    if texte is not None:
        gross = [t for t in texte if t.hoehe * SMALL[1] >= TEXT_READ_PX]
        m["text_px"] = round(gross[0].hoehe * SMALL[1], 1) if gross else 0.0
        m["text_zeichen"] = round(sum(t.zeichen for t in gross))
        m["text_wort"] = any(t.zeichen >= 3 for t in gross)
        m["text_ecke"] = any(t.box[2] > DAUER[0] + 0.02 and t.box[3] > DAUER[1] + 0.02 for t in gross)
        m["text_gesicht"] = 0.0
        if faces and gross:
            fx, fy, fw, fh = m["gesicht_box"]
            maske = np.zeros((H, W), np.uint8)
            for t in gross:
                cv2.fillPoly(maske, [(t.ecken * [W, H]).astype(np.int32)], 1)
            teil = maske[int(max(0, fy) * H):int((fy + fh) * H), int(max(0, fx) * W):int((fx + fw) * W)]
            m["text_gesicht"] = float(teil.mean()) if teil.size else 0.0
    return m


def evaluate(m: dict, fertig: bool = False) -> list[Muster]:
    """Macht aus den Messwerten Muster mit Hinweisen. Formuliert bewusst als Vorschlag, nicht als Urteil.
    ``fertig``: ein fertiges Thumbnail (mit Text) statt eines Rohbilds, dann entfällt „Platz für Text“."""
    out: list[Muster] = []
    if m["gesichter"]:
        fh = m["gesicht_hoehe"]
        ok = FACE_MIN <= fh <= FACE_HUGE
        tipp = ("Das Gesicht füllt fast das ganze Bild. Für ein Detail oder Text daneben etwas weiter weg gehen (\"medium shot\")."
                if fh > FACE_HUGE else
                "Das Gesicht ist klein. In der Vorschlagsliste ist es dann nur ein paar Pixel hoch. Näher ran: \"close-up\" oder \"head and shoulders\" in die Idee schreiben."
                if fh < FACE_MIN else "Das Gesicht ist auch in der kleinsten Ansicht gut zu erkennen.")
        out.append(Muster("gesicht", "Gesicht gut erkennbar", ok,
                          f"{round(fh * 100)} % der Bildhöhe, {m['gesicht_klein_px']} px in der kleinsten Ansicht", tipp))
        out.append(Muster("ein_gesicht", "Ein klarer Blickfang", not m["zweites_gesicht"],
                          f"{m['gesichter']} Gesicht(er) erkannt",
                          "Ein zweites großes Gesicht im Bild. Bei KI-Bildern oft ein Fehler (doppelte Person), dann neu erzeugen. Wenn es gewollt ist, ignorieren."
                          if m["zweites_gesicht"] else "Ein Gesicht zieht den Blick, nichts konkurriert damit."))
        out.append(Muster("schaerfe", "Gesicht scharf", m["schaerfe"] >= SHARP_MIN, f"Schärfe {round(m['schaerfe'])}",
                          "Das Gesicht wirkt weich. Final-Modus statt Vorschau nutzen, nachschärfen (Knopf „Aufhellen und schärfen“) oder einen anderen Seed probieren."
                          if m["schaerfe"] < SHARP_MIN else "Das Gesicht ist scharf genug."))
        out.append(Muster("gesicht_licht", "Gesicht gut beleuchtet", m["gesicht_helligkeit"] >= FACE_BRIGHT_MIN,
                          f"Helligkeit im Gesicht {round(m['gesicht_helligkeit'] * 100)} %",
                          "Das Gesicht liegt im Dunkeln. \"bright key light on the face\" ergänzen."
                          if m["gesicht_helligkeit"] < FACE_BRIGHT_MIN else "Das Gesicht ist hell genug, auch im Dark Mode."))
        if "aehnlichkeit" in m and m.get("text_gesicht", 0) <= TEXT_FACE:  # verdeckt: nicht vergleichbar
            a = m["aehnlichkeit"]
            out.append(Muster("aehnlichkeit", "Sieht aus wie du", a >= SIMILAR_MIN, f"Ähnlichkeit {a:.2f}",
                              "Das Gesicht ähnelt dir kaum. Anderen Seed probieren oder die Stärke des LoRA erhöhen."
                              if a < SIMILAR_MIN else "Das Gesicht wird als du erkannt."))
    else:
        out.append(Muster("gesicht", "Gesicht im Bild", None, "kein Gesicht erkannt",
                          "Kein Gesicht. Das muss nicht schlecht sein (Produkt- oder Screenshot-Thumbnails laufen in manchen Nischen besser). "
                          "Wenn du selbst drauf sein willst: Idee mit Person und Gesichtsausdruck beschreiben."))
    d = m["motiv_abstand"]
    out.append(Muster("abheben", "Motiv hebt sich ab", d >= SUBJECT_DELTA, f"Farbabstand {round(d)}",
                      "Motiv und Hintergrund sind sich ähnlich. Kontrastfarbe für den Hintergrund probieren, z. B. \"plain bright yellow background\" oder \"dark background with rim light\"."
                      if d < SUBJECT_DELTA else "Motiv und Hintergrund unterscheiden sich deutlich."))
    out.append(Muster("kontrast", "Kräftiger Kontrast", m["kontrast"] >= CONTRAST_MIN, f"{round(m['kontrast'] * 100)} %",
                      "Das Bild wirkt flach. Nachbearbeiten (Knopf „Aufhellen und schärfen“) oder mehr Hell-Dunkel in die Idee: \"dramatic lighting\", \"high contrast\"."
                      if m["kontrast"] < CONTRAST_MIN else "Genug Hell-Dunkel, das Bild wirkt auch klein."))
    out.append(Muster("farbe", "Kräftige Farben", m["farbigkeit"] >= COLOR_MIN, f"Farbigkeit {round(m['farbigkeit'])}",
                      "Eher blasse Farben. Neben anderen Thumbnails fällt ein Bild mit einer kräftigen Akzentfarbe mehr auf (z. B. \"vivid orange and blue\")."
                      if m["farbigkeit"] < COLOR_MIN else "Die Farben sind kräftig."))
    b = m["helligkeit"]
    out.append(Muster("helligkeit", "Nicht zu dunkel, nicht zu hell", BRIGHT_MIN <= b <= BRIGHT_MAX, f"{round(b * 100)} %",
                      "Sehr dunkles Bild. Im Dark Mode von YouTube verschwimmt es mit dem Hintergrund. Ein dunkler Look kann gewollt sein, dann zumindest aufhellen (Knopf „Aufhellen und schärfen“). Sonst heller ausleuchten: \"bright, well-lit scene\"." if b < BRIGHT_MIN else
                      "Sehr helles Bild. Im Light Mode verschwimmt es mit dem weißen Hintergrund." if b > BRIGHT_MAX else
                      "Die Helligkeit passt für Light und Dark Mode."))
    u = m["unruhe"]
    out.append(Muster("ruhe", "Ruhiger Hintergrund", u <= CLUTTER_MAX, f"Kantendichte {round(u * 100)} %",
                      "Viele Details im Hintergrund. Klein wirkt das unruhig. \"simple background\" oder \"blurred background\" probieren."
                      if u > CLUTTER_MAX else "Der Hintergrund lenkt nicht vom Motiv ab."))
    calm = sorted((v, k) for k, v in m["zonen"].items() if v <= CALM_ZONE)
    if not fertig:
        out.append(Muster("textplatz", "Platz für Text", bool(calm),
                      ("ruhige Fläche " + ", ".join(k for _, k in calm)) if calm else "keine ruhige Fläche",
                      f"Wenn du Text ergänzt: {calm[0][1]} ist Platz. Wenige große Wörter, die den Titel ergänzen statt ihn zu wiederholen." if calm else
                      "Keine ruhige Fläche für Text. Entweder ohne Text arbeiten oder das Motiv zur Seite rücken (\"subject on the right side, empty space on the left\")."))
    corner_hit = m["ecke_gesicht"]
    out.append(Muster("ecke", "Gesicht nicht unten rechts", not corner_hit, "Gesicht in der Ecke" if corner_hit else "frei",
                      "Unten rechts blendet YouTube die Videolänge ein und verdeckt einen Teil des Gesichts. Motiv etwas höher oder zur Mitte rücken."
                      if corner_hit else "Die Videolängen-Anzeige unten rechts verdeckt kein Gesicht. Text oder Produktdetails dort trotzdem vermeiden."))
    out += _text_muster(m, fertig)
    out.append(Muster("emotion", "Ausdruck und Aussage", None, "selbst prüfen",
                      "Nicht messbar: Passt der Gesichtsausdruck zur Aussage des Videos? Ergänzt das Bild den Titel, statt ihn zu wiederholen?"))
    return out


def _text_muster(m: dict, fertig: bool) -> list[Muster]:
    if not fertig:
        if "text_px" not in m:
            return []
        da = m["text_wort"]  # einzelne Zeichen (z. B. ein gewünschtes Fragezeichen) zählen nicht
        return [Muster("schrift", "Keine KI-Schrift im Bild", not da, "Schrift erkannt" if da else "keine Schrift",
                       "Das Modell hat Schrift ins Bild gemalt (Monitor, Schild, Shirt). Die ist oft Kauderwelsch. "
                       "Anderen Seed probieren und Text lieber selbst setzen (Knopf „Text“)." if da else
                       "Keine größere Schrift vom Modell. Eigenen Text setzt du mit dem Knopf „Text“.")]
    if "text_px" not in m:
        return [Muster("text", "Text", None, "nicht geprüft", "Das Modell für die Texterkennung fehlt. install.bat noch einmal ausführen.")]
    if not m["text_px"]:
        return [Muster("text", "Text", None, "kein größerer Text erkannt",
                       "Ohne Text kann gut funktionieren, wenn das Bild allein neugierig macht. Wenn du Text willst: wenige große Wörter.")]
    px, n = m["text_px"], m["text_zeichen"]
    return [
        Muster("text_gross", "Text groß genug", px >= TEXT_MIN_PX, f"größte Schrift {px:.0f} px hoch in der kleinsten Ansicht",
               "Selbst die größte Schrift ist in der Vorschlagsliste kaum lesbar. Weniger Wörter, dafür deutlich größer."
               if px < TEXT_MIN_PX else "Die größte Schrift bleibt auch klein lesbar."),
        Muster("text_menge", "Wenig Text", n <= TEXT_MAX_CHARS, f"etwa {n} Zeichen",
               "Viel Text für einen kurzen Blick. Auf die zwei, drei wichtigsten Wörter kürzen, der Rest steht im Titel."
               if n > TEXT_MAX_CHARS else "Der Text ist schnell erfasst."),
        Muster("text_ecke", "Text nicht unter der Videolänge", not m["text_ecke"], "Text unten rechts" if m["text_ecke"] else "frei",
               "Unten rechts blendet YouTube die Videolänge ein und verdeckt dort Text. Nach links oder oben schieben."
               if m["text_ecke"] else "Die Videolänge verdeckt keinen Text."),
        Muster("text_gesicht", "Text verdeckt das Gesicht nicht", m["text_gesicht"] <= TEXT_FACE, f"{round(m['text_gesicht'] * 100)} % des Gesichts",
               "Text liegt über dem Gesicht. Gesicht und Ausdruck frei lassen, Text daneben setzen."
               if m["text_gesicht"] > TEXT_FACE else "Das Gesicht ist frei."),
    ]


def check(path: Path, fm: FaceModels | None = None, reference: np.ndarray | None = None, fertig: bool = False) -> dict:
    m = measure(path, fm, reference)
    ms = evaluate(m, fertig)
    measured = [x for x in ms if x.passt is not None]
    return {"bild": Path(path).name, "muster": [x.public() for x in ms], "erfuellt": sum(1 for x in measured if x.passt),
            "gesamt": len(measured), "messwerte": {k: v for k, v in m.items() if k not in ("zonen",)} | {"zonen": m["zonen"]}}


def reference_embedding(folder: Path, fm: FaceModels) -> np.ndarray | None:
    """Mittleres Gesichtsmerkmal der Trainingsfotos (für die Ähnlichkeit)."""
    from .facecheck import IMAGE_EXT, analyze

    embs = []
    for f in sorted(Path(folder).iterdir()):
        if f.suffix.lower() in IMAGE_EXT:
            p = analyze(f, fm)
            if p._emb is not None:
                embs.append(p._emb)
    if not embs:
        return None
    mean = np.mean(embs, 0)
    return mean / np.linalg.norm(mean)


def aufbereiten(src: Path, dst: Path, target: float = 0.32) -> Path:
    """Einfache Nachbearbeitung als Kopie: Tonwerte spreizen, zu dunkle Bilder aufhellen, Farben etwas kräftiger,
    leicht nachschärfen. KI-Rohbilder sind meist dunkler, flacher und weicher als fertig bearbeitete Thumbnails."""
    from PIL import ImageEnhance, ImageFilter

    luma = np.array([0.299, 0.587, 0.114], np.float32)
    a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) / 255
    lo, hi = np.percentile(a @ luma, (0.5, 99.5))
    a = np.clip((a - lo) / max(hi - lo, 1e-3), 0, 1)
    mean = float((a @ luma).mean())
    if mean < target:
        a = a ** max(0.55, np.log(target) / np.log(max(mean, 1e-3)))
    out = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    out = ImageEnhance.Color(out).enhance(1.15).filter(ImageFilter.UnsharpMask(radius=2, percent=90, threshold=2))
    out.save(dst)
    return dst
