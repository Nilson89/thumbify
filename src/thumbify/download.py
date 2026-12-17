"""Lädt die Modelldateien (einmalig, etwa 60 GB). Aufruf: python -m thumbify.download

Läuft auch von selbst: Startet der Server und es fehlen Modelle, lädt er sie im Hintergrund (``start_if_missing``),
die Oberfläche zeigt den Stand. Jede Datei lädt nach ``<ziel>.part``. Liegt dort schon ein Teil, geht es per
HTTP-Range ab dessen Größe weiter. Große Dateien laden in mehreren Segmenten zugleich, jedes in seine eigene Datei
``<ziel>.part.<i>of<n>``, und werden danach zu ``<ziel>.part`` zusammengefügt. Erst wenn Größe und SHA-256
stimmen, bekommt die Datei ihren Namen. Fehler (Netz weg) führen im Server zu einem neuen Versuch mit wachsender
Pause, nie zum Aufgeben.
``THUMBIFY_AUTO_DOWNLOAD=0`` schaltet das automatische Laden ab.

Alle Modelle sind frei nutzbar, auch kommerziell:
- Qwen-Image-2512 (Apache 2.0), aufgeteilt von Comfy-Org
- Qwen-Image-2512-Lightning von lightx2v (Apache 2.0), für die schnelle Vorschau
- OpenCV YuNet und SFace (MIT / Apache 2.0) für den Set-Check, PP-OCRv3 (Apache 2.0) für Text im Thumbnail-Check
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config

HF = [
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/diffusion_models/qwen_image_2512_bf16.safetensors", config.DIT),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", config.VAE),
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors", config.TEXT_ENCODER),
    ("lightx2v/Qwen-Image-2512-Lightning", "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors", config.LIGHTNING),
]
OPENCV = [
    ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     config.YUNET),
    ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
     config.SFACE),
    ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx",
     config.TEXTFINDER),
]
# Kleine Dateien, die sonst erst beim ersten Einsatz geladen würden (landen in HF_HOME im Datenordner):
# Prozessor für die Bildbeschreibungen, Tokenizer und Prozessor für musubi-tuner
SMALL = [
    ("Qwen/Qwen2.5-VL-7B-Instruct", ["*.json", "*.txt", "merges.txt", "vocab.json"]),
    ("Qwen/Qwen-Image", ["tokenizer/*"]),
    ("Qwen/Qwen-Image-Edit", ["processor/*"]),
]

PARALLEL_FROM = 64 * 2 ** 20  # ab dieser Größe lädt eine Datei in Segmenten, darunter lohnt der Aufwand nicht
SEGMENTS = 8

_STATE: dict = {"laeuft": False, "datei": None, "bytes": 0, "gesamt": None, "fertig": None, "fehler": None, "versuch": 0}
_LOCK = threading.Lock()
_RUNNING = False  # ein Download-Thread lebt (auch während er nach einem Fehler wartet)
_SHOW = False  # Aufruf von der Kommandozeile: Fortschritt in die Konsole schreiben
_shown = ""


class Damaged(RuntimeError):
    """Die geladene Datei ist auch beim zweiten Mal nicht die erwartete. Ein weiterer Versuch ändert daran nichts."""


def missing() -> list[Path]:
    return [dst for _, dst in OPENCV if not dst.exists()] + [dst for _, _, dst in HF if not dst.exists()]


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f}"


def _progress(name: str, have: int, total: int | None) -> None:
    global _shown
    _STATE.update(datei=name, bytes=have, gesamt=total)
    text = f"  {_gb(have)} / {_gb(total)} GB" if total else ""
    if _SHOW and text and text != _shown:
        _shown = text
        print("\r" + text, end="", flush=True)


def _hub_file(repo: str, file: str) -> tuple[str, int | None, str | None]:
    """Adresse, Größe und SHA-256 einer Datei auf Hugging Face. Bei LFS-Dateien ist das ETag die SHA-256."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(repo, file)
    meta = get_hf_file_metadata(url)
    etag = (meta.etag or "").lower()
    return url, meta.size, etag if len(etag) == 64 and set(etag) <= set("0123456789abcdef") else None


def _pull(url: str, part: Path, size: int | None) -> int | None:
    """Holt den fehlenden Rest nach ``part`` und gibt die Größe der ganzen Datei zurück, soweit bekannt."""
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:  # gehört nicht zu dieser Datei
        part.unlink()
        have = 0
    if size is not None and have == size:
        return size
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code != 416 or not have:
            raise
        part.unlink()  # der Server hat ab dieser Stelle nichts mehr: der Teil ist zu groß
        return _pull(url, part, size)
    with response:
        if have and response.status != 206:  # der Server kennt Range nicht und schickt die ganze Datei
            have = 0
        rest = response.headers.get("Content-Length")
        total = size if size is not None else have + int(rest) if rest else None
        name = part.name.removesuffix(".part")
        with open(part, "ab" if have else "wb") as f:
            while block := response.read(2 ** 18):
                f.write(block)
                have += len(block)
                _progress(name, have, total)
    if total is not None and have < total:
        raise ConnectionError(f"Verbindung abgebrochen bei {have} von {total} Bytes")
    return total


class _NoRange(Exception):
    """Der Server liefert keine Teilbereiche."""


def _segment_files(part: Path) -> list[Path]:
    name = re.compile(re.escape(part.name) + r"\.\d+of\d+")
    return [p for p in part.parent.iterdir() if name.fullmatch(p.name)]


def _pull_segment(url: str, seg: Path, start: int, end: int, count, stop: threading.Event) -> None:
    """Holt die Bytes ``start`` bis ``end`` (ausschließlich) nach ``seg``, ab dem, was dort schon liegt."""
    have = seg.stat().st_size if seg.exists() else 0
    if have == end - start:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end - 1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise _NoRange
        with open(seg, "ab") as f:
            while not stop.is_set() and (block := response.read(2 ** 18)):
                f.write(block)
                have += len(block)
                count(len(block))
    if have < end - start and not stop.is_set():
        raise ConnectionError(f"Verbindung abgebrochen bei {start + have} von {end} Bytes ({seg.name})")


def _join(part: Path, segs: list[Path], first: int) -> str | None:
    """Hängt die Segmente ab ``first`` an ``part`` an und löscht jedes, sobald es dort sicher steht.

    Gibt die SHA-256 zurück, wenn die Datei dabei von vorn geschrieben wurde.
    """
    h = None if first else hashlib.sha256()
    with open(part, "ab" if first else "wb") as out:
        for seg in segs[first:]:
            with open(seg, "rb") as f:
                while block := f.read(2 ** 22):
                    out.write(block)
                    if h:
                        h.update(block)
            out.flush()
            os.fsync(out.fileno())  # nach einem Stromausfall darf das Segment nicht fehlen, bevor es hier steht
            seg.unlink()
    return h.hexdigest() if h else None


def _pull_parallel(url: str, part: Path, size: int) -> str | None:
    """Lädt die Datei in ``SEGMENTS`` Teilbereichen zugleich und fügt sie zu ``part`` zusammen.

    Der Stand ist allein die Größe der Segmentdateien. Eine große Datei an ihrer Stelle vorab anzulegen und
    hinein zu schreiben wäre kürzer, aber NTFS füllt beim Schreiben weit hinter dem Ende alles davor mit Nullen.
    Gibt die SHA-256 zurück, wenn sie beim Zusammenfügen schon berechnet wurde.

    Was ein neuer Start mit den Resten eines Abbruchs macht:
    - Segmentdateien, kein ``part``: jedes Segment lädt ab seiner Größe weiter, dann zusammenfügen.
    - Segmentdateien einer anderen Anzahl oder größer als ihr Segment: löschen und neu laden.
    - ``part`` und alle Segmente ab dem ersten, das noch da ist, vollständig (Abbruch beim Zusammenfügen):
      ``part`` auf den Anfang dieses Segments kürzen und ab dort weiter anhängen, ohne Anfrage.
    - ``part`` und Segmente, die dazu nicht passen: ``part`` löschen, fehlende Segmente laden.
    - nur ``part`` in voller Größe: prüfen.
    - nur ``part``, kleiner als die Datei: in einem Stück ab dessen Größe weiter.
    In jedem Fall entscheidet am Ende die SHA-256.
    """
    bounds = [(size * i // SEGMENTS, size * (i + 1) // SEGMENTS) for i in range(SEGMENTS)]
    segs = [part.with_name(f"{part.name}.{i + 1}of{SEGMENTS}") for i in range(SEGMENTS)]
    for p in _segment_files(part):
        if p not in segs:  # aus einem Lauf mit anderer Segmentzahl
            p.unlink()
    for seg, (a, b) in zip(segs, bounds):
        if seg.exists() and seg.stat().st_size > b - a:  # gehört nicht zu diesem Segment
            seg.unlink()
    there = [seg.exists() for seg in segs]
    first = 0
    if part.exists():
        have = part.stat().st_size
        if have == size and not any(there):  # fertig zusammengefügt, es fehlten nur Prüfung und Name
            return None
        if 0 < have < size and not any(there):  # Teil eines Downloads in einem Stück
            _pull(url, part, size)
            return None
        # Abbruch beim Zusammenfügen: part reicht mindestens bis zum ersten Segment, das noch da ist, und alle ab
        # dort sind vollständig. Was part ab dieser Stelle schon enthält, steht auch noch in den Segmenten.
        k = there.index(True) if any(there) else 0
        if all(there[k:]) and all(seg.stat().st_size == b - a for seg, (a, b) in zip(segs[k:], bounds[k:])) \
                and have >= bounds[k][0]:
            with open(part, "r+b") as f:
                f.truncate(bounds[k][0])
            first = k
        else:
            part.unlink()
    if not first:
        name = part.name.removesuffix(".part")
        lock = threading.Lock()
        done = [sum(seg.stat().st_size for seg in segs if seg.exists())]
        errors: list[Exception] = []
        stop = threading.Event()

        def count(n: int) -> None:
            with lock:
                done[0] += n
                _progress(name, done[0], size)

        def work(seg: Path, a: int, b: int) -> None:
            try:
                _pull_segment(url, seg, a, b, count, stop)
            except _NoRange as exc:
                stop.set()
                errors.insert(0, exc)
            except Exception as exc:  # die anderen Segmente laden zu Ende, was sie haben
                errors.append(exc)

        _progress(name, done[0], size)
        threads = [threading.Thread(target=work, args=(seg, a, b), daemon=True) for seg, (a, b) in zip(segs, bounds)]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():  # mit Frist, damit Strg+C auch unter Windows ankommt
                t.join(0.5)
        if errors and isinstance(errors[0], _NoRange):
            for seg in segs:
                seg.unlink(missing_ok=True)
            _pull(url, part, size)
            return None
        if errors:
            raise errors[0]
    digest = _join(part, segs, first)
    _progress(part.name.removesuffix(".part"), size, size)
    return digest


def _wrong(part: Path, size: int | None, sha256: str | None, digest: str | None = None) -> str | None:
    have = part.stat().st_size
    if have < 10_000:
        return "Git-LFS-Zeiger statt Datei"
    if size is not None and have != size:
        return f"{have} statt {size} Bytes"
    if sha256 and digest is None:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            while block := f.read(2 ** 22):
                h.update(block)
        digest = h.hexdigest()
    if sha256 and digest != sha256:
        return "Prüfsumme stimmt nicht"
    return None


def _fetch(url: str, dst: Path, size: int | None = None, sha256: str | None = None) -> None:
    """Lädt ``url`` nach ``dst``. Ein Teil aus einem früheren Versuch wird fortgesetzt und am Ende geprüft.

    Passt der Teil nicht zur Datei (zu groß, falsche Prüfsumme), wird er gelöscht und einmal neu geladen.
    """
    part = dst.with_name(dst.name + ".part")
    for last in (False, True):
        total, digest = size, None
        if size is not None and size >= PARALLEL_FROM:
            digest = _pull_parallel(url, part, size)
        else:
            for seg in _segment_files(part):  # die Datei war einmal größer
                seg.unlink()
            total = _pull(url, part, size)
        problem = _wrong(part, total, sha256, digest)
        if problem is None:
            os.replace(part, dst)
            return
        part.unlink()
        if last:  # ohne Prüfsumme (Git-LFS-Zeiger von GitHub) lohnt ein späterer Versuch, mit ihr nicht
            raise (Damaged if sha256 else RuntimeError)(f"Download fehlgeschlagen: {dst.name} ({problem})")


def run(log=print) -> int:
    from huggingface_hub import snapshot_download

    config.ensure_dirs()
    free = shutil.disk_usage(config.MODELS).free / 2 ** 30
    todo = [x for x in HF if not x[2].exists()]
    log(f"Modelle nach {config.MODELS} ({free:.0f} GB frei)")
    if todo and free < 70:
        log("Achtung: unter 70 GB frei. Die Modelle brauchen etwa 60 GB.")
    for url, dst in OPENCV:
        if not dst.exists():
            log(f"- {dst.name}")
            _progress(dst.name, 0, None)
            _fetch(url, dst)
    for repo, file, dst in HF:
        if dst.exists():
            log(f"- {dst.name} ist schon da")
            continue
        log(f"- {dst.name} (von {repo})")
        _progress(dst.name, 0, None)
        url, size, sha256 = _hub_file(repo, file)
        _fetch(url, dst, size, sha256)
        if _SHOW:
            print()
    for repo, patterns in SMALL:
        _progress(repo, 0, None)
        snapshot_download(repo, allow_patterns=patterns)
    # Reste älterer Downloads und der Zwischenspeicher der kleinen Dateien (Xet-Blöcke) werden nicht mehr gebraucht
    shutil.rmtree(config.MODELS / ".hf", ignore_errors=True)
    shutil.rmtree(Path(os.environ["HF_HOME"]) / "xet", ignore_errors=True)
    log("Fertig.")
    return 0


def _background() -> None:
    global _RUNNING
    delay = 30
    while True:
        _STATE.update(laeuft=True, fehler=None, versuch=_STATE["versuch"] + 1)
        try:
            run(log=lambda s: None)
            _STATE.update(laeuft=False, datei=None, fertig=time.time())
            with _LOCK:
                _RUNNING = False
            return
        except Damaged as exc:  # zweimal geladen, zweimal falsch: nicht weiter 40 GB im Kreis laden
            _STATE.update(fehler=str(exc), laeuft=False)
            with _LOCK:
                _RUNNING = False
            return
        except Exception as exc:  # Netz weg, Hugging Face antwortet nicht: warten, dann weiter
            _STATE.update(fehler=f"{exc.__class__.__name__}: {exc}"[:300], laeuft=False)
            time.sleep(delay)
            delay = min(delay * 2, 900)


def start() -> None:
    global _RUNNING
    with _LOCK:
        if _RUNNING:
            return
        _RUNNING = True
        _STATE["laeuft"] = True
    threading.Thread(target=_background, daemon=True, name="modell-download").start()


def start_if_missing() -> None:
    if os.environ.get("THUMBIFY_AUTO_DOWNLOAD", "1") != "0" and missing():
        start()


def state() -> dict:
    return {**_STATE, "aktiv": _RUNNING, "fehlen": [p.name for p in missing()]}


def require(*files: Path) -> None:
    """Bricht mit einer Meldung für die Oberfläche ab, wenn eine der Modelldateien noch fehlt."""
    names = ", ".join(p.name for p in files if not p.exists())
    if not names:
        return
    if not _RUNNING:
        why = f" {_STATE['fehler']}." if _STATE["fehler"] else ""
        raise ValueError(f"Es fehlen Modelldateien: {names}.{why} Starte thumbify neu oder rufe python -m thumbify.download auf.")
    now = "Der Download wartet gerade auf den nächsten Versuch."
    if _STATE["laeuft"] and _STATE["datei"]:
        now = f"Gerade lädt {_STATE['datei']}"
        now += f" ({_gb(_STATE['bytes'])} von {_gb(_STATE['gesamt'])} GB)." if _STATE["gesamt"] else "."
    raise ValueError(f"Die Modelle laden noch, es fehlt: {names}. {now} Bitte starte den Auftrag danach noch einmal.")


def main() -> int:
    """Aufruf von Hand oder aus install.bat: nach einem Netzfehler bis zu fünfmal weitermachen."""
    global _SHOW
    _SHOW = sys.stdout.isatty()
    for delay in (5, 15, 45, 120, 300, None):
        try:
            return run()
        except Damaged as exc:
            print(f"\n{exc}")
            return 1
        except Exception as exc:
            print(f"\nDownload unterbrochen: {exc}")
            if delay is None:
                break
            print(f"Neuer Versuch in {delay} s, der geladene Teil bleibt erhalten.")
            time.sleep(delay)
    print("Abgebrochen. Ein neuer Aufruf macht an derselben Stelle weiter.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
