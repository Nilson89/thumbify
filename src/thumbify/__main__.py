"""Start: python -m thumbify  (öffnet die Oberfläche unter http://127.0.0.1:7860).

Mit einem Befehl dahinter läuft derselbe Job wie in der Oberfläche, nur im Terminal:
    python -m thumbify modelle                             fehlende Modelle laden
    python -m thumbify set <name> <foto oder ordner> ...   Set anlegen, Fotos hinzufügen, prüfen
    python -m thumbify captions <set> --trigger n1lsn      Bildbeschreibungen
    python -m thumbify train <lora> --set <set>            LoRA trainieren
    python -m thumbify thumbs <lora> "<idee>" [-n 4]       Thumbnails erzeugen
Exit-Codes: 0 fertig, 1 fehlgeschlagen, 2 falsche Eingabe, 130 abgebrochen (Strg+C).
"""
from __future__ import annotations

import argparse
import re
import signal
import sys
import time
import webbrowser
from pathlib import Path

JOB_BEFEHLE = ("captions", "train", "thumbs")  # brauchen die Grafikkarte
INTERVALL = 5.0  # Sekunden zwischen zwei Fortschrittszeilen, wenn die Ausgabe in eine Datei geht

# Meldungen von argparse, die sonst englisch im Terminal stehen
_MELDUNGEN = [
    (r"the following arguments are required: (.+)", "Es fehlt: {0}"),
    (r"unrecognized arguments: (.+)", "Unbekannte Angabe: {0}"),
    (r"argument (.+): expected (?:one|at least one) argument", "{0} braucht einen Wert"),
    (r"argument (.+): invalid (?:int|float) value: (.+)", "{0} erwartet eine Zahl, {1} ist keine"),
    (r"argument (.+): invalid choice: (.+) \(choose from (.+)\)", "{1} gibt es bei {0} nicht, möglich ist: {2}"),
]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        for muster, deutsch in _MELDUNGEN:
            m = re.fullmatch(muster, message)
            if m:
                message = deutsch.format(*m.groups())
                break
        self.exit(2, f"{self.prog}: {message}. Hilfe: python -m {self.prog} --help\n")


def ui_laeuft(host: str, port: int) -> bool:
    """Antwortet unter host:port schon ein thumbify? Dann hat es eine eigene Warteschlange für dieselbe Grafikkarte."""
    import http.client
    import json

    if host in ("", "0.0.0.0", "::"):
        host = "127.0.0.1"
    conn = http.client.HTTPConnection(host, port, timeout=3)
    try:
        conn.request("GET", "/api/status")
        data = json.loads(conn.getresponse().read())
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()
    return isinstance(data, dict) and "modelle" in data and "daten" in data


def _zeile(job) -> str:
    line = f"{job.status} {job.step} {job.progress * 100:5.1f} %" if job.step else job.status
    if job.info.get("s_per_step"):
        line += f"  {job.info.get('step')}/{job.info.get('total')}  {job.info['s_per_step']:.2f} s/Schritt"
    return line


def _wait(job, out=print) -> int:
    """Startet den Job und wartet auf sein Ende. Strg+C bricht ihn ab wie der Knopf in der Oberfläche."""
    from .jobs import get_queue

    q = get_queue()
    q.submit(job)
    tty = out is print and sys.stdout.isatty()
    label, shown, last, abbruch = None, "", -INTERVALL, False
    while True:
        try:
            while job.status in ("wartet", "laeuft"):
                line, now, neu = _zeile(job), time.monotonic(), (job.status, job.step)
                if tty:  # eine Zeile, die sich erneuert; ein neuer Schritt beginnt eine neue
                    sys.stdout.write(("\r" if label in (None, neu) else "\n") + line.ljust(len(shown)))
                    sys.stdout.flush()
                    shown = line
                elif neu != label or (now - last >= INTERVALL and line != shown):
                    out(line)
                    shown, last = line, now
                label = neu
                time.sleep(0.2 if abbruch else 1)
            break
        except KeyboardInterrupt:
            if not abbruch:
                if tty and shown:
                    sys.stdout.write("\n")
                out("Abbruch: der laufende Schritt wird beendet.")
            abbruch = True
            q.cancel(job.id)
    if tty and shown:
        sys.stdout.write("\n")
    out(f"{job.status}{': ' + job.error if job.error else ''}  (Log: {job.log_path})")
    if job.status == "fertig":
        return 0
    return 130 if abbruch else 1


def _fotos(angaben: list[str]) -> list[Path]:
    """Dateien und Ordner aus dem Aufruf. Ein Ordner steht für alle Fotos darin (cmd.exe löst *.jpg nicht auf)."""
    from PIL import Image

    from .facecheck import IMAGE_EXT

    fotos: list[Path] = []
    for angabe in angaben:
        p = Path(angabe)
        if p.is_dir():
            inhalt = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
            if not inhalt:
                raise ValueError(f"Im Ordner {p} liegen keine Fotos")
            fotos += inhalt
        elif not p.is_file():
            raise ValueError(f"Die Datei {p} gibt es nicht")
        elif p.suffix.lower() not in IMAGE_EXT:
            raise ValueError(f"{p.name} ist kein Foto, erlaubt ist: {' '.join(IMAGE_EXT)}")
        else:
            fotos.append(p)
    for f in fotos:
        try:
            with Image.open(f) as im:
                im.verify()
        except (OSError, SyntaxError):
            raise ValueError(f"{f.name} lässt sich nicht als Bild öffnen") from None
    return fotos


def _set_pruefen(name: str) -> None:
    from . import workflows as wf
    from .facecheck import IMAGE_EXT

    bilder = wf.set_dir(name) / "bilder"
    if not bilder.is_dir() or not any(f.suffix.lower() in IMAGE_EXT for f in bilder.iterdir()):
        raise ValueError(f"Das Set {name} gibt es nicht oder es hat keine Fotos")


def cmd_modelle(a) -> int:
    from . import download

    try:
        return download.main()
    except Exception as exc:  # Netz weg, Platte voll: ein Satz statt einer Fehlerliste
        print(f"thumbify modelle: Download fehlgeschlagen: {exc}", file=sys.stderr)
        return 1


def cmd_set(a) -> int:
    from . import config, workflows as wf

    wf.safe_name(a.name)
    fotos = _fotos(a.fotos)
    if not (config.YUNET.exists() and config.SFACE.exists()):
        print("thumbify set: Die Gesichtsmodelle fehlen noch, lade sie zuerst mit: python -m thumbify modelle",
              file=sys.stderr)
        return 1
    n = wf.add_photos(a.name, [(f.name, f.read_bytes()) for f in fotos], not a.nicht_zuschneiden)
    res = wf.run_check(a.name)
    s = res["set"]
    print(f"{n} Fotos hinzugefügt. Set {a.name}: {s['ampel']}, {s['brauchbar']} von {s['bilder']} brauchbar")
    for h in s["hinweise"]:
        print(f"  - {h}")
    for b in res["bilder"]:
        if b["probleme"]:
            print(f"  {b['bild']}: {', '.join(b['probleme'])}")
    return 0


def cmd_captions(a) -> int:
    from . import workflows as wf

    _set_pruefen(a.set)
    trig = a.trigger.strip().lower()
    if not trig.isalnum() or len(trig) > 12:  # dieselbe Regel wie POST /api/sets/{name}/captions
        raise ValueError("Triggerwort: ein Fantasiewort aus Buchstaben und Ziffern, zum Beispiel n1lsn")
    return _wait(wf.caption_job(a.set, trig, a.klasse, a.nur_fehlende))


def cmd_train(a) -> int:
    from . import config, workflows as wf

    name = wf.safe_name(a.lora)
    _set_pruefen(a.set)
    s = config.Settings.load()
    if a.schritte:
        s.train_steps = max(250, min(4000, a.schritte))  # dieselben Grenzen wie POST /api/loras
    rc = _wait(wf.train_job(name, a.set, s))
    if rc == 0:
        m = wf.get_lora(name)
        for c in m["checkpoints"]:
            mark = "*" if c["datei"] == m.get("empfohlen") else " "
            print(f" {mark} Schritt {c['schritt']:>5}  Ähnlichkeit {c['aehnlichkeit']:.3f}")
        print(f"gewählt: {m.get('gewaehlt')}")
    return rc


def cmd_thumbs(a) -> int:
    from . import config, workflows as wf

    if not a.idee.strip():
        raise ValueError("Beschreibe kurz, was auf dem Thumbnail passieren soll")
    try:  # dieselben Grenzen wie POST /api/thumbs
        job = wf.thumb_job(a.lora, a.idee, max(1, min(8, a.n)), a.modus, a.seed, config.Settings.load(),
                           max(0.3, min(1.3, a.staerke)))
    except FileNotFoundError:
        raise ValueError(f"Das LoRA {a.lora} gibt es nicht") from None
    rc = _wait(job)
    if rc == 0:
        for f in sorted((config.THUMBS / job.result["thumb"]).glob("*.png")):
            print(f)
    return rc


def serve(a) -> None:
    from .server import run

    if not a.kein_browser:
        webbrowser.open(f"http://{a.host}:{a.port}")
    run(a.host, a.port)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="thumbify", description="Ohne Befehl startet die Oberfläche im Browser. Mit einem Befehl läuft "
                 "derselbe Job im Terminal, die Oberfläche muss dabei geschlossen sein.",
                 epilog="Exit-Codes: 0 fertig, 1 fehlgeschlagen, 2 falsche Eingabe, 130 abgebrochen (Strg+C).")
    ap.add_argument("--host", default="127.0.0.1", help="Adresse der Oberfläche (Standard: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7860, help="Port der Oberfläche (Standard: 7860)")
    ap.add_argument("--kein-browser", action="store_true", help="Oberfläche starten, ohne den Browser zu öffnen")
    sub = ap.add_subparsers(dest="befehl", metavar="befehl")
    sub.add_parser("modelle", help="fehlende Modelle laden")
    p = sub.add_parser("set", help="Set anlegen, Fotos hinzufügen und prüfen")
    p.add_argument("name", help="Name des Sets")
    p.add_argument("fotos", nargs="+", help="Fotos oder Ordner mit Fotos")
    p.add_argument("--nicht-zuschneiden", action="store_true", help="Fotos nicht auf Kopf und Schultern zuschneiden")
    p = sub.add_parser("captions", help="Bildbeschreibungen erzeugen")
    p.add_argument("set", help="Name des Sets")
    p.add_argument("--trigger", required=True, help="Triggerwort, ein Fantasiewort wie n1lsn")
    p.add_argument("--klasse", default="man", help="englisches Wort für die Person (Standard: man)")
    p.add_argument("--nur-fehlende", action="store_true", help="vorhandene Beschreibungen behalten")
    p = sub.add_parser("train", help="LoRA trainieren")
    p.add_argument("lora", help="Name des neuen LoRA")
    p.add_argument("--set", required=True, help="Name des Sets mit Bildbeschreibungen")
    p.add_argument("--schritte", type=int, help="Trainingsschritte, 250 bis 4000 (Standard: aus den Einstellungen)")
    p = sub.add_parser("thumbs", help="Thumbnails erzeugen")
    p.add_argument("lora", help="Name des LoRA")
    p.add_argument("idee", help="was auf dem Thumbnail passieren soll, am besten englisch")
    p.add_argument("-n", type=int, default=4, help="Anzahl Varianten, 1 bis 8 (Standard: 4)")
    p.add_argument("--modus", choices=["vorschau", "final"], default="final", help="Standard: final")
    p.add_argument("--seed", type=int, help="fester Startwert für wiederholbare Bilder")
    p.add_argument("--staerke", type=float, default=1.0, help="Stärke des LoRA, 0.3 bis 1.3 (Standard: 1.0)")
    return ap


HANDLERS = {"modelle": cmd_modelle, "set": cmd_set, "captions": cmd_captions, "train": cmd_train, "thumbs": cmd_thumbs}


def _abbrechen(signum, frame):
    raise KeyboardInterrupt  # ein beendender Dienst oder timeout(1) bricht den Job ab wie Strg+C


def main() -> None:
    a = parser().parse_args()
    if a.befehl in JOB_BEFEHLE and ui_laeuft(a.host, a.port):
        print(f"thumbify {a.befehl}: Unter http://{a.host}:{a.port} läuft schon thumbify. Schließe die Oberfläche, "
              "bevor du einen Befehl startest, sonst belegen beide die Grafikkarte.", file=sys.stderr)
        sys.exit(1)
    from . import config, geraet

    karte = geraet.apply()  # vor allem anderen: Prozessorgrafik ausblenden
    if karte:
        print(f"thumbify rechnet auf: {karte['name']} ({karte['gb']} GB)")
    if a.befehl is None:
        serve(a)
        return
    config.ensure_dirs()
    signal.signal(signal.SIGTERM, _abbrechen)
    try:
        rc = HANDLERS[a.befehl](a)
    except ValueError as exc:
        print(f"thumbify {a.befehl}: {exc}", file=sys.stderr)
        rc = 2
    except KeyboardInterrupt:
        rc = 130
    sys.exit(rc)


if __name__ == "__main__":
    main()
