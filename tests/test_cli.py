"""Befehle ohne Oberfläche: Parser, Exit-Codes, Fortschritt, Strg+C, laufende Oberfläche, Set anlegen mit echten Fotos.

Aufruf: python -m unittest discover -s tests
"""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("THUMBIFY_DATA", tempfile.mkdtemp(prefix="thumbify-test-"))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thumbify import __main__ as cli, config  # noqa: E402
from thumbify.jobs import Job, Step  # noqa: E402


class FakeQueue:
    """Führt den Job in einem Thread aus wie die echte Warteschlange, nur ohne Prozesse."""

    def __init__(self, result="fertig", hold=0.0, steps=()):
        self.result, self.hold, self.steps, self.cancelled = result, hold, steps, []

    def submit(self, job):
        def run():
            job.status = "laeuft"
            for label, n in self.steps:  # n kleine Fortschritte je Schritt, wie ein Training sie meldet
                job.step = label
                for _ in range(n):
                    job.progress += 0.001
                    time.sleep(0.002)
            end = time.time() + self.hold
            while time.time() < end and job.id not in self.cancelled:
                time.sleep(0.05)
            job.status = "abgebrochen" if job.id in self.cancelled else self.result
        threading.Thread(target=run, daemon=True).start()
        return job

    def cancel(self, job_id):
        self.cancelled.append(job_id)


class Status(http.server.BaseHTTPRequestHandler):
    """Antwortet auf /api/status wie thumbify (antwort gesetzt) oder wie ein fremdes Programm."""

    antwort: dict | None = None

    def do_GET(self):
        body = json.dumps(self.antwort).encode() if self.antwort is not None else b"<html>etwas anderes</html>"
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if self.antwort is not None else "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@contextlib.contextmanager
def server(antwort):
    handler = type("H", (Status,), {"antwort": antwort})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_main(*argv, ui=False):
    """Ruft main() wie von der Kommandozeile auf. Ergebnis: Exit-Code und was auf stderr stand."""
    err = io.StringIO()
    with mock.patch.object(sys, "argv", ["thumbify", *argv]), mock.patch("thumbify.geraet.apply", lambda: None), \
            mock.patch.object(cli, "ui_laeuft", lambda host, port: ui, create=True), \
            contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            cli.main()
            code = 0
        except SystemExit as exc:
            code = exc.code
    return code, err.getvalue()


# Startet einen Befehl in einem eigenen Prozess mit der echten Warteschlange. Der Schritt startet einen
# Enkelprozess, wie accelerate das Training startet, und schreibt dessen Nummer in eine Datei.
CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
from thumbify import __main__ as cli
from thumbify.jobs import Job, Step
pidfile = sys.argv[2]
step = [sys.executable, "-c", "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({pidfile!r}, 'w').write(str(p.pid)); time.sleep(60)"]
job = Job(kind="test", title="t", steps=[Step("schlafen", cmd=step)])
cli.HANDLERS["captions"] = lambda a: cli._wait(job)
sys.argv = ["thumbify", "--port", sys.argv[3], "captions", "x", "--trigger", "abc"]
cli.main()
"""


class Cli(unittest.TestCase):
    def test_parser_knows_every_command_and_starts_the_ui_without_one(self):
        p = cli.parser()
        self.assertEqual(p.parse_args([]).befehl, None)
        a = p.parse_args(["train", "mein-lora", "--set", "fotos", "--schritte", "1500"])
        self.assertEqual((a.befehl, a.lora, a.set, a.schritte), ("train", "mein-lora", "fotos", 1500))
        a = p.parse_args(["thumbs", "mein-lora", "schockiert vor einem Server", "-n", "2", "--modus", "vorschau"])
        self.assertEqual((a.n, a.modus, a.staerke), (2, "vorschau", 1.0))
        self.assertEqual(set(cli.HANDLERS), {"modelle", "set", "captions", "train", "thumbs"})

    def test_without_a_command_the_ui_starts_as_before(self):
        for argv, opened in (([], ["http://127.0.0.1:7860"]), (["--kein-browser", "--port", "7861"], [])):
            ran, urls = [], []
            with mock.patch("thumbify.server.run", lambda host, port: ran.append((host, port))), \
                    mock.patch.object(cli.webbrowser, "open", urls.append):
                code, err = run_main(*argv, ui=True)  # eine laufende Oberfläche hält nur Befehle auf
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(ran, [("127.0.0.1", 7861 if argv else 7860)])
            self.assertEqual(urls, opened)

    def test_wait_returns_0_when_done_and_1_on_error(self):
        lines = []
        for result, rc in (("fertig", 0), ("fehler", 1)):
            job = Job(kind="test", title="t", steps=[Step("x")])
            with mock.patch("thumbify.jobs.get_queue", lambda: FakeQueue(result)):
                self.assertEqual(cli._wait(job, out=lines.append), rc)
        self.assertTrue(lines[-1].startswith("fehler"))

    def test_progress_prints_a_line_per_step_and_every_few_seconds(self):
        def lines(interval):
            out = []
            job = Job(kind="test", title="t", steps=[Step("x")])
            real_sleep = time.sleep
            with mock.patch("thumbify.jobs.get_queue", lambda: FakeQueue(steps=(("Daten", 150), ("Training", 150)))), \
                    mock.patch.object(cli.time, "sleep", lambda s: real_sleep(0.002)), \
                    mock.patch.object(cli, "INTERVALL", interval, create=True):
                self.assertEqual(cli._wait(job, out=out.append), 0)
            return out

        out = lines(5.0)  # 300 Fortschritte in unter 5 s: nur Start, jeder neue Schritt und das Ende
        self.assertLessEqual(len(out), 5, out)
        self.assertTrue(any("Daten" in x for x in out) and any("Training" in x for x in out), out)
        self.assertTrue(out[-1].startswith("fertig"), out)
        many = lines(0.1)  # mit kürzerem Abstand kommen Zeilen dazwischen, aber nicht eine je Fortschritt
        self.assertGreater(len(many), len(out), many)
        self.assertLess(len(many), 100, many)

    def test_ctrl_c_cancels_the_job_and_returns_130(self):
        q = FakeQueue(hold=5)
        job = Job(kind="test", title="t", steps=[Step("x")])
        real_sleep = time.sleep
        calls = {"n": 0}

        def sleep(s):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt
            real_sleep(min(s, 0.05))

        with mock.patch("thumbify.jobs.get_queue", lambda: q), mock.patch.object(cli.time, "sleep", sleep):
            self.assertEqual(cli._wait(job, out=lambda s: None), 130)
        self.assertEqual(q.cancelled, [job.id])
        self.assertEqual(job.status, "abgebrochen")

    @unittest.skipIf(os.name == "nt", "Signale an einen Kindprozess: nur Linux/macOS")
    def test_interrupt_ends_the_step_with_its_children_and_exits_130(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            pidfile = Path(tempfile.mkdtemp()) / "enkel.pid"
            # eigene Sitzung, damit ein falsches killpg nicht den Testlauf selbst trifft
            p = subprocess.Popen([sys.executable, "-c", CHILD, str(REPO / "src"), str(pidfile), str(free_port())],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
            try:
                end = time.time() + 60
                while time.time() < end and not (pidfile.exists() and pidfile.read_text()):
                    time.sleep(0.05)
                self.assertTrue(pidfile.exists() and pidfile.read_text(), "der Schritt ist nicht gestartet")
                enkel = int(pidfile.read_text())
                p.send_signal(sig)
                out, _ = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 130, out)
                self.assertIn("abgebrochen", out)
                time.sleep(0.3)
                with self.assertRaises(ProcessLookupError, msg="der Enkelprozess läuft noch"):
                    os.kill(enkel, 0)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                p.stdout.close()

    def test_a_running_ui_is_recognised_by_its_status(self):
        with server({"gpu": {}, "modelle": {}, "musubi": True, "daten": "x"}) as port:
            self.assertTrue(cli.ui_laeuft("127.0.0.1", port))
        with server(None) as port:  # ein anderes Programm auf dem Port ist kein thumbify
            self.assertFalse(cli.ui_laeuft("127.0.0.1", port))
        self.assertFalse(cli.ui_laeuft("127.0.0.1", free_port()))

    def test_job_commands_refuse_to_start_next_to_a_running_ui(self):
        started = []
        with server({"gpu": {}, "modelle": {}, "musubi": True, "daten": "x"}) as port, \
                mock.patch("thumbify.geraet.apply", lambda: None), \
                mock.patch.dict(cli.HANDLERS, {k: lambda a: started.append(a.befehl) or 0 for k in cli.HANDLERS}):
            for argv in (["captions", "s", "--trigger", "abc"], ["train", "l", "--set", "s"], ["thumbs", "l", "idee"]):
                err = io.StringIO()
                with mock.patch.object(sys, "argv", ["thumbify", "--port", str(port), *argv]), \
                        contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exit_:
                    cli.main()
                self.assertEqual(exit_.exception.code, 1, argv)
                self.assertIn(f"Unter http://127.0.0.1:{port} läuft schon thumbify", err.getvalue())
                self.assertEqual(len(err.getvalue().strip().splitlines()), 1)
        self.assertEqual(started, [])

    def test_wrong_input_gives_one_sentence_and_exit_code_2(self):
        d, leer = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        for name in ("notiz.jpg", "notiz.txt"):
            (d / name).write_text("kein Bild")
        cases = [
            (("set", "fotos", "gibt-es-nicht.jpg"), "gibt es nicht"),
            (("set", "fotos", str(d / "notiz.jpg")), "lässt sich nicht als Bild öffnen"),
            (("set", "fotos", str(d / "notiz.txt")), "ist kein Foto"),
            (("set", "fotos", str(leer)), "liegen keine Fotos"),
            (("set", "../fotos", str(d / "notiz.jpg")), "Name:"),
            (("set", "fotos"), "Es fehlt: fotos"),
            (("captions", "gibt-es-nicht", "--trigger", "abc"), "Das Set gibt-es-nicht gibt es nicht"),
            (("captions", "gibt-es-nicht"), "Es fehlt: --trigger"),
            (("train", "mein-lora", "--set", "gibt-es-nicht"), "Das Set gibt-es-nicht gibt es nicht"),
            (("train", "mein/lora", "--set", "gibt-es-nicht"), "Name:"),
            (("train", "mein-lora"), "Es fehlt: --set"),
            (("train", "mein-lora", "--set", "s", "--schritte", "viele"), "erwartet eine Zahl"),
            (("thumbs", "gibt-es-nicht", "idee"), "Das LoRA gibt-es-nicht gibt es nicht"),
            (("thumbs", "gibt-es-nicht", " "), "Beschreibe kurz"),
            (("thumbs", "lora", "idee", "--modus", "schnell"), "möglich ist"),
            (("thumbs", "lora", "idee", "-n"), "braucht einen Wert"),
            (("loeschen",), "möglich ist"),
            (("--gibt-es-nicht",), "Unbekannte Angabe"),
        ]
        for argv, text in cases:
            code, err = run_main(*argv)
            self.assertEqual(code, 2, (argv, err))
            self.assertIn(text, err, argv)
            self.assertEqual(len(err.strip().splitlines()), 1, (argv, err))

    def test_a_folder_stands_for_the_photos_in_it(self):
        from PIL import Image

        d = Path(tempfile.mkdtemp())
        for name in ("b.png", "a.jpg"):
            Image.new("RGB", (8, 8)).save(d / name)
        (d / "liesmich.txt").write_text("kein Foto")
        self.assertEqual([f.name for f in cli._fotos([str(d)])], ["a.jpg", "b.png"])
        leer = Path(tempfile.mkdtemp())
        with self.assertRaisesRegex(ValueError, "keine Fotos"):
            cli._fotos([str(leer)])

    def test_readme_examples_are_real_commands(self):
        text = (REPO / "README.md").read_text(encoding="utf-8")
        block = re.search(r"## Kommandozeile\n(.*?)\n## ", text, re.S)
        self.assertIsNotNone(block, "README: Abschnitt Kommandozeile fehlt")
        lines = [x for x in block.group(1).splitlines() if x.startswith("python -m thumbify ")]
        self.assertGreaterEqual(len(lines), 4)
        import shlex

        seen = set()
        for line in lines:
            a = cli.parser().parse_args(shlex.split(line)[3:])
            seen.add(a.befehl)
        self.assertLessEqual({"set", "captions", "train", "thumbs"}, seen)

    @unittest.skipUnless(os.environ.get("THUMBIFY_TEST_PHOTOS") and config.YUNET.exists(),
                         "THUMBIFY_TEST_PHOTOS (Ordner mit Fotos) und die Gesichtsmodelle in THUMBIFY_DATA")
    def test_set_command_on_real_photos(self):
        fotos = sorted(str(f) for f in Path(os.environ["THUMBIFY_TEST_PHOTOS"]).glob("*") if f.suffix.lower() in
                       (".jpg", ".jpeg", ".png"))[:4]
        out = []
        with mock.patch("builtins.print", lambda *x, **k: out.append(" ".join(map(str, x)))):
            rc = cli.cmd_set(cli.parser().parse_args(["set", "cli-test", *fotos]))
        self.assertEqual(rc, 0)
        self.assertIn(f"{len(fotos)} Fotos hinzugefügt", out[0])
        self.assertEqual(len(list((config.SETS / "cli-test" / "bilder").glob("*.jpg"))), len(fotos))


if __name__ == "__main__":
    unittest.main()
