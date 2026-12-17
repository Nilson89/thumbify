"""Linux: Abbrechen beendet nur den Schritt (mit Kindprozessen), nie den Server. Die Statusleiste liest die Karte,
auf der thumbify rechnet. install.sh läuft auch mit relativem Aufruf und warnt bei zu wenig Grafikspeicher.

Aufruf: python -m unittest discover -s tests
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("THUMBIFY_DATA", tempfile.mkdtemp(prefix="thumbify-test-"))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thumbify import gpu  # noqa: E402

# Startet die Warteschlange in einem eigenen Prozess (wie der Server), dort einen Schritt mit Enkelprozess
# (wie accelerate, das das Training startet), bricht ihn ab und meldet, ob der "Server" noch lebt und der Enkel weg ist.
CHILD = r"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
from thumbify import config
from thumbify.jobs import Job, Step, get_queue
config.ensure_dirs()
pidfile = sys.argv[2]
step = [sys.executable, "-c", "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({pidfile!r}, 'w').write(str(p.pid)); time.sleep(60)"]
job = get_queue().submit(Job(kind="test", title="t", steps=[Step("schlafen", cmd=step)]))
while not os.path.exists(pidfile) or not open(pidfile).read():
    time.sleep(0.05)
get_queue().cancel(job.id)
end = time.time() + 10
while job.status in ("wartet", "laeuft") and time.time() < end:
    time.sleep(0.05)
time.sleep(0.5)
gone = False
try:
    os.kill(int(open(pidfile).read()), 0)
except ProcessLookupError:
    gone = True
print("SERVER-ALIVE", job.status, "GRANDCHILD-GONE" if gone else "GRANDCHILD-ALIVE", flush=True)
"""


@unittest.skipIf(os.name == "nt", "nur Linux/macOS")
class Cancel(unittest.TestCase):
    def test_cancel_kills_the_step_and_its_children_not_the_server(self):
        pidfile = Path(tempfile.mkdtemp()) / "enkel.pid"
        # eigene Sitzung für den "Server", damit ein falsches killpg nicht den Testlauf selbst trifft
        r = subprocess.run([sys.executable, "-c", CHILD, str(REPO / "src"), str(pidfile)], capture_output=True, text=True,
                           timeout=60, start_new_session=True)
        if pidfile.exists() and pidfile.read_text():
            try:
                os.kill(int(pidfile.read_text()), 9)
            except ProcessLookupError:
                pass
        self.assertIn("SERVER-ALIVE abgebrochen GRANDCHILD-GONE", r.stdout, f"rc={r.returncode} {r.stderr[-500:]}")


class Status(unittest.TestCase):
    # nvidia-smi zählt nach Steckplatz: hier die kleine Karte zuerst, die große (auf der gerechnet wird) danach
    out = "GPU-aaaa, 9216, 55\nGPU-bbbb, 22528, 97\n"

    def _read(self, uuid: str, out: str | None = None, rc: int = 0):
        done = subprocess.CompletedProcess([], rc, self.out if out is None else out, "")
        with mock.patch.object(gpu.subprocess, "run", return_value=done), mock.patch.dict(gpu._CARD, {"uuid": uuid}):
            return gpu._read_nvidia_smi()

    def test_values_of_the_card_thumbify_computes_on(self):
        self.assertEqual(self._read("bbbb"), {"belegt_gb": 22.0, "ausgelagert_gb": 0.0, "auslastung": 97.0})
        self.assertEqual(self._read("GPU-aaaa"), {"belegt_gb": 9.0, "ausgelagert_gb": 0.0, "auslastung": 55.0})

    def test_unknown_card_takes_the_one_with_most_memory_in_use(self):
        self.assertEqual(self._read(""), {"belegt_gb": 22.0, "ausgelagert_gb": 0.0, "auslastung": 97.0})

    def test_no_nvidia_smi_gives_none(self):
        self.assertIsNone(self._read("bbbb", rc=9))
        self.assertIsNone(self._read("bbbb", out=""))


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "nur Linux/macOS mit bash")
class Install(unittest.TestCase):
    """install.sh mit nachgestelltem nvidia-smi, git und uv. Das falsche uv beendet den Lauf beim Anlegen der
    Python-Umgebung, installiert wird also nichts; geprüft wird alles davor."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="thumbify-install-"))
        self.dir = self.tmp / "thumbify"
        (self.dir / ".git").mkdir(parents=True)
        shutil.copy(REPO / "install.sh", self.dir)
        shutil.copy(REPO / "pyproject.toml", self.dir)
        os.chmod(self.dir / "install.sh", 0o644)  # wie aus einem ZIP: nicht ausführbar
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self._fake("nvidia-smi", 'case "$*" in *-L*) echo "GPU 0: X";; *nounits*) printf "%b" "$FAKE_CARDS";; esac')
        self._fake("git", "exit 0")
        self._fake("uv", "exit 1")

    def _fake(self, name: str, body: str) -> None:
        p = self.bin / name
        p.write_text(f"#!/bin/sh\n{body}\n")
        p.chmod(0o755)

    def _run(self, cards: str, *cmd: str, cwd: Path) -> subprocess.CompletedProcess:
        env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", HOME=str(self.tmp), FAKE_CARDS=cards,
                   THUMBIFY_SKIP_DOWNLOAD="1")
        env.pop("THUMBIFY_GPU", None)
        return subprocess.run(list(cmd), cwd=cwd, env=env, capture_output=True, text=True, timeout=60)

    def test_relative_call_from_another_folder_reaches_the_card_check(self):
        r = self._run("0, RTX 5090, 32607\\n", "bash", "thumbify/install.sh", cwd=self.tmp)
        self.assertIn("Grafikkarte 0: RTX 5090 (32 GB)", r.stdout, r.stderr[-400:])
        self.assertNotIn("No such file", r.stderr)
        self.assertNotIn("Permission denied", r.stderr)

    def test_warns_below_30_gb_and_not_above(self):
        small = self._run("0, RTX 5070 Ti, 16303\\n", "bash", "install.sh", "__weiter", cwd=self.dir)
        self.assertIn("[WARNUNG] Nur 16 GB Grafikspeicher", small.stdout, small.stderr[-400:])
        big = self._run("0, RTX 5090, 32607\\n", "bash", "install.sh", "__weiter", cwd=self.dir)
        self.assertNotIn("WARNUNG", big.stdout)

    def test_two_cards_big_one_first_counts_the_big_one(self):
        r = self._run("0, RTX 5090, 32607\\n1, RTX 5070 Ti, 16303\\n", "bash", "install.sh", "__weiter", cwd=self.dir)
        self.assertIn("Grafikkarte 1: RTX 5070 Ti (16 GB)", r.stdout, r.stderr[-400:])
        self.assertIn("PyTorch CUDA 12.8", r.stdout)  # der Lauf ist nach der kleineren Karte nicht abgebrochen
        self.assertNotIn("WARNUNG", r.stdout)

    def test_unknown_option(self):
        r = self._run("", "bash", "install.sh", "--quatsch", cwd=self.dir)
        self.assertEqual(r.returncode, 1)
        self.assertIn("Unbekannte Option: --quatsch", r.stderr)


if __name__ == "__main__":
    unittest.main()
