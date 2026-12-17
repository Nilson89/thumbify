"""Warteschlange für alles, was die Grafikkarte braucht. Es läuft immer nur ein Job zur Zeit,
denn Training und Bilderzeugung brauchen jeweils fast den ganzen Grafikspeicher.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import config


@dataclass
class Step:
    label: str
    cmd: list[str] | None = None            # externer Prozess
    func: Callable[["Job"], None] | None = None  # oder Python-Funktion
    parse: Callable[[str], dict | None] | None = None
    weight: float = 1.0                      # Anteil am Gesamtfortschritt


@dataclass
class Job:
    kind: str
    title: str
    id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12])
    status: str = "wartet"  # wartet, laeuft, fertig, fehler, abgebrochen
    step: str = ""
    progress: float = 0.0
    info: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    error: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    steps: list[Step] = field(default_factory=list, repr=False)
    on_done: Callable[["Job"], None] | None = field(default=None, repr=False)

    @property
    def log_path(self) -> Path:
        return config.JOBS / f"{self.id}.log"

    def public(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("steps", "on_done")}
        d["steps"] = [s.label for s in self.steps]
        return d

    def save(self) -> None:
        (config.JOBS / f"{self.id}.json").write_text(json.dumps(self.public(), ensure_ascii=False, indent=1), encoding="utf-8")

    def log(self, text: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")


class Queue:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[Job] = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._cancel: set[str] = set()
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, job: Job) -> Job:
        config.ensure_dirs()
        with self._lock:
            self.jobs[job.id] = job
        job.save()
        self._q.put(job)
        return job

    def cancel(self, job_id: str) -> None:
        self._cancel.add(job_id)
        job = self.jobs.get(job_id)
        if job and job.status == "laeuft" and self._proc and self._proc.poll() is None:
            _kill_tree(self._proc.pid)

    def list(self) -> list[dict]:
        return [j.public() for j in sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)]

    def _worker(self) -> None:
        while True:
            job = self._q.get()
            if job.id in self._cancel:
                job.status = "abgebrochen"
                job.save()
                continue
            job.status, job.started = "laeuft", time.time()
            job.save()
            total_w = sum(s.weight for s in job.steps) or 1
            done_w = 0.0
            try:
                for st in job.steps:
                    job.step = st.label
                    job.save()
                    job.log(f"=== {st.label}")
                    if st.func:
                        st.func(job)
                    else:
                        self._run(job, st, done_w / total_w, st.weight / total_w)
                    if job.id in self._cancel:
                        raise _Cancelled()
                    done_w += st.weight
                    job.progress = done_w / total_w
                    job.save()
                if job.on_done:
                    job.on_done(job)
                job.status = "fertig"
            except _Cancelled:
                job.status = "abgebrochen"
            except Exception as exc:  # Fehler in der Oberfläche anzeigen, Details im Log
                job.status, job.error = "fehler", str(exc)
                job.log(traceback.format_exc())
            job.finished = time.time()
            job.save()

    def _run(self, job: Job, st: Step, base: float, span: float) -> None:
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1",
                   PYTORCH_HIP_ALLOC_CONF="expandable_segments:True", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   HF_HUB_DISABLE_PROGRESS_BARS="1")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(config.REPO / "src"), env.get("PYTHONPATH")]))
        job.log(" ".join(st.cmd))
        self._proc = subprocess.Popen(st.cmd, cwd=str(config.DATA),
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                      text=True, encoding="utf-8", errors="replace", bufsize=1,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                      # Linux/macOS: eigene Prozessgruppe, damit Abbrechen den Schritt mit seinen
                                      # Kindprozessen beendet und nicht den Server
                                      start_new_session=os.name != "nt")
        last_save = 0.0
        buf = ""
        assert self._proc.stdout
        while True:
            ch = self._proc.stdout.read(1)
            if not ch:
                break
            if ch not in "\r\n":
                buf += ch
                continue
            line, buf = buf, ""
            if not line.strip():
                continue
            if "it/s" not in line and "s/it" not in line:
                job.log(line)
            info = st.parse(line) if st.parse else None
            if info:
                if info.get("loss") is not None and info.get("step", 0) % 5 == 0:
                    hist = job.info.setdefault("verlauf", [])
                    if not hist or hist[-1][0] != info["step"]:
                        hist.append([info["step"], info["loss"]])
                job.info.update(info)
                frac = _fraction(info, job.info)
                if frac is not None:
                    job.progress = base + span * frac
                if time.time() - last_save > 1.0:
                    job.save()
                    last_save = time.time()
        rc = self._proc.wait()
        if job.id in self._cancel:
            raise _Cancelled()
        if rc != 0:
            raise RuntimeError(f"{st.label} ist mit Fehlercode {rc} abgebrochen (Details im Log {job.log_path.name})")


def _fraction(info: dict, all_info: dict) -> float | None:
    if "step" in info and info.get("total"):
        return info["step"] / info["total"]
    if "schritt" in info and all_info.get("bilder"):
        n, i = all_info["bilder"], all_info.get("bild", 1)
        return ((i - 1) + info["schritt"] / max(1, info["schritte"])) / n
    if "done" in info and info.get("total"):
        return info["done"] / info["total"]
    return None


class _Cancelled(Exception):
    pass


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), 9)
        except ProcessLookupError:
            pass  # der Schritt ist in diesem Moment von selbst zu Ende gegangen


QUEUE: Queue | None = None


def get_queue() -> Queue:
    global QUEUE
    if QUEUE is None:
        QUEUE = Queue()
    return QUEUE
