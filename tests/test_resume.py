"""Training fortsetzen: Zustand finden, Befehl bauen, Zwischenstände mit echtem Schritt, halbe Dateien verwerfen,
Antwort des Servers für die Karte „Fortsetzen“."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ["THUMBIFY_DATA"] = tempfile.mkdtemp(prefix="thumbify-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thumbify import config, musubi, server, workflows as wf  # noqa: E402
from thumbify.jobs import Job, get_queue  # noqa: E402


def _safetensors(p: Path, n_bytes: int = 64, cut: int = 0) -> None:
    head = json.dumps({"a": {"dtype": "F32", "shape": [n_bytes // 4], "data_offsets": [0, n_bytes]}}).encode()
    data = struct.pack("<Q", len(head)) + head + b"\0" * n_bytes
    p.write_bytes(data[: len(data) - cut])


def _zip(p: Path, cut: int = 0) -> None:
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("archive/data.pkl", b"x" * 500)
    if cut:
        p.write_bytes(p.read_bytes()[:-cut])


def _state(folder: Path, stem: str, step: int, broken: str = "") -> Path:
    s = folder / f"{stem}-step{step:08d}-state"
    s.mkdir(parents=True)
    _safetensors(s / "model.safetensors", cut=20 if broken == "model" else 0)
    _zip(s / "optimizer.bin", cut=30 if broken == "optimizer" else 0)
    _zip(s / "scheduler.bin", cut=30 if broken == "scheduler" else 0)
    if broken != "rng":
        _zip(s / "random_states_0.pkl")
    return s


def _lora(name: str, total: int = 2000, status: str = "training") -> Path:
    d = config.LORAS / name
    d.mkdir(parents=True)
    (d / "dataset.toml").write_text("", encoding="utf-8")
    (d / "lora.json").write_text(json.dumps({"name": name, "datei": name, "set": "s", "trigger": "t", "klasse": "man",
                                             "status": status, "schritte": total, "checkpoints": [], "gewaehlt": None,
                                             "speichern_alle": 250}), encoding="utf-8")
    return d


def _arg(cmd: list[str] | None, flag: str) -> str:
    assert cmd is not None
    return cmd[cmd.index(flag) + 1]


def _meta(d: Path) -> dict:
    return json.loads((d / "lora.json").read_text(encoding="utf-8"))


def _job(name: str, status: str) -> Job:
    """Legt einen Trainings-Job in die Liste, ohne ihn zu starten."""
    job = Job(kind="training", title=f"LoRA {name} trainieren", status=status)
    get_queue().jobs[job.id] = job
    return job


def _step(job: Job, label: str):
    return next(s for s in job.steps if s.label.startswith(label))


class Resume(unittest.TestCase):
    def test_training_saves_state_and_resume_continues_it(self):
        s = config.Settings()
        cmd = musubi.train_cmd(Path("d.toml"), Path("out"), "x", s)
        self.assertIn("--save_state", cmd)
        self.assertNotIn("--resume", cmd)
        cmd = musubi.train_cmd(Path("d.toml"), Path("out"), "x", s, steps=750, resume=Path("st"))
        self.assertEqual(_arg(cmd, "--max_train_steps"), "750")
        self.assertEqual(_arg(cmd, "--resume"), "st")
        s.save_state = False
        self.assertNotIn("--save_state", musubi.train_cmd(Path("d.toml"), Path("out"), "x", s))

    def test_two_newest_states_stay(self):
        s = config.Settings()
        for every, kw in ((s.save_every, {}), (100, {"steps": 600, "save_every": 100, "resume": Path("st")})):
            cmd = musubi.train_cmd(Path("d.toml"), Path("out"), "x", s, **kw)
            last_n = int(_arg(cmd, "--save_last_n_steps_state"))
            there: set[int] = set()
            for step in range(every, 9 * every, every):
                there.add(step)
                # so rechnet musubi 0.3.6 in save_and_remove_state_stepwise, gleich nach dem Speichern
                remove = step - last_n - 1
                remove -= remove % every
                if remove > 0:
                    there.discard(remove)
                self.assertIn(step - every, there | {0}, f"bei Schritt {step} ist der Zustand davor schon gelöscht")
                self.assertLessEqual(len(there), 2)

    def test_newest_complete_state_wins_half_written_ones_do_not_count(self):
        d = _lora("a")
        _state(d, "a", 1000)
        _state(d, "a", 1250, broken="rng")        # Strom weg vor der letzten Datei
        _state(d, "a", 1500, broken="model")      # Gewichte abgeschnitten
        _state(d, "a", 1750, broken="optimizer")  # Optimizer abgeschnitten
        _state(d, "a", 2000, broken="scheduler")  # eine der kleinen Dateien abgeschnitten
        point = wf.resume_point("a")
        assert point is not None
        self.assertEqual(point["schritt"], 1000)

    def test_state_check_reads_no_file_content(self):
        d = _lora("i")
        _state(d, "i", 500)
        with mock.patch.object(zipfile.ZipFile, "testzip", side_effect=AssertionError("ganze Datei gelesen")), \
                mock.patch.object(zipfile.ZipFile, "read", side_effect=AssertionError("ganze Datei gelesen")):
            self.assertEqual(server.lora("i")["fortsetzen_ab"], 500)

    def test_resume_reads_the_state_once_in_full(self):
        d = _lora("j")
        _state(d, "j", 500)
        s = _state(d, "j", 750)
        raw = bytearray((s / "optimizer.bin").read_bytes())
        at = raw.index(b"x" * 500)
        raw[at:at + 100] = b"\0" * 100  # gleiche Länge, Verzeichnis am Ende heil, Inhalt nicht auf der Platte angekommen
        (s / "optimizer.bin").write_bytes(bytes(raw))
        self.assertEqual(server.lora("j")["fortsetzen_ab"], 750)
        job = wf.resume_job("j", config.Settings())
        self.assertEqual(_step(job, "Training").label, "Training ab Schritt 500")

    def test_running_training_is_left_alone(self):
        d = _lora("k")
        _state(d, "k", 500)
        for status in ("laeuft", "wartet"):
            job = _job("k", status)
            with mock.patch.object(wf, "_state_complete", side_effect=AssertionError("Zustand angefasst")):
                m = server.lora("k")
            self.assertIsNone(m["fortsetzen_ab"])
            self.assertEqual(m["status"], "training")
            job.status = "abgebrochen"

    def test_server_offers_resume_after_cancel_and_error(self):
        d = _lora("l")
        _state(d, "l", 500)
        for status in ("abgebrochen", "fehler"):
            job = _job("l", "laeuft")
            self.assertIsNone(server.lora("l")["fortsetzen_ab"])
            job.status = status
            m = server.lora("l")
            self.assertEqual((m["status"], m["fortsetzen_ab"]), ("unterbrochen", 500))
            self.assertEqual(next(x for x in server.loras() if x["name"] == "l")["status"], "unterbrochen")
        self.assertEqual(_meta(d)["status"], "training")  # die Datei bleibt, wie sie ist

    def test_after_a_restart_running_trainings_show_as_interrupted(self):
        d = _lora("f")  # lora.json sagt noch "training", einen Job dazu gibt es nach dem Neustart nicht
        _state(d, "f", 500)
        _lora("g", status="fertig")
        m = server.lora("f")
        self.assertEqual((m["status"], m["fortsetzen_ab"]), ("unterbrochen", 500))
        m = server.lora("g")
        self.assertEqual((m["status"], m["fortsetzen_ab"]), ("fertig", None))

    def test_cancel_before_the_first_state_starts_again_with_the_same_photos(self):
        d = _lora("b")
        _job("b", "abgebrochen")  # abgebrochen, als noch der Cache gerechnet wurde
        self.assertIsNone(wf.resume_point("b"))
        self.assertEqual(server.lora("b")["fortsetzen_ab"], 0)
        job = wf.resume_job("b", config.Settings())
        train = _step(job, "Training")
        self.assertEqual(train.label, "Training")
        self.assertEqual(_arg(train.cmd, "--max_train_steps"), "2000")
        self.assertEqual(Path(_arg(train.cmd, "--output_dir")), d)
        assert train.cmd is not None and job.steps[0].cmd is not None
        self.assertNotIn("--resume", train.cmd)
        self.assertNotIn("--skip_existing", job.steps[0].cmd)  # der Cache kann halb geschrieben sein
        self.assertEqual(_meta(d)["status"], "training")

    def test_checkpoints_without_a_state_are_not_thrown_away(self):
        d = _lora("o")
        _safetensors(d / "o-step00000250.safetensors")
        _state(d, "o", 250, broken="model")
        self.assertIsNone(server.lora("o")["fortsetzen_ab"])
        with self.assertRaises(ValueError):
            wf.resume_job("o", config.Settings())
        self.assertTrue((d / "o-step00000250.safetensors").exists())

    def test_resume_job_runs_the_rest_and_drops_checkpoints_after_the_state(self):
        d = _lora("c")
        st = _state(d, "c", 1250)
        for step in (1000, 1250, 1500):
            _safetensors(d / f"c-step{step:08d}.safetensors")
        job = wf.resume_job("c", config.Settings())
        train = _step(job, "Training ab")
        self.assertEqual(train.label, "Training ab Schritt 1250")
        self.assertEqual(_arg(train.cmd, "--max_train_steps"), "750")
        self.assertEqual(_arg(train.cmd, "--resume"), str(st))
        self.assertEqual(Path(_arg(train.cmd, "--output_dir")), d / "fortsetzung-00001250")
        assert job.steps[0].cmd is not None
        self.assertIn("--skip_existing", job.steps[0].cmd)
        self.assertEqual(sorted(f.name for f in d.glob("*.safetensors")),
                         ["c-step00001000.safetensors", "c-step00001250.safetensors"])  # 1500 kann halb geschrieben sein
        # der Balken zeigt den echten Schritt, musubi zählt wieder ab 0
        assert train.parse is not None
        info = train.parse("steps:  50%|█| 375/750 [10:00<10:00,  2.03s/it, avr_loss=0.1]")
        assert info is not None
        self.assertEqual((info["step"], info["total"]), (1625, 2000))

    def test_checkpoints_come_back_with_the_real_step_also_after_a_second_break(self):
        d = _lora("e")
        _state(d, "e", 750)
        first = _state(d, "e", 1000)
        wf.resume_job("e", config.Settings())
        self.assertEqual([s.name for s in d.glob("*-state")], [first.name])  # der ältere wird nicht mehr gebraucht
        out = d / "fortsetzung-00001000"
        _safetensors(out / "e-step00000250.safetensors")  # musubi zählt wieder ab 0
        _state(out, "e", 250)
        second = _state(out, "e", 500)                    # zweite Unterbrechung beim echten Schritt 1500
        point = wf.resume_point("e")
        assert point is not None
        self.assertEqual(point["schritt"], 1500)
        job = wf.resume_job("e", config.Settings())
        self.assertTrue((d / "e-step00001250.safetensors").exists())
        train = _step(job, "Training ab")
        self.assertEqual(_arg(train.cmd, "--max_train_steps"), "500")
        self.assertEqual(_arg(train.cmd, "--resume"), str(second))
        self.assertEqual(sorted(s.relative_to(d).as_posix() for s in d.glob("**/*-state")),
                         ["fortsetzung-00001000/e-step00000500-state"])
        out2 = d / "fortsetzung-00001500"
        _safetensors(out2 / "e-step00000500.safetensors")
        _safetensors(out2 / "e.safetensors")
        wf._collect(d, "e")
        self.assertTrue((d / "e-step00002000.safetensors").exists())
        self.assertTrue((d / "e.safetensors").exists())

    def test_second_break_with_a_half_written_state_falls_back_to_the_one_before(self):
        d = _lora("m")
        _state(d, "m", 1000)
        wf.resume_job("m", config.Settings())
        _state(d / "fortsetzung-00001000", "m", 250, broken="optimizer")
        self.assertEqual(server.lora("m")["fortsetzen_ab"], 1000)
        train = _step(wf.resume_job("m", config.Settings()), "Training ab")
        self.assertEqual(_arg(train.cmd, "--max_train_steps"), "1000")
        self.assertEqual(Path(_arg(train.cmd, "--output_dir")), d / "fortsetzung-00001000")
        self.assertEqual(list((d / "fortsetzung-00001000").glob("*-state")), [])

    def test_resumed_lora_shows_no_duration(self):
        d = _lora("n")
        _state(d, "n", 1750)
        job = wf.resume_job("n", config.Settings())
        job.started = 0.0
        assert job.on_done is not None
        job.on_done(job)
        m = _meta(d)
        self.assertEqual(m["status"], "fertig")
        self.assertNotIn("dauer_min", m)  # der Job kennt nur die Zeit nach der Unterbrechung
        self.assertEqual(list(d.glob("**/*-state")), [])

    def test_finished_lora_is_not_resumed_and_states_go_after_the_end(self):
        d = _lora("h", status="fertig")
        _state(d, "h", 2000)
        with self.assertRaises(ValueError):
            wf.resume_job("h", config.Settings())
        wf._remove_states(d)
        self.assertEqual(list(d.glob("*-state")), [])


if __name__ == "__main__":
    unittest.main()
