"""Modell-Download: setzt eine abgeschnittene Datei fort, lädt große Dateien in Segmenten, prüft Größe und
Prüfsumme, versucht es erneut, immer nur ein Download zur selben Zeit.

Aufruf: python -m unittest discover -s tests
"""
from __future__ import annotations

import hashlib
import http.server
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ["THUMBIFY_DATA"] = tempfile.mkdtemp(prefix="thumbify-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thumbify import config, download  # noqa: E402

DATA = bytes(range(256)) * 1200  # 307200 Bytes, an jeder Stelle steht ein bekannter Wert
SHA = hashlib.sha256(DATA).hexdigest()
CUT = len(DATA) * 45 // 100


class Hub(http.server.BaseHTTPRequestHandler):
    """Liefert DATA unter jedem Pfad. Die Klassenattribute schalten die Fehler ein."""

    data = DATA
    ranges = True  # False: Range übergehen und die ganze Datei mit 200 schicken
    cut_once = 0  # > 0: die nächste Antwort endet nach so vielen Bytes, der Kopf verspricht alle
    cut_each = 0  # > 0: jede Antwort auf eine Anfrage mit Endwert endet nach so vielen Bytes
    seen: list = []  # (Range-Kopf oder None, gesendete Bytes)

    def log_message(self, *args):
        pass

    def do_GET(self):
        cls, total = type(self), len(type(self).data)
        asked = self.headers.get("Range")
        first, _, last = asked.removeprefix("bytes=").partition("-") if asked and cls.ranges else ("0", "", "")
        start, stop = int(first), int(last) + 1 if last else total
        if start >= total and asked and cls.ranges:
            cls.seen.append((asked, 0))  # vor der Antwort: danach läuft der Test schon weiter
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = cls.data[start:stop]
        self.send_response(206 if start or last else 200)
        if start or last:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{total}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.cut_once:
            body, cls.cut_once = body[:cls.cut_once], 0
            self.close_connection = True
        elif cls.cut_each and last:
            body = body[:cls.cut_each]
            self.close_connection = True
        cls.seen.append((asked, len(body)))
        self.wfile.write(body)


class Local(unittest.TestCase):
    """Ein lokaler Server und ein leerer Zielordner für jeden Test."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/model.bin"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        Hub.data, Hub.ranges, Hub.cut_once, Hub.cut_each, Hub.seen = DATA, True, 0, 0, []
        download._STATE.update(laeuft=False, datei=None, bytes=0, gesamt=None, fertig=None, fehler=None, versuch=0)
        self.dir = Path(tempfile.mkdtemp(dir=os.environ["THUMBIFY_DATA"]))
        self.dst = self.dir / "model.bin"
        self.part = self.dir / "model.bin.part"


class Fetch(Local):
    def run_download(self):
        """Der Weg, den der Server und ``python -m thumbify.download`` nehmen, mit einer Datei vom lokalen Server."""
        with mock.patch.object(download, "OPENCV", [(self.url, self.dst)]), mock.patch.object(download, "HF", []), \
                mock.patch.object(download, "SMALL", []):
            download.run(log=lambda s: None)

    def test_continues_after_a_cut(self):
        Hub.cut_once = CUT
        with self.assertRaises(Exception):
            self.run_download()
        self.assertFalse(self.dst.exists(), "a cut download must not leave a file that looks finished")
        self.assertEqual(self.part.stat().st_size, CUT)
        self.run_download()
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertFalse(self.part.exists())
        self.assertEqual(Hub.seen[-1], (f"bytes={CUT}-", len(DATA) - CUT), "the second try must ask only for the rest")
        self.assertEqual(sum(n for _, n in Hub.seen), len(DATA))

    def test_hub_file_continues_and_reports_bytes(self):
        Hub.cut_once = CUT
        with mock.patch.object(download, "OPENCV", []), mock.patch.object(download, "SMALL", []), \
                mock.patch.object(download, "HF", [("org/repo", "model.bin", self.dst)]), \
                mock.patch.object(download, "_hub_file", lambda repo, file: (self.url, len(DATA), SHA)):
            with self.assertRaises(ConnectionError):
                download.run(log=lambda s: None)
            self.assertEqual((download._STATE["bytes"], download._STATE["gesamt"]), (CUT, len(DATA)))
            download.run(log=lambda s: None)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sum(n for _, n in Hub.seen), len(DATA))
        self.assertEqual((download._STATE["bytes"], download._STATE["gesamt"]), (len(DATA), len(DATA)))

    def test_complete_file_with_right_hash(self):
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertFalse(self.part.exists())
        self.assertEqual(Hub.seen, [(None, len(DATA))])

    def test_complete_part_needs_no_request(self):
        self.part.write_bytes(DATA)
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [])

    def test_server_that_ignores_range(self):
        Hub.ranges = False
        self.part.write_bytes(DATA[:CUT])
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA, "the whole answer must replace the part, not follow it")
        self.assertEqual(Hub.seen, [(f"bytes={CUT}-", len(DATA))])

    def test_damaged_part_is_loaded_again_once(self):
        self.part.write_bytes(b"\0" * CUT)
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [(f"bytes={CUT}-", len(DATA) - CUT), (None, len(DATA))])

    def test_wrong_hash_is_refused(self):
        with self.assertRaises(RuntimeError):
            download._fetch(self.url, self.dst, len(DATA), "0" * 64)
        self.assertFalse(self.dst.exists())
        self.assertFalse(self.part.exists())
        self.assertEqual(len(Hub.seen), 2, "one second try from zero, then stop")

    def test_part_larger_than_the_file(self):
        self.part.write_bytes(DATA + b"more")
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [(None, len(DATA))])

    def test_part_larger_than_the_file_of_unknown_size(self):
        self.part.write_bytes(DATA + b"more")
        download._fetch(self.url, self.dst)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [(f"bytes={len(DATA) + 4}-", 0), (None, len(DATA))])

    def test_lfs_pointer_is_refused(self):
        Hub.data = b"version https://git-lfs.github.com/spec/v1"
        with self.assertRaises(RuntimeError):
            self.run_download()
        self.assertFalse(self.dst.exists())
        self.assertFalse(self.part.exists())


class Parallel(Local):
    """Dateien ab ``PARALLEL_FROM`` laden in Segmenten. Hier liegt die Schwelle unter der Größe von DATA."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(download, "PARALLEL_FROM", 1000)
        patch.start()
        self.addCleanup(patch.stop)
        self.N = download.SEGMENTS
        self.SEG = len(DATA) // self.N  # DATA teilt sich ohne Rest
        self.HALF = self.SEG // 2
        self.segs = [self.dir / f"model.bin.part.{i + 1}of{self.N}" for i in range(self.N)]
        self.ranges = [f"bytes={i * self.SEG}-{(i + 1) * self.SEG - 1}" for i in range(self.N)]

    def piece(self, i: int) -> bytes:
        return DATA[i * self.SEG:(i + 1) * self.SEG]

    def left(self) -> list:
        return sorted(p.name for p in self.dir.iterdir())

    def test_large_file_loads_in_segments(self):
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((r, self.SEG) for r in self.ranges))
        self.assertEqual(self.left(), ["model.bin"])
        self.assertEqual((download._STATE["bytes"], download._STATE["gesamt"]), (len(DATA), len(DATA)))

    def test_small_file_loads_in_one_piece(self):
        with mock.patch.object(download, "PARALLEL_FROM", len(DATA) + 1):
            download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [(None, len(DATA))])

    def test_continues_every_segment_after_a_cut(self):
        Hub.cut_each = self.HALF
        with self.assertRaises(ConnectionError):
            download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertFalse(self.dst.exists(), "a cut download must not leave a file that looks finished")
        self.assertFalse(self.part.exists())
        self.assertEqual([s.stat().st_size for s in self.segs], [self.HALF] * self.N)
        self.assertEqual((download._STATE["bytes"], download._STATE["gesamt"]), (self.HALF * self.N, len(DATA)))
        Hub.cut_each, Hub.seen = 0, []
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        rest = [(f"bytes={i * self.SEG + self.HALF}-{(i + 1) * self.SEG - 1}", self.SEG - self.HALF) for i in range(self.N)]
        self.assertEqual(sorted(Hub.seen), sorted(rest), "the second try must ask only for the rest of each segment")
        self.assertEqual(self.left(), ["model.bin"])

    def test_complete_segments_are_not_asked_for_again(self):
        for i in (0, 2, 7):
            self.segs[i].write_bytes(self.piece(i))
        self.segs[4].write_bytes(self.piece(4)[:100])
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        want = [(self.ranges[i], self.SEG) for i in (1, 3, 5, 6)] + [(f"bytes={4 * self.SEG + 100}-{5 * self.SEG - 1}", self.SEG - 100)]
        self.assertEqual(sorted(Hub.seen), sorted(want))

    def test_segments_of_another_count_are_dropped(self):
        old = [self.dir / f"model.bin.part.{i + 1}of4" for i in range(4)]
        for i, p in enumerate(old):  # falscher Inhalt: würde er verwendet, fiele die Prüfsumme durch
            p.write_bytes(b"\0" * (len(DATA) // 4))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((r, self.SEG) for r in self.ranges), "one load, no second try")
        self.assertEqual(self.left(), ["model.bin"])

    def test_segment_that_is_too_large_is_loaded_again(self):
        self.segs[2].write_bytes(self.piece(2) + b"more")
        self.segs[5].write_bytes(self.piece(5))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((self.ranges[i], self.SEG) for i in range(self.N) if i != 5))

    def test_cut_during_the_join_continues_without_a_request(self):
        # Segmente 1 bis 3 stehen schon in part und sind gelöscht, Segment 4 ist halb angehängt
        self.part.write_bytes(DATA[:3 * self.SEG + self.HALF])
        for i in range(3, self.N):
            self.segs[i].write_bytes(self.piece(i))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [])
        self.assertEqual(self.left(), ["model.bin"])

    def test_cut_during_the_join_before_the_first_segment_was_deleted(self):
        self.part.write_bytes(DATA[:self.SEG])
        for i in range(self.N):
            self.segs[i].write_bytes(self.piece(i))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [])

    def test_cut_after_the_join_before_the_last_segment_was_deleted(self):
        self.part.write_bytes(DATA)
        self.segs[-1].write_bytes(self.piece(self.N - 1))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [])
        self.assertEqual(self.left(), ["model.bin"])

    def test_join_with_a_missing_segment_starts_that_part_again(self):
        # part reicht bis in Segment 4, aber Segment 6 fehlt: part ist nicht mehr zu vervollständigen
        self.part.write_bytes(DATA[:3 * self.SEG + self.HALF])
        for i in (3, 4, 6, 7):
            self.segs[i].write_bytes(self.piece(i))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((self.ranges[i], self.SEG) for i in (0, 1, 2, 5)))

    def test_join_onto_a_damaged_part_is_caught_by_the_hash(self):
        self.part.write_bytes(b"\0" * (3 * self.SEG))
        for i in range(3, self.N):
            self.segs[i].write_bytes(self.piece(i))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((r, self.SEG) for r in self.ranges), "one load from zero after the wrong hash")

    def test_part_of_a_single_stream_continues_in_one_piece(self):
        self.part.write_bytes(DATA[:CUT])
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [(f"bytes={CUT}-", len(DATA) - CUT)])

    def test_server_without_range_falls_back_to_one_stream(self):
        Hub.ranges = False
        self.segs[1].write_bytes(self.piece(1)[:100])
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual([n for asked, n in Hub.seen if asked is None], [len(DATA)], "one stream for the whole file")
        self.assertEqual(self.left(), ["model.bin"])

    def test_wrong_hash_after_the_join_is_refused(self):
        with self.assertRaises(download.Damaged):
            download._fetch(self.url, self.dst, len(DATA), "0" * 64)
        self.assertEqual(self.left(), [])
        self.assertEqual(len(Hub.seen), 2 * self.N, "one second load from zero, then stop")

    def test_damaged_segment_is_loaded_again_once(self):
        for i in range(self.N):
            self.segs[i].write_bytes(self.piece(i) if i != 3 else b"\0" * self.SEG)
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((r, self.SEG) for r in self.ranges))

    def test_one_failing_segment_lets_the_others_finish(self):
        real = download._pull_segment

        def pull(url, seg, start, end, count, stop):
            if seg == self.segs[3]:
                raise OSError("network unreachable")
            return real(url, seg, start, end, count, stop)

        with mock.patch.object(download, "_pull_segment", pull):
            with self.assertRaises(OSError):
                download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual([s.stat().st_size if s.exists() else 0 for s in self.segs], [self.SEG] * 3 + [0] + [self.SEG] * 4)
        Hub.seen = []
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(Hub.seen, [(self.ranges[3], self.SEG)])

    def test_progress_counts_the_bytes_of_all_segments(self):
        reported = []
        real = download._progress

        def progress(name, have, total):
            reported.append((name, have, total))
            real(name, have, total)

        self.segs[0].write_bytes(self.piece(0))
        with mock.patch.object(download, "_progress", progress):
            download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(reported[0], ("model.bin", self.SEG, len(DATA)), "what is already there counts from the start")
        self.assertEqual([h for _, h, _ in reported], sorted(h for _, h, _ in reported))
        self.assertEqual(reported[-1], ("model.bin", len(DATA), len(DATA)))

    def test_full_size_part_that_does_not_fit_keeps_the_segments(self):
        # part hat die Größe der Datei, aber mittendrin fehlt ein Segment: es stammt nicht aus diesem Zusammenfügen
        self.part.write_bytes(b"\0" * len(DATA))
        for i in (0, 1, 5):
            self.segs[i].write_bytes(self.piece(i))
        download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.dst.read_bytes(), DATA)
        self.assertEqual(sorted(Hub.seen), sorted((self.ranges[i], self.SEG) for i in (2, 3, 4, 6, 7)))

    def test_segments_of_a_file_that_is_now_small_are_dropped(self):
        self.segs[0].write_bytes(self.piece(0))
        with mock.patch.object(download, "PARALLEL_FROM", len(DATA) + 1):
            download._fetch(self.url, self.dst, len(DATA), SHA)
        self.assertEqual(self.left(), ["model.bin"])


class Background(unittest.TestCase):
    def setUp(self):
        download._STATE.update(laeuft=False, datei=None, bytes=0, gesamt=None, fertig=None, fehler=None, versuch=0)
        download._RUNNING = False

    def tearDown(self):
        download._RUNNING = False

    def test_retries_after_failure_until_done(self):
        calls = []

        def run(log=print):
            calls.append(time.time())
            if len(calls) < 3:
                raise OSError("network unreachable")
            return 0

        with mock.patch.object(download, "run", run), mock.patch.object(download.time, "sleep", lambda s: None):
            download._background()
        self.assertEqual(len(calls), 3)
        self.assertFalse(download._STATE["laeuft"])
        self.assertIsNotNone(download._STATE["fertig"])
        self.assertFalse(download._RUNNING)

    def test_only_one_thread_also_while_waiting_after_an_error(self):
        started = threading.Event()
        release = threading.Event()
        runs = []

        def run(log=print):
            runs.append(1)
            started.set()
            release.wait(5)
            raise OSError("network unreachable")  # der Thread wartet jetzt auf seinen nächsten Versuch

        waits = threading.Event()
        real_sleep = time.sleep

        def sleep(s):
            if threading.current_thread().name != "modell-download":
                return real_sleep(s)
            waits.set()
            release.wait(5)
            raise SystemExit  # der Thread endet hier

        with mock.patch.object(download, "run", run), mock.patch.object(download.time, "sleep", sleep):
            download.start()
            started.wait(5)
            release.set()
            waits.wait(5)
            download.start()  # ein zweiter Start, während der erste Thread wartet
            real_sleep(0.2)
        self.assertEqual(len(runs), 1)

    def test_damaged_file_ends_the_background_download(self):
        calls = []

        def run(log=print):
            calls.append(1)
            raise download.Damaged("Download fehlgeschlagen: model.bin (Prüfsumme stimmt nicht)")

        with mock.patch.object(download, "run", run), mock.patch.object(download.time, "sleep", lambda s: None):
            download._RUNNING = True
            download._background()
        self.assertEqual(len(calls), 1)
        self.assertFalse(download.state()["aktiv"])
        self.assertIn("Prüfsumme", download.state()["fehler"])

    def test_command_line_gives_up_after_its_tries_with_exit_code_1(self):
        calls = []

        def run(log=print):
            calls.append(1)
            raise OSError("network unreachable")

        with mock.patch.object(download, "run", run), mock.patch.object(download.time, "sleep", lambda s: None), \
                mock.patch("builtins.print"):
            self.assertEqual(download.main(), 1)
        self.assertEqual(len(calls), 6)

    def test_job_is_refused_while_models_load(self):
        from thumbify import server

        download._RUNNING = True
        download._STATE.update(laeuft=True, datei=config.DIT.name, bytes=12_300_000_000, gesamt=40_900_000_000)
        queue = mock.Mock()
        with mock.patch.object(server, "get_queue", lambda: queue):
            for call in (lambda: server.train(server.Train(name="test", set="test")),
                         lambda: server.thumb(server.Thumb(lora="test", idee="test")),
                         lambda: server.caption_job("test", server.CaptionJob(trigger="n1lsn"))):
                with self.assertRaises(ValueError) as refused:
                    call()
                self.assertIn("Die Modelle laden noch", str(refused.exception))
                self.assertIn(config.TEXT_ENCODER.name, str(refused.exception))
                self.assertIn("12.3 von 40.9 GB", str(refused.exception))
        queue.submit.assert_not_called()

    def test_missing_model_without_a_download_names_the_way_out(self):
        with self.assertRaises(ValueError) as refused:
            download.require(config.DIT)
        self.assertIn("python -m thumbify.download", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
