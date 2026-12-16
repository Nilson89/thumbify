"""Gesichtserkennung: Nahaufnahmen, Selfies mit kleinem Gesicht im Hintergrund, leere Bilder.

Aufruf: python -m unittest discover -s tests
Mit THUMBIFY_TEST_PHOTOS=<Ordner mit Porträts> prüft ein Test zusätzlich echte Fotos mit YuNet.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("THUMBIFY_DATA", tempfile.mkdtemp(prefix="thumbify-test-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from thumbify import config  # noqa: E402
from thumbify.facecheck import SMALL_ONLY, FaceModels, _iou  # noqa: E402

MODELS = config.YUNET.exists() and config.SFACE.exists()


def _work(p: Path) -> np.ndarray:
    b = cv2.imread(str(p))
    s = min(1.0, 1600 / max(b.shape[:2]))
    return cv2.resize(b, (int(b.shape[1] * s), int(b.shape[0] * s)), interpolation=cv2.INTER_AREA)


class Boxes(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0, places=6)
        self.assertEqual(_iou([0, 0, 10, 10], [20, 20, 5, 5]), 0.0)
        self.assertAlmostEqual(_iou([0, 0, 10, 10], [5, 0, 10, 10]), 50 / 150, places=6)


def _face(x, y, w, h, score=0.9):
    """Ein Fund, wie YuNet ihn liefert: Box, fünf Landmarken, Score."""
    lm = [x + w * 0.3, y + h * 0.4, x + w * 0.7, y + h * 0.4, x + w * 0.5, y + h * 0.6,
          x + w * 0.35, y + h * 0.8, x + w * 0.65, y + h * 0.8]
    return np.array([x, y, w, h, *lm, score], np.float32)


class _Det:
    """Steht für cv2.FaceDetectorYN: was gefunden wird, hängt nur von der längeren Bildseite ab."""

    def __init__(self, per_size: dict):
        self.per_size, self.calls = per_size, []

    def setInputSize(self, size) -> None:
        pass

    def detect(self, bgr):
        side = max(bgr.shape[:2])
        self.calls.append(side)
        found = self.per_size.get(side)
        return 1, (np.stack(found) if found else None)


def _models(per_size: dict) -> tuple[FaceModels, _Det]:
    """FaceModels ohne Modelldateien, mit dem Detektor von oben."""
    fm, det = FaceModels.__new__(FaceModels), _Det(per_size)
    fm.det = det  # type: ignore[assignment]
    return fm, det


class Retry(unittest.TestCase):
    """detect() um YuNet herum, ohne Modell: welcher Durchgang zählt, und in welchen Koordinaten."""

    img = np.zeros((1600, 1200, 3), np.uint8)

    def test_close_up_missed_at_full_size_is_found_smaller_and_scaled_back(self):
        fm, det = _models({800: [_face(100, 150, 400, 500)]})
        faces = fm.detect(self.img)
        self.assertEqual(len(faces), 1)
        np.testing.assert_allclose(faces[0][:4], [200, 300, 800, 1000])
        np.testing.assert_allclose(faces[0][4:6], [200 + 800 * 0.3, 300 + 1000 * 0.4], rtol=1e-5)  # rechtes Auge
        self.assertAlmostEqual(float(faces[0][14]), 0.9, places=5)
        self.assertEqual(det.calls, [1600, 800])

    def test_poster_face_stays_next_to_the_selfie_face(self):
        poster = _face(900, 100, 80, 100)  # 0,4 % der Bildfläche
        fm, _ = _models({1600: [poster], 800: [_face(100, 300, 350, 450)]})
        faces = fm.detect(self.img)
        self.assertEqual(len(faces), 2)
        big = max(faces, key=lambda f: f[2] * f[3])
        np.testing.assert_allclose(big[:4], [200, 600, 700, 900])
        self.assertTrue(any(np.array_equal(f, poster) for f in faces))

    def test_same_small_face_found_again_keeps_the_full_size_find(self):
        small = _face(500, 400, 150, 190)  # 1,5 % der Bildfläche: ein kleines Gesicht in einer Totalen
        fm, _ = _models({1600: [small], 800: [_face(249, 199, 77, 97)], 640: [_face(199, 159, 62, 78)]})
        faces = fm.detect(self.img)
        self.assertEqual(len(faces), 1)
        self.assertTrue(np.array_equal(faces[0], small))

    def test_nothing_anywhere(self):
        fm, det = _models({})
        self.assertEqual(fm.detect(self.img), [])
        self.assertEqual(det.calls, [1600, 800, 640, 400])

    def test_big_face_at_full_size_needs_no_second_pass(self):
        fm, det = _models({1600: [_face(300, 300, 600, 700)]})
        self.assertEqual(len(fm.detect(self.img)), 1)
        self.assertEqual(det.calls, [1600])


@unittest.skipUnless(MODELS, "YuNet und SFace in THUMBIFY_DATA/models")
class Detect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fm = FaceModels()

    def test_blank_and_noise_find_nothing(self):
        blank = np.full((2048, 1536, 3), 128, np.uint8)
        noise = np.random.default_rng(0).integers(0, 255, (2048, 1536, 3), dtype=np.uint8)
        self.assertEqual(self.fm.detect(blank), [])
        self.assertEqual(self.fm.detect(noise), [])

    @unittest.skipUnless(os.environ.get("THUMBIFY_TEST_PHOTOS"), "THUMBIFY_TEST_PHOTOS: Ordner mit Selfies/Porträts")
    def test_every_portrait_gets_a_main_face(self):
        files = sorted(f for f in Path(os.environ["THUMBIFY_TEST_PHOTOS"]).glob("*")
                       if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        self.assertTrue(files)
        for f in files:
            b = _work(f)
            faces = self.fm.detect(b)
            self.assertTrue(faces, f.name)
            big = max(faces, key=lambda a: a[2] * a[3])
            self.assertGreaterEqual(big[2] * big[3] / (b.shape[0] * b.shape[1]), SMALL_ONLY, f.name)


if __name__ == "__main__":
    unittest.main()
