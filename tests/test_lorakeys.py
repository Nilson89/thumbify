"""LoRA-Schlüssel: Lightning (ohne Präfix), PEFT/Diffusers und musubis eigenes Format, mit echten Dateien.

Aufruf: python -m unittest discover -s tests
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("THUMBIFY_DATA", tempfile.mkdtemp(prefix="thumbify-test-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from safetensors.numpy import load_file, save_file  # noqa: E402

from thumbify import config, lorakeys, workflows as wf  # noqa: E402
from thumbify.lorakeys import to_musubi_key  # noqa: E402

DIT_KEYS = [f"transformer_blocks.{b}.attn.{m}.weight" for b in range(3) for m in ("to_q", "to_k", "add_k_proj")]


def musubi_lookup(dit_key: str) -> str:
    """Was musubi beim Mergen sucht (utils/lora_utils.py: lora_unet_ + Modul mit _ statt Punkten)."""
    return "lora_unet_" + dit_key.rsplit(".", 1)[0].replace(".", "_") + ".lora_down.weight"


def lightning_like(path: Path, rank: int = 4) -> dict:
    """Eine kleine Datei mit den Schlüsseln von Qwen-Image-Lightning: ohne Präfix, alpha als Skalar."""
    rng = np.random.default_rng(0)
    sd = {}
    for k in DIT_KEYS:
        module = k.rsplit(".", 1)[0]
        sd[module + ".lora_down.weight"] = rng.standard_normal((rank, 16)).astype(np.float32)
        sd[module + ".lora_up.weight"] = rng.standard_normal((16, rank)).astype(np.float32)
        sd[module + ".alpha"] = np.array(2.0, np.float16)
    save_file(sd, str(path), metadata={"quelle": "test"})
    return sd


class Keys(unittest.TestCase):
    dit = "transformer_blocks.7.attn.add_k_proj.weight"

    def test_lightning_style(self):
        self.assertEqual(to_musubi_key("transformer_blocks.7.attn.add_k_proj.lora_down.weight"), musubi_lookup(self.dit))

    def test_peft_style(self):
        self.assertEqual(to_musubi_key("transformer.transformer_blocks.7.attn.add_k_proj.lora_A.default.weight"),
                         musubi_lookup(self.dit))
        self.assertEqual(to_musubi_key("diffusion_model.transformer_blocks.7.attn.add_k_proj.lora_B.weight"),
                         "lora_unet_transformer_blocks_7_attn_add_k_proj.lora_up.weight")

    def test_musubi_untouched(self):
        k = "lora_unet_transformer_blocks_7_attn_add_k_proj.lora_down.weight"
        self.assertEqual(to_musubi_key(k), k)

    def test_alpha_and_other_keys(self):
        self.assertEqual(to_musubi_key("transformer_blocks.0.img_mlp.net.2.alpha"),
                         "lora_unet_transformer_blocks_0_img_mlp_net_2.alpha")
        self.assertIsNone(to_musubi_key("transformer_blocks.0.attn.to_q.weight"))


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="thumbify-lorakeys-"))
        self.src, self.dst = self.dir / "lightning.safetensors", self.dir / "lightning.musubi.safetensors"
        self.sd = lightning_like(self.src)

    def test_musubi_finds_every_module_only_after_the_rewrite(self):
        before = load_file(str(self.src))
        self.assertEqual(sum(musubi_lookup(k) in before for k in DIT_KEYS), 0)
        self.assertEqual(lorakeys.convert(self.src, self.dst), len(DIT_KEYS))
        after = load_file(str(self.dst))
        self.assertEqual(sum(musubi_lookup(k) in after for k in DIT_KEYS), len(DIT_KEYS))

    def test_weights_and_alpha_are_the_same_bytes(self):
        lorakeys.convert(self.src, self.dst)
        after = load_file(str(self.dst))
        self.assertEqual(len(after), len(self.sd))
        for k, v in self.sd.items():
            got = after[to_musubi_key(k)]
            self.assertEqual(got.dtype, v.dtype, k)
            np.testing.assert_array_equal(got, v, k)
        head = json.loads(self.dst.read_bytes()[8:8 + struct.unpack("<Q", self.dst.read_bytes()[:8])[0]])
        self.assertEqual(head["__metadata__"]["quelle"], "test")  # Metadaten der Quelle bleiben
        self.assertFalse((self.dir / (self.dst.name + ".new")).exists())

    def test_cut_or_foreign_file_is_written_again(self):
        self.assertTrue(lorakeys.ensure(self.src, self.dst))
        self.assertFalse(lorakeys.ensure(self.src, self.dst))  # vollständig und aus dieser Quelle: bleibt
        whole = self.dst.read_bytes()
        self.dst.write_bytes(whole[: len(whole) // 2])  # Abbruch beim Schreiben, Platte voll
        self.assertFalse(lorakeys.is_current(self.src, self.dst))
        self.assertTrue(lorakeys.ensure(self.src, self.dst))
        self.assertEqual(self.dst.read_bytes(), whole)
        lightning_like(self.src, rank=8)  # neue Fassung des Lightning-LoRA im Modellordner
        self.assertFalse(lorakeys.is_current(self.src, self.dst))
        self.dst.write_bytes(b"kaputt")
        self.assertFalse(lorakeys.is_current(self.src, self.dst))

    def test_not_a_lora(self):
        other = self.dir / "modell.safetensors"
        save_file({"transformer_blocks.0.attn.to_q.weight": np.zeros((2, 2), np.float32)}, str(other))
        with self.assertRaises(ValueError):
            lorakeys.convert(other, self.dst)
        with self.assertRaises(FileNotFoundError):
            lorakeys.ensure(self.dir / "fehlt.safetensors", self.dst)


class Preview(unittest.TestCase):
    """Die Vorschau gibt musubi die umgeschriebene Datei und legt sie als ersten Schritt des Auftrags an."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="thumbify-preview-"))
        self.src, self.dst = self.dir / "lightning.safetensors", self.dir / "lightning.musubi.safetensors"
        lightning_like(self.src)
        mine = self.dir / "ich.safetensors"
        mine.touch()
        self.patches = [mock.patch.object(config, "LIGHTNING", self.src), mock.patch.object(config, "LIGHTNING_MUSUBI", self.dst),
                        mock.patch.object(config, "THUMBS", self.dir / "thumbs"),
                        mock.patch.object(wf, "get_lora", lambda name: {"gewaehlt": "x", "trigger": "ich", "klasse": "man"}),
                        mock.patch.object(wf, "lora_file", lambda name: mine)]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def _cmd(self, job) -> list[str]:
        cmd = job.steps[-1].cmd
        assert cmd is not None
        return cmd

    def _lora_args(self, job) -> list[str]:
        cmd = self._cmd(job)
        i = cmd.index("--lora_weight")
        return cmd[i + 1:i + 3]

    def test_preview_prepares_once_and_uses_the_rewritten_file(self):
        job = wf.thumb_job("ich", "idee", 1, "vorschau", 1, config.Settings())
        self.assertEqual([s.label for s in job.steps], ["Schnelle Vorschau vorbereiten", "Bilder erzeugen"])
        self.assertFalse(self.dst.exists())  # die Anfrage selbst schreibt nichts
        rewrite = job.steps[0].func
        assert rewrite is not None
        rewrite(job)
        self.assertTrue(lorakeys.is_current(self.src, self.dst))
        self.assertIn(str(self.dst), self._lora_args(job))
        self.assertNotIn(str(self.src), self._cmd(job))
        again = wf.thumb_job("ich", "idee", 1, "vorschau", 2, config.Settings())
        self.assertEqual([s.label for s in again.steps], ["Bilder erzeugen"])

    def test_final_quality_does_not_touch_lightning(self):
        job = wf.thumb_job("ich", "idee", 1, "final", 1, config.Settings())
        self.assertEqual([s.label for s in job.steps], ["Bilder erzeugen"])
        self.assertNotIn(str(self.dst), self._cmd(job))


if __name__ == "__main__":
    unittest.main()
