"""Befehle für musubi-tuner (kohya-ss, Apache 2.0): Cache, Training, Bilderzeugung mit Qwen-Image-2512."""
from __future__ import annotations

import re
from pathlib import Path

from . import config



def SRC() -> Path:
    """Ordner der musubi-tuner-Skripte: installiertes Paket, sonst ein Checkout unter THUMBIFY_MUSUBI."""
    import importlib.util

    spec = importlib.util.find_spec("musubi_tuner")
    if spec and spec.origin:
        return Path(spec.origin).parent
    return config.MUSUBI / "src" / "musubi_tuner"


def dataset_toml(image_dir: Path, cache_dir: Path, resolution: int) -> str:
    return (
        "[general]\n"
        f"resolution = [{resolution}, {resolution}]\n"
        'caption_extension = ".txt"\n'
        "batch_size = 1\nenable_bucket = true\nbucket_no_upscale = false\n\n"
        "[[datasets]]\n"
        f'image_directory = "{image_dir.as_posix()}"\n'
        f'cache_directory = "{cache_dir.as_posix()}"\n'
        "num_repeats = 1\n"
    )


def cache_cmds(toml: Path) -> list[list[str]]:
    py = str(config.PYTHON)
    return [
        [py, str(SRC() / "qwen_image_cache_latents.py"), "--dataset_config", str(toml), "--vae", str(config.VAE)],
        [py, str(SRC() / "qwen_image_cache_text_encoder_outputs.py"), "--dataset_config", str(toml),
         "--text_encoder", str(config.TEXT_ENCODER), "--batch_size", "1"],
    ]


def train_cmd(toml: Path, out_dir: Path, name: str, s: config.Settings) -> list[str]:
    # fp8 + Block-Swap 4: ~26 GB, 5,2 s/Schritt auf der R9700 bei 1024 px (gemessen 02.12.2026)
    return [
        str(config.PYTHON), "-m", "accelerate.commands.launch", "--num_processes", "1", "--num_machines", "1",
        "--mixed_precision", "bf16", "--dynamo_backend", "no", "--num_cpu_threads_per_process", "1",
        str(SRC() / "qwen_image_train_network.py"),
        "--dit", str(config.DIT), "--vae", str(config.VAE), "--text_encoder", str(config.TEXT_ENCODER),
        "--dataset_config", str(toml), "--sdpa", "--mixed_precision", "bf16", "--fp8_base", "--fp8_scaled",
        "--blocks_to_swap", str(s.train_blocks_to_swap),
        "--timestep_sampling", "shift", "--weighting_scheme", "none", "--discrete_flow_shift", "2.2",
        "--optimizer_type", "adamw", "--learning_rate", s.learning_rate, "--gradient_checkpointing",
        "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers",
        "--network_module", "networks.lora_qwen_image", "--network_dim", str(s.rank), "--network_alpha", str(s.rank),
        "--max_train_steps", str(s.train_steps), "--save_every_n_steps", str(s.save_every), "--seed", "42",
        "--output_dir", str(out_dir), "--output_name", name,
    ]


def prompt_line(prompt: str, w: int, h: int, seed: int, steps: int, cfg: float) -> str:
    prompt = prompt.replace("\n", " ").replace(" --", " -")
    return f"{prompt} --w {w} --h {h} --d {seed} --s {steps} --l {cfg}"


def generate_cmd(prompt_file: Path, out_dir: Path, loras: list[tuple[Path, float]]) -> list[str]:
    # Kein Block-Swap: mit Swap kommen unter ROCm/Windows ab dem zweiten Bild eines Stapels kaputte Bilder.
    # Ohne Swap passt fp8 in 32 GB (~23 GB) und ist sogar schneller.
    cmd = [
        str(config.PYTHON), str(SRC() / "qwen_image_generate_image.py"),
        "--dit", str(config.DIT), "--vae", str(config.VAE), "--text_encoder", str(config.TEXT_ENCODER),
        "--fp8_scaled", "--attn_mode", "sdpa", "--negative_prompt", " ",
        "--from_file", str(prompt_file), "--save_path", str(out_dir), "--output_type", "images",
        "--blocks_to_swap", "0", "--vae_enable_tiling",
    ]
    if loras:
        cmd += ["--lora_weight", *[str(p) for p, _ in loras], "--lora_multiplier", *[str(m) for _, m in loras]]
    return cmd


_STEP = re.compile(r"steps:\s+\d+%.*?\|\s*(\d+)/(\d+)\s*\[([^<\]]*)<([^,\]]*),\s*([\d.]+)s/it(?:,\s*avr_loss=([\d.]+))?")
_DENOISE = re.compile(r"Denoising steps:\s+\d+%.*?\|\s*(\d+)/(\d+)")
_SAVED = re.compile(r"saving checkpoint:\s*(.+\.safetensors)")
_GEN = re.compile(r"Generating latent for prompt (\d+)/(\d+)")


def parse_train(line: str) -> dict | None:
    if m := _STEP.search(line):
        step, total, _, eta, spi, loss = m.groups()
        return {"step": int(step), "total": int(total), "eta": eta.strip(), "s_per_step": float(spi),
                "loss": float(loss) if loss else None}
    if m := _SAVED.search(line):
        return {"checkpoint": m.group(1).strip()}
    return None


def parse_generate(line: str) -> dict | None:
    if m := _GEN.search(line):
        return {"bild": int(m.group(1)), "bilder": int(m.group(2))}
    if m := _DENOISE.search(line):
        return {"schritt": int(m.group(1)), "schritte": int(m.group(2))}
    return None
