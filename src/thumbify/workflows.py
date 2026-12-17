"""Foto-Sets, LoRAs und Thumbnails: legt Ordner an und baut die Jobs für die Warteschlange."""
from __future__ import annotations

import io
import json
import random
import re
import shutil
import struct
import sys
import time
import zipfile
from pathlib import Path

from PIL import Image

from . import config, musubi
from .facecheck import IMAGE_EXT, FaceModels, autocrop, check_set, similarity
from .jobs import Job, Step, get_queue

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,40}$")

# Feste Prompts zum Vergleich der Zwischenstände (gleiche Seeds für alle Checkpoints)
EVAL_PROMPTS = [
    ("close-up portrait, shocked expression, mouth open, dramatic rim light, dark studio background", 101),
    ("wearing a white shirt, outdoors in a city street at golden hour, looking into the camera", 303),
    ("pointing at the viewer, excited, bright yellow background, studio lighting", 404),
    ("laughing, wearing a red t-shirt, in a forest, natural daylight", 707),
]


def safe_name(name: str) -> str:
    name = name.strip()
    if not NAME_RE.match(name):
        raise ValueError("Name: nur Buchstaben, Ziffern, Leerzeichen, - und _, höchstens 40 Zeichen")
    return name


def _json(p: Path, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _write(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- Foto-Sets

def set_dir(name: str) -> Path:
    return config.SETS / safe_name(name)


def list_sets() -> list[dict]:
    out = []
    for d in sorted(config.SETS.glob("*")) if config.SETS.exists() else []:
        if d.is_dir():
            imgs = [f for f in (d / "bilder").glob("*") if f.suffix.lower() in IMAGE_EXT] if (d / "bilder").exists() else []
            check = _json(d / "check.json", {})
            out.append({"name": d.name, "bilder": len(imgs), "ampel": check.get("set", {}).get("ampel"),
                        "captions": sum(1 for f in imgs if f.with_suffix(".txt").exists())})
    return out


def add_photos(name: str, files: list[tuple[str, bytes]], crop: bool = True) -> int:
    """Speichert hochgeladene Fotos. Mit ``crop`` wird jedes auf Kopf und Schultern zugeschnitten (Original bleibt in /original)."""
    d = set_dir(name)
    orig, imgs = d / "original", d / "bilder"
    orig.mkdir(parents=True, exist_ok=True)
    imgs.mkdir(parents=True, exist_ok=True)
    fm = FaceModels() if crop else None
    n = 0
    for fname, data in files:
        stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(fname).stem)[:60] or "foto"
        ext = Path(fname).suffix.lower()
        if ext not in IMAGE_EXT:
            continue
        src = orig / f"{stem}{ext}"
        i = 1
        while src.exists():
            src = orig / f"{stem}_{i}{ext}"
            i += 1
        src.write_bytes(data)
        dst = imgs / f"{src.stem}.jpg"
        if not (crop and autocrop(src, dst, fm)):
            from .facecheck import load_rgb
            im = load_rgb(src)
            im.thumbnail((2048, 2048))
            im.save(dst, quality=95)
        n += 1
    (d / "check.json").unlink(missing_ok=True)
    return n


def remove_photo(name: str, image: str) -> None:
    imgs = set_dir(name) / "bilder"
    f = imgs / Path(image).name
    f.unlink(missing_ok=True)
    f.with_suffix(".txt").unlink(missing_ok=True)
    (set_dir(name) / "check.json").unlink(missing_ok=True)


def run_check(name: str) -> dict:
    d = set_dir(name)
    res = check_set(d / "bilder")
    for b in res["bilder"]:
        t = (d / "bilder" / b["bild"]).with_suffix(".txt")
        b["caption"] = t.read_text(encoding="utf-8") if t.exists() else ""
    _write(d / "check.json", res)
    return res


def get_set(name: str) -> dict:
    d = set_dir(name)
    check = _json(d / "check.json")
    imgs = sorted(f for f in (d / "bilder").glob("*") if f.suffix.lower() in IMAGE_EXT) if (d / "bilder").exists() else []
    caps = {f.name: (f.with_suffix(".txt").read_text(encoding="utf-8") if f.with_suffix(".txt").exists() else "") for f in imgs}
    return {"name": d.name, "bilder": [f.name for f in imgs], "captions": caps, "check": check, "meta": _json(d / "set.json", {})}


def save_caption(name: str, image: str, text: str) -> None:
    f = set_dir(name) / "bilder" / Path(image).name
    f.with_suffix(".txt").write_text(text.strip(), encoding="utf-8")


def caption_job(name: str, trigger: str, klasse: str, only_missing: bool) -> Job:
    d = set_dir(name)
    _write(d / "set.json", {"trigger": trigger, "klasse": klasse})
    cmd = [str(config.PYTHON), "-m", "thumbify.captions", "--dir", str(d / "bilder"), "--trigger", trigger, "--klasse", klasse]
    if only_missing:
        cmd.append("--nur-fehlende")

    def parse(line: str):
        if line.startswith("{"):
            try:
                ev = json.loads(line)
            except ValueError:
                return None
            if ev.get("event") == "progress":
                return {"done": ev["done"], "total": ev["total"], "letzte": ev.get("caption", "")}
        return None

    return Job(kind="captions", title=f"Bildbeschreibungen für {name}", steps=[Step("Bildbeschreibungen", cmd=cmd, parse=parse)])


# ---------------------------------------------------------------- LoRAs

def lora_dir(name: str) -> Path:
    return config.LORAS / safe_name(name)


def list_loras() -> list[dict]:
    out = []
    for d in sorted(config.LORAS.glob("*")) if config.LORAS.exists() else []:
        meta = _json(d / "lora.json")
        if meta:
            if _interrupted(meta):
                meta["status"] = "unterbrochen"
            out.append(meta)
    return out


def get_lora(name: str) -> dict:
    meta = _json(lora_dir(name) / "lora.json")
    if not meta:
        raise FileNotFoundError(name)
    return meta


def _training_active(lora: str) -> bool:
    titel = f"LoRA {lora} trainieren"
    return any(j.title == titel and j.status in ("laeuft", "wartet") for j in list(get_queue().jobs.values()))


def _interrupted(meta: dict) -> bool:
    """Nicht fertig und kein Job dazu: Strom weg, Absturz, Fehler oder abgebrochen."""
    return meta.get("status") != "fertig" and not _training_active(meta["name"])


def lora_view(name: str) -> dict:
    """Das LoRA für die Oberfläche. ``fortsetzen_ab`` sagt, wo ein unterbrochenes Training weitergeht: der Schritt
    des letzten Trainingszustands, oder 0 für einen Neustart mit denselben Bildern, wenn noch nichts gespeichert war.
    None heißt: läuft, wartet, ist fertig oder hat Zwischenstände ohne brauchbaren Zustand.
    Solange das Training läuft oder wartet, fasst das hier keinen Zustand an, musubi schreibt gerade daran."""
    meta = get_lora(name)
    meta["fortsetzen_ab"] = None
    if _interrupted(meta):
        meta["status"] = "unterbrochen"
        point = resume_point(name)
        if point:
            meta["fortsetzen_ab"] = point["schritt"]
        elif not _has_checkpoints(lora_dir(name), meta["datei"]):
            meta["fortsetzen_ab"] = 0
    return meta


def select_checkpoint(name: str, file: str) -> dict:
    d = lora_dir(name)
    meta = get_lora(name)
    if not (d / Path(file).name).exists():
        raise FileNotFoundError(file)
    meta["gewaehlt"] = Path(file).name
    _write(d / "lora.json", meta)
    return meta


def lora_file(name: str) -> Path:
    meta = get_lora(name)
    return lora_dir(name) / meta["gewaehlt"]


def train_job(lora: str, set_name: str, settings: config.Settings) -> Job:
    d = lora_dir(lora)
    titel = f"LoRA {lora} trainieren"
    if (d / "lora.json").exists():
        if _training_active(lora) or any(d.glob("*.safetensors")):
            raise ValueError(f"Ein LoRA namens {lora} gibt es schon")
    sd = set_dir(set_name)
    meta_set = _json(sd / "set.json", {})
    if not meta_set.get("trigger"):
        raise ValueError("Für das Set fehlen noch die Bildbeschreibungen (Triggerwort)")
    if d.exists() and not any(d.glob("*.safetensors")):
        shutil.rmtree(d)  # Rest eines Trainings, das vor dem ersten Zwischenstand abgebrochen ist
    file_stem = re.sub(r"[^A-Za-z0-9_-]", "_", lora)
    d.mkdir(parents=True)
    # Kopie der Trainingsdaten, damit spätere Änderungen am Set das LoRA nicht verändern
    train_imgs = d / "trainingsbilder"
    shutil.copytree(sd / "bilder", train_imgs)
    toml = d / "dataset.toml"
    toml.write_text(musubi.dataset_toml(train_imgs, d / "cache", settings.resolution), encoding="utf-8")
    meta = {"name": lora, "datei": file_stem, "set": set_name, "trigger": meta_set["trigger"], "klasse": meta_set.get("klasse", "man"),
            "erstellt": time.strftime("%Y-%m-%d %H:%M"), "status": "training", "schritte": settings.train_steps,
            "checkpoints": [], "gewaehlt": None, "speichern_alle": settings.save_every}
    _write(d / "lora.json", meta)
    steps = [Step("Daten vorbereiten: Bilder", cmd=c, weight=0.3) for c in musubi.cache_cmds(toml)[:1]]
    steps += [Step("Daten vorbereiten: Texte", cmd=c, weight=0.3) for c in musubi.cache_cmds(toml)[1:]]
    steps.append(Step("Training", cmd=musubi.train_cmd(toml, d, file_stem, settings), parse=musubi.parse_train, weight=10))
    return _training_tail(lora, titel, steps)


def _training_tail(lora: str, titel: str, steps: list[Step], resumed: bool = False) -> Job:
    d = lora_dir(lora)

    def evaluate(job: Job) -> None:
        _evaluate(job, lora)

    steps.append(Step("Zwischenstände vergleichen", func=evaluate, weight=2))

    def done(job: Job) -> None:
        m = get_lora(lora)
        m["status"] = "fertig"
        if not resumed:  # nach einer Unterbrechung kennt der Job nur die Zeit seines letzten Teils
            m["dauer_min"] = round((time.time() - (job.started or time.time())) / 60)
        _write(d / "lora.json", m)
        _remove_states(d)  # nur zum Fortsetzen gebraucht

    return Job(kind="training", title=titel, steps=steps, on_done=done)


# ---------------------------------------------------------------- Training fortsetzen

STATE_RE = re.compile(r"-step(\d+)-state$")  # musubi schreibt am Ende noch <name>-state, den braucht hier niemand


def _state_complete(s: Path, thorough: bool = False) -> bool:
    """Ein Zustand ist nur brauchbar, wenn jede Datei ganz geschrieben ist. Der Strom kann mitten im Speichern
    weggehen: dann fehlt die letzte Datei (accelerate schreibt random_states zuletzt) oder eine ist abgeschnitten.
    Geprüft werden Länge und Inhaltsverzeichnis, das kostet auch bei mehreren GB nur ein paar Lesezugriffe.
    ``thorough`` liest die torch-Dateien einmal ganz und vergleicht ihre Prüfsummen."""
    st = s / "model.safetensors"
    try:
        with st.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
        end = max((v["data_offsets"][1] for k, v in head.items() if k != "__metadata__"), default=0)
        if st.stat().st_size != 8 + n + end:
            return False
        rest = {f.name for f in s.iterdir() if f.suffix in (".bin", ".pkl", ".pt")} | {"optimizer.bin", "random_states_0.pkl"}
        for name in sorted(rest):
            # torch.save schreibt ein ZIP mit dem Verzeichnis am Dateiende, einer abgeschnittenen Datei fehlt es
            with zipfile.ZipFile(s / name) as z:
                if not z.namelist() or (thorough and z.testzip() is not None):
                    return False
    except (OSError, ValueError, KeyError, struct.error, zipfile.BadZipFile):
        return False
    return True


def _resume_dirs(d: Path) -> list[tuple[int, Path]]:
    """Der LoRA-Ordner (Versatz 0) und die Ordner früherer Fortsetzungen mit ihrem Versatz in Schritten."""
    out = [(0, d)]
    for f in sorted(d.glob("fortsetzung-*")):
        info = _json(f / "versatz.json")
        if info:
            out.append((int(info["versatz"]), f))
    return out


def resume_point(lora: str, thorough: bool = False) -> dict | None:
    """Neuester vollständiger Trainingszustand: {"schritt": echter Schritt, "pfad": Ordner} oder None.
    musubi hält die zwei neuesten vor. Ist der neueste nicht ganz geschrieben, zählt der davor."""
    states = []
    for off, folder in _resume_dirs(lora_dir(lora)):
        for s in folder.glob("*-state"):
            m = STATE_RE.search(s.name)
            if m and s.is_dir():
                states.append((off + int(m.group(1)), s))
    for step, s in sorted(states, reverse=True):
        if _state_complete(s, thorough):
            return {"schritt": step, "pfad": s}
    return None


def _has_checkpoints(d: Path, stem: str) -> bool:
    return any(any(folder.glob(f"{stem}*.safetensors")) for _, folder in _resume_dirs(d))


def _collect(d: Path, stem: str) -> None:
    """Holt die Zwischenstände aus den Fortsetzungs-Ordnern in den LoRA-Ordner, mit dem echten Schritt im Namen.
    Läuft beliebig oft: was schon verschoben ist, ist weg aus dem Unterordner."""
    for off, folder in _resume_dirs(d)[1:]:
        for f in folder.glob(f"{stem}*.safetensors"):
            m = re.search(r"-step(\d+)$", f.stem)
            name = f"{stem}-step{off + int(m.group(1)):08d}.safetensors" if m else f"{stem}.safetensors"
            f.replace(d / name)


def _remove_states(d: Path, keep: Path | None = None) -> None:
    for _, folder in _resume_dirs(d):
        for s in folder.glob("*-state"):
            if s != keep:
                shutil.rmtree(s, ignore_errors=True)
    for f in d.glob("fortsetzung-*"):
        if not any(f.glob("*-state")) and not any(f.glob("*.safetensors")):
            shutil.rmtree(f, ignore_errors=True)


def resume_job(lora: str, settings: config.Settings) -> Job:
    """Setzt ein unterbrochenes Training am letzten gespeicherten Zustand fort (Strom weg, Absturz, abgebrochen).
    Gibt es noch keinen Zustand (abgebrochen vor dem ersten Zwischenstand), startet es mit denselben Bildern neu."""
    d = lora_dir(lora)
    meta = get_lora(lora)
    if _training_active(meta["name"]):
        raise ValueError(f"{lora} trainiert gerade")
    if meta.get("status") == "fertig":
        raise ValueError(f"{lora} ist schon fertig trainiert")
    stem, total = meta["datei"], meta["schritte"]
    save_every = meta.get("speichern_alle", settings.save_every)
    point = resume_point(lora, thorough=True)
    if not point and _has_checkpoints(d, stem):  # ein Neustart würde die vorhandenen Zwischenstände löschen
        raise ValueError("Kein vollständiger Trainingszustand da, das Training lässt sich nicht fortsetzen")
    start = point["schritt"] if point else 0
    # Zwischenstände nach dem Zustand können halb geschrieben sein (der Strom ging beim Speichern weg) und werden neu erzeugt
    _collect(d, stem)
    for st, f in _checkpoints(d, stem):
        if start < st < 10 ** 9 or (st == 10 ** 9 and start < total):
            f.unlink()
    out = d / f"fortsetzung-{start:08d}" if point else d
    if point and out.exists():
        shutil.rmtree(out)  # Rest eines Fortsetzungsversuchs, der vor seinem ersten Zustand abgebrochen ist
    _remove_states(d, keep=point["pfad"] if point else None)  # ältere und halb geschriebene Zustände
    if point:
        out.mkdir()
        _write(out / "versatz.json", {"versatz": start})
    meta["status"] = "training"
    _write(d / "lora.json", meta)

    toml = d / "dataset.toml"
    # ohne Zustand kann auch der Cache halb geschrieben sein, dann wird er neu gerechnet
    caches = musubi.cache_cmds(toml, skip_existing=bool(point))
    wort = "prüfen" if point else "vorbereiten"
    steps = [Step(f"Daten {wort}: Bilder", cmd=caches[0], weight=0.1 if point else 0.3),
             Step(f"Daten {wort}: Texte", cmd=caches[1], weight=0.1 if point else 0.3)]

    def parse(line: str):
        info = musubi.parse_train(line)
        if info and "step" in info:
            info = dict(info, step=info["step"] + start, total=total)
        return info

    if start < total:  # sonst lief das Training durch und nur der Vergleich danach fehlt
        cmd = musubi.train_cmd(toml, out, stem, settings, steps=total - start, save_every=save_every,
                               resume=point["pfad"] if point else None)
        # Gewicht 10 wie beim ersten Lauf: der Balken zeigt den echten Schritt (start + n von total)
        steps.append(Step(f"Training ab Schritt {start}" if point else "Training", cmd=cmd, parse=parse, weight=10))
    steps.append(Step("Zwischenstände einsammeln", func=lambda job: _collect(d, stem), weight=0.05))
    return _training_tail(lora, f"LoRA {meta['name']} trainieren", steps, resumed=bool(point))


def _checkpoints(d: Path, stem: str) -> list[tuple[int, Path]]:
    out = []
    for f in d.glob(f"{stem}*.safetensors"):
        m = re.search(r"-step(\d+)$", f.stem)
        step = int(m.group(1)) if m else 10 ** 9  # Enddatei
        out.append((step, f))
    return sorted(out)


def _evaluate(job: Job, lora: str) -> None:
    """Erzeugt für die zweite Hälfte der Checkpoints je 4 Testbilder und misst die Ähnlichkeit zum Set."""
    from .jobs import get_queue  # noqa: F401  (nur für Typen)
    import subprocess

    d = lora_dir(lora)
    meta = get_lora(lora)
    cps = _checkpoints(d, meta["datei"])
    final = [c for c in cps if c[0] == 10 ** 9]
    steps_only = [c for c in cps if c[0] != 10 ** 9]
    total = meta["schritte"]
    chosen = [c for c in steps_only if c[0] >= total * 0.5] + [(total, f) for _, f in final]
    # doppelte Enddatei (gleicher Stand wie letzter Zwischenstand) vermeiden
    seen, todo = set(), []
    for st, f in chosen:
        if st not in seen:
            seen.add(st)
            todo.append((st, f))
    prefix = f"a photo of {meta['trigger']} {meta['klasse']}, "
    results = []
    for k, (st, f) in enumerate(todo, 1):
        job.step = f"Zwischenstand {k}/{len(todo)} (Schritt {st})"
        job.save()
        out = d / "vergleich" / f"schritt_{st:05d}"
        out.mkdir(parents=True, exist_ok=True)
        pf = out / "prompts.txt"
        pf.write_text("\n".join(musubi.prompt_line(prefix + p, 1024, 1024, seed, 20, 4.0) for p, seed in EVAL_PROMPTS),
                      encoding="utf-8")
        cmd = musubi.generate_cmd(pf, out, [(f, 1.0)])
        job.log(" ".join(cmd))
        r = subprocess.run(cmd, cwd=str(config.DATA), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=_env(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        job.log(r.stdout[-4000:])
        if r.returncode != 0:
            raise RuntimeError(f"Testbilder für Schritt {st} fehlgeschlagen")
        imgs = sorted(out.glob("*.png"))
        sims = similarity(d / "trainingsbilder", imgs)
        vals = [s["aehnlichkeit"] or 0 for s in sims]
        results.append({"schritt": st, "datei": f.name, "aehnlichkeit": round(sum(vals) / max(1, len(vals)), 3),
                        "bilder": [str(i.relative_to(d)).replace("\\", "/") for i in imgs]})
        job.progress = min(0.99, job.progress + 0.15 / max(1, len(todo)))
        job.save()
    meta = get_lora(lora)
    meta["checkpoints"] = results
    # Empfehlung: höchste Ähnlichkeit; bei Gleichstand (±0,01) der frühere Stand, der folgt meist dem Prompt besser
    if results:
        best = max(r["aehnlichkeit"] for r in results)
        rec = next(r for r in results if r["aehnlichkeit"] >= best - 0.01)
        meta["empfohlen"] = rec["datei"]
        meta["gewaehlt"] = meta.get("gewaehlt") or rec["datei"]
    _write(d / "lora.json", meta)


def _env() -> dict:
    import os
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTORCH_HIP_ALLOC_CONF="expandable_segments:True")
    return env


# ---------------------------------------------------------------- Thumbnails

def thumb_job(lora: str, idea: str, variants: int, mode: str, seed: int | None, settings: config.Settings,
              lora_strength: float = 1.0) -> Job:
    meta = get_lora(lora)
    if not meta.get("gewaehlt"):
        raise ValueError("Das LoRA hat noch keinen gewählten Stand")
    w, h = settings.thumb_size
    if mode == "vorschau":
        steps, cfg, loras = settings.preview_steps, 1.0, [(lora_file(lora), lora_strength), (config.LIGHTNING, 1.0)]
    else:
        steps, cfg, loras = settings.final_steps, settings.final_cfg, [(lora_file(lora), lora_strength)]
    base = seed if seed is not None else random.randint(1, 2 ** 31 - 1)
    stamp, n = time.strftime("%Y%m%d-%H%M%S"), 1
    tid = stamp
    while (config.THUMBS / tid).exists():  # zwei Aufträge in derselben Sekunde
        n += 1
        tid = f"{stamp}-{n}"
    out = config.THUMBS / tid
    out.mkdir(parents=True)
    prompt = f"a photo of {meta['trigger']} {meta['klasse']}, {idea.strip()}"
    seeds = [base + i for i in range(variants)]
    pf = out / "prompts.txt"
    pf.write_text("\n".join(musubi.prompt_line(prompt, w, h, s, steps, cfg) for s in seeds), encoding="utf-8")
    _write(out / "thumb.json", {"id": tid, "lora": lora, "idee": idea, "prompt": prompt, "modus": mode, "seeds": seeds,
                                "schritte": steps, "cfg": cfg, "staerke": lora_strength, "erstellt": time.strftime("%Y-%m-%d %H:%M")})

    def done(job: Job) -> None:
        m = _json(out / "thumb.json")
        imgs = sorted(out.glob("*.png"))
        m["bilder"] = [i.name for i in imgs]
        m["dauer_s"] = round(time.time() - (job.started or time.time()))
        _write(out / "thumb.json", m)
        try:
            check_thumbs(tid)
        except Exception as exc:  # der Check darf die Bilder nie verhindern
            job.log(f"Thumbnail-Check fehlgeschlagen: {exc}")
        job.result = {"thumb": tid}

    return Job(kind="thumbnail", title=f"{variants} Varianten: {idea[:40]}",
               steps=[Step("Bilder erzeugen", cmd=musubi.generate_cmd(pf, out, loras), parse=musubi.parse_generate)],
               on_done=done)


def check_thumbs(tid: str) -> dict:
    """Thumbnail-Check für alle Bilder eines Auftrags (läuft ohne Grafikkarte, gut 0,2 s pro Bild)."""
    from . import thumbcheck

    d = config.THUMBS / tid
    m = _json(d / "thumb.json")
    if not m:
        raise FileNotFoundError(tid)
    fm = FaceModels()
    ref = None
    try:
        ref = thumbcheck.reference_embedding(lora_dir(m["lora"]) / "trainingsbilder", fm)
    except Exception:
        pass
    texte = m.get("texte", {})  # Bilder mit Text gelten als fertig, dann entfällt „Platz für Text“
    m["checks"] = {b: thumbcheck.check(d / b, fm, ref, fertig=b in texte) for b in m.get("bilder", [])}
    _write(d / "thumb.json", m)
    return m["checks"]


def enhance_thumb(tid: str, bild: str) -> dict:
    """Legt eine aufgehellte, nachgeschärfte Kopie neben das Bild (Original bleibt) und prüft sie."""
    from . import thumbcheck

    d = config.THUMBS / tid
    m = _json(d / "thumb.json")
    if not m or bild not in m.get("bilder", []):
        raise FileNotFoundError(bild)
    neu = Path(bild).stem + "_aufbereitet.png"
    if neu not in m["bilder"]:
        thumbcheck.aufbereiten(d / bild, d / neu)
        k = m["bilder"].index(bild)
        m["bilder"].insert(k + 1, neu)
        if k < len(m.get("seeds", [])):
            m["seeds"].insert(k + 1, m["seeds"][k])
        _write(d / "thumb.json", m)
    checks = check_thumbs(tid)
    return {"bild": neu, "check": checks[neu]}


def save_text(tid: str, basis: str, ebenen: list, png: bytes, ziel: str | None = None) -> dict:
    """Speichert ein Thumbnail mit Text als Kopie neben dem Bild. Die Textebenen bleiben in thumb.json bearbeitbar.
    ``ziel``: vorhandene Textfassung überschreiben, sonst entsteht eine neue."""
    d = config.THUMBS / tid
    m = _json(d / "thumb.json")
    if not m or basis not in m.get("bilder", []):
        raise FileNotFoundError(basis)
    texte = m.setdefault("texte", {})
    if basis in texte:
        raise ValueError("Text kommt immer auf das Bild ohne Text")
    if ziel and texte.get(ziel, {}).get("basis") != basis:
        raise FileNotFoundError(ziel)
    try:
        with Image.open(io.BytesIO(png)) as neu, Image.open(d / basis) as alt:
            ok = neu.format == "PNG" and neu.size == alt.size
            neu.load()
    except Exception as exc:
        raise ValueError("Das Bild mit Text ist beschädigt") from exc
    if not ok:
        raise ValueError("Das Bild mit Text passt nicht zum Original")
    if not ziel:
        n = 1
        while (d / (ziel := f"{Path(basis).stem}_text{n}.png")).exists():
            n += 1
        k = m["bilder"].index(basis)
        while k + 1 < len(m["bilder"]) and texte.get(m["bilder"][k + 1], {}).get("basis") == basis:
            k += 1  # hinter die schon vorhandenen Textfassungen
        m["bilder"].insert(k + 1, ziel)
        if k < len(m.get("seeds", [])):
            m["seeds"].insert(k + 1, m["seeds"][k])
    (d / ziel).write_bytes(png)
    texte[ziel] = {"basis": basis, "ebenen": ebenen, "stand": time.time_ns() // 1_000_000}
    _write(d / "thumb.json", m)
    return {"bild": ziel, "check": check_thumbs(tid)[ziel], "stand": texte[ziel]["stand"]}


def check_upload(filename: str, data: bytes, lora: str | None = None) -> dict:
    """Prüft ein eigenes, fertiges Thumbnail (zum Beispiel ein bereits hochgeladenes)."""
    from . import thumbcheck

    ext = Path(filename).suffix.lower()
    if ext not in IMAGE_EXT:
        raise ValueError("Bitte ein Bild hochladen (JPG, PNG oder WEBP)")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = config.DATA / "checks"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{stamp}_{re.sub(r'[^A-Za-z0-9_.-]', '_', Path(filename).stem)[:40]}{ext}"
    f.write_bytes(data)
    fm = FaceModels()
    ref = thumbcheck.reference_embedding(lora_dir(lora) / "trainingsbilder", fm) if lora else None
    r = thumbcheck.check(f, fm, ref, fertig=True)
    r["datei"] = f"checks/{f.name}"
    _write(f.with_suffix(".json"), r)
    return r


def list_checks() -> list[dict]:
    d = config.DATA / "checks"
    return [_json(f) for f in sorted(d.glob("*.json"), reverse=True)] if d.exists() else []


def list_thumbs() -> list[dict]:
    out = []
    for d in sorted(config.THUMBS.glob("*"), reverse=True) if config.THUMBS.exists() else []:
        m = _json(d / "thumb.json")
        if m and m.get("bilder"):
            out.append(m)
    return out
