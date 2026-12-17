"""Lokale Weboberfläche (http://127.0.0.1:7860)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, download, gpu, musubi, sammlungen, schriften, workflows as wf
from .jobs import get_queue

WEB = Path(__file__).parent / "web"
app = FastAPI(title="thumbify")


@app.exception_handler(ValueError)
async def _value_error(_, exc: ValueError):
    return JSONResponse({"fehler": str(exc)}, status_code=400)


@app.exception_handler(FileNotFoundError)
async def _not_found(_, exc: FileNotFoundError):
    return JSONResponse({"fehler": f"nicht gefunden: {exc}"}, status_code=404)


@app.on_event("startup")
def _startup() -> None:
    config.ensure_dirs()
    get_queue()
    gpu.start()
    download.start_if_missing()  # fehlende Modelle im Hintergrund laden (THUMBIFY_AUTO_DOWNLOAD=0 schaltet es ab)


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/media/{path:path}")
def media(path: str):
    p = (config.DATA / path).resolve()
    if config.DATA not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


# ---------------------------------------------------------------- Status

@app.get("/api/status")
def status():
    files = {"Bildmodell": config.DIT, "VAE": config.VAE, "Text-Encoder": config.TEXT_ENCODER,
             "Lightning": config.LIGHTNING, "Gesichtserkennung": config.YUNET, "Gesichtsmerkmale": config.SFACE,
             "Texterkennung": config.TEXTFINDER}
    return {"gpu": gpu.state(), "modelle": {k: v.exists() for k, v in files.items()},
            "download": download.state(), "musubi": musubi.SRC().exists(), "daten": str(config.DATA)}


@app.get("/api/jobs")
def jobs():
    return get_queue().list()


@app.post("/api/jobs/{job_id}/abbrechen")
def cancel(job_id: str):
    get_queue().cancel(job_id)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str):
    p = config.JOBS / f"{Path(job_id).name}.log"
    return {"log": p.read_text(encoding="utf-8", errors="replace")[-20000:] if p.exists() else ""}


# ---------------------------------------------------------------- Foto-Sets

@app.get("/api/sets")
def sets():
    return wf.list_sets()


class NewSet(BaseModel):
    name: str


@app.post("/api/sets")
def new_set(body: NewSet):
    d = wf.set_dir(body.name)
    (d / "bilder").mkdir(parents=True, exist_ok=True)
    return {"name": d.name}


@app.get("/api/sets/{name}")
def get_set(name: str):
    return wf.get_set(name)


@app.post("/api/sets/{name}/fotos")
async def upload(name: str, fotos: list[UploadFile] = File(...), zuschneiden: bool = Form(True)):
    files = [(f.filename or "foto.jpg", await f.read()) for f in fotos]
    n = await run_in_threadpool(wf.add_photos, name, files, zuschneiden)
    return {"hinzugefuegt": n}


@app.delete("/api/sets/{name}/fotos/{bild}")
def delete_photo(name: str, bild: str):
    wf.remove_photo(name, bild)
    return {"ok": True}


@app.post("/api/sets/{name}/pruefen")
async def check(name: str):
    return await run_in_threadpool(wf.run_check, name)


class Caption(BaseModel):
    text: str


@app.put("/api/sets/{name}/captions/{bild}")
def put_caption(name: str, bild: str, body: Caption):
    wf.save_caption(name, bild, body.text)
    return {"ok": True}


class CaptionJob(BaseModel):
    trigger: str
    klasse: str = "man"
    nur_fehlende: bool = False


@app.post("/api/sets/{name}/captions")
def caption_job(name: str, body: CaptionJob):
    trig = body.trigger.strip().lower()
    if not trig.isalnum() or len(trig) > 12:
        raise ValueError("Triggerwort: ein Fantasiewort aus Buchstaben und Ziffern, zum Beispiel n1lsn")
    download.require(config.TEXT_ENCODER)
    return get_queue().submit(wf.caption_job(name, trig, body.klasse, body.nur_fehlende)).public()


# ---------------------------------------------------------------- LoRAs

@app.get("/api/loras")
def loras():
    return wf.list_loras()


@app.get("/api/loras/{name}")
def lora(name: str):
    return wf.get_lora(name)


class Train(BaseModel):
    name: str
    set: str
    schritte: int | None = None


@app.post("/api/loras")
def train(body: Train):
    download.require(config.DIT, config.VAE, config.TEXT_ENCODER)
    s = config.Settings.load()
    if body.schritte:
        s.train_steps = max(250, min(4000, body.schritte))
    return get_queue().submit(wf.train_job(wf.safe_name(body.name), body.set, s)).public()


class Select(BaseModel):
    datei: str


@app.post("/api/loras/{name}/auswahl")
def select(name: str, body: Select):
    return wf.select_checkpoint(name, body.datei)


# ---------------------------------------------------------------- Thumbnails

class Thumb(BaseModel):
    lora: str
    idee: str
    varianten: int = 4
    modus: str = "vorschau"  # vorschau (Lightning, 8 Schritte) oder final (25 Schritte)
    seed: int | None = None
    staerke: float = 1.0


@app.post("/api/thumbs")
def thumb(body: Thumb):
    if not body.idee.strip():
        raise ValueError("Beschreibe kurz, was auf dem Thumbnail passieren soll")
    download.require(config.DIT, config.VAE, config.TEXT_ENCODER, *([config.LIGHTNING] if body.modus == "vorschau" else []))
    s = config.Settings.load()
    job = wf.thumb_job(body.lora, body.idee, max(1, min(8, body.varianten)), body.modus, body.seed, s,
                       max(0.3, min(1.3, body.staerke)))
    return get_queue().submit(job).public()


@app.post("/api/thumbs/{tid}/pruefen")
async def thumb_check(tid: str):
    if not wf.NAME_RE.match(tid):
        raise ValueError("unbekannter Auftrag")
    return await run_in_threadpool(wf.check_thumbs, tid)


class Bild(BaseModel):
    bild: str


@app.post("/api/thumbs/{tid}/aufbereiten")
async def thumb_enhance(tid: str, body: Bild):
    if not wf.NAME_RE.match(tid):
        raise ValueError("unbekannter Auftrag")
    return await run_in_threadpool(wf.enhance_thumb, tid, Path(body.bild).name)


@app.get("/api/schriften")
def fonts():
    return schriften.liste()


@app.get("/api/schriften/{sid}")
def font_file(sid: str):
    return Response(schriften.datei(sid), media_type="font/sfnt", headers={"Cache-Control": "max-age=86400"})


@app.post("/api/thumbs/{tid}/text")
async def thumb_text(tid: str, png: UploadFile = File(...), basis: str = Form(...), ebenen: str = Form(...), ziel: str = Form("")):
    if not wf.NAME_RE.match(tid):
        raise ValueError("unbekannter Auftrag")
    daten = json.loads(ebenen)
    if not isinstance(daten, list) or not all(isinstance(e, dict) for e in daten):
        raise ValueError("Textebenen nicht lesbar")
    return await run_in_threadpool(wf.save_text, tid, Path(basis).name, daten, await png.read(), Path(ziel).name if ziel else None)


@app.post("/api/thumbcheck")
async def own_check(bild: UploadFile = File(...), lora: str = Form("")):
    data = await bild.read()
    return await run_in_threadpool(wf.check_upload, bild.filename or "thumbnail.jpg", data, lora or None)


@app.get("/api/thumbcheck")
def own_checks():
    return wf.list_checks()


class Sammlung(BaseModel):
    name: str
    videos: list[dict]


@app.get("/api/sammlungen")
def collections():
    return sammlungen.liste()


@app.post("/api/sammlungen")
def add_videos(body: Sammlung):
    return sammlungen.hinzufuegen(body.name, body.videos)


@app.post("/api/sammlungen/{name}/bilder")
async def add_images(name: str, bilder: list[UploadFile] = File(...)):
    dateien = [(b.filename or "Bild", await b.read()) for b in bilder]
    return await run_in_threadpool(sammlungen.bilder, name, dateien)


@app.delete("/api/sammlungen/{name}/videos/{vid}")
def remove_video(name: str, vid: str):
    sammlungen.entfernen(name, vid)
    return {"ok": True}


@app.delete("/api/sammlungen/{name}")
def remove_collection(name: str):
    sammlungen.loeschen(name)
    return {"ok": True}


@app.get("/api/thumbs")
def thumbs():
    return wf.list_thumbs()


def run(host: str = "127.0.0.1", port: int = 7860) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning")
