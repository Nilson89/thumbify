# thumbify

Lokales Tool, das aus deinen Fotos ein eigenes KI-Bildmodell (Gesichts-LoRA) trainiert und damit YouTube-Thumbnails erzeugt. Alles läuft auf deinem PC, nichts geht in die Cloud.

Status: im Aufbau.

## Geplante Funktionen

- Fotos hochladen, die KI bewertet das Set und sagt, was fehlt (Schärfe, Gesichtsgröße, Vielfalt bei Kleidung, Hintergrund und Blickwinkel)
- Bildbeschreibungen automatisch per KI
- Training mit Fortschrittsanzeige und Zwischenständen, mehrere LoRAs unter eigenem Namen
- Thumbnail-Bereich mit Varianten, schnelle Vorschau und finale Qualität

## Voraussetzungen

Grafikkarte mit 32 GB Grafikspeicher (getestet: AMD Radeon AI PRO R9700). Modell: Qwen-Image-2512 (Apache 2.0).

## Installation (Windows 10/11)

`install.bat` doppelklicken. Das Skript installiert bei Bedarf Git und uv (per winget), richtet Python mit dem passenden PyTorch für deine Grafikkarte ein und lädt die Modelle (ca. 60 GB). Danach startest du thumbify mit `thumbify.cmd`, die Oberfläche öffnet sich unter http://127.0.0.1:7860. Ein erneuter Doppelklick auf `install.bat` aktualisiert.

Bei mehreren Grafikkarten nimmt das Skript die mit mindestens 30 GB Grafikspeicher (Prozessorgrafik zählt nicht). Ist das nicht eindeutig, fragt es nach. Mit `set THUMBIFY_GPU=gfx1201` (AMD) oder `set THUMBIFY_GPU=cuda` (NVIDIA) vor dem Start lässt sich die Wahl erzwingen.
