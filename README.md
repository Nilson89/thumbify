# thumbify

Lokales Tool, das aus deinen Fotos ein eigenes KI-Bildmodell (Gesichts-LoRA) trainiert und damit YouTube-Thumbnails erzeugt. Training und Bilderzeugung laufen komplett auf deinem PC, deine Fotos gehen nicht in die Cloud.

> 🇬🇧 Train a face LoRA from your own photos and generate YouTube thumbnails locally on a 32 GB GPU. The interface is German for now.

**[install.bat herunterladen](https://github.com/Nilson89/thumbify/releases/latest/download/install.bat)** (Windows 10/11) · [Installation unter Linux](#installation-linux)

Status: im Aufbau (Beta).

## Funktionen

- Fotos hochladen, die KI bewertet das Set und sagt, was fehlt (Schärfe, Gesichtsgröße, Vielfalt bei Kleidung, Hintergrund und Blickwinkel)
- Bildbeschreibungen automatisch per KI
- Training mit Fortschrittsanzeige und Zwischenständen, mehrere LoRAs unter eigenem Namen
- Thumbnail-Bereich mit Varianten, schnelle Vorschau und finale Qualität
- Text-Editor: Textebenen mit deinen installierten Schriften, Rand und Box
- Thumbnail-Check: zeigt typische Muster guter Thumbnails und schlägt Verbesserungen vor
- Startseiten-Ansicht: dein Thumbnail zwischen anderen Videos, am PC, in der Vorschlagsliste und am Handy

## Voraussetzungen

Grafikkarte mit 32 GB Grafikspeicher (getestet: AMD Radeon AI PRO R9700), 32 GB RAM und etwa 80 GB freier Speicher. Modell: Qwen-Image-2512 (Apache 2.0).

## Installation (Windows 10/11)

[install.bat](https://github.com/Nilson89/thumbify/releases/latest/download/install.bat) herunterladen und doppelklicken, mehr brauchst du nicht. Das Skript fragt nach dem Zielordner, installiert bei Bedarf Git und uv (per winget), holt thumbify von GitHub, richtet Python mit dem passenden PyTorch für deine Grafikkarte ein und lädt die Modelle (ca. 60 GB). Warnt Windows vor der heruntergeladenen Datei, kannst du sie vorher im Editor ansehen: Es ist ein lesbares Skript.

Danach startest du thumbify mit `thumbify.cmd` im Zielordner, die Oberfläche öffnet sich unter http://127.0.0.1:7860. **Update:** `install.bat` noch einmal starten. Deine Fotos, LoRAs und Thumbnails im Ordner `data` bleiben erhalten.

Bei mehreren Grafikkarten nimmt das Skript die mit mindestens 30 GB Grafikspeicher (Prozessorgrafik zählt nicht). Ist das nicht eindeutig, fragt es nach. Mit `set THUMBIFY_GPU=gfx1201` (AMD) oder `set THUMBIFY_GPU=cuda` (NVIDIA) vor dem Start lässt sich die Wahl erzwingen.

## Installation (Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/Nilson89/thumbify/main/install.sh | bash
```

Das Skript holt thumbify nach `~/thumbify`, installiert bei Bedarf uv, richtet Python mit dem passenden PyTorch für deine Grafikkarte ein und lädt die Modelle (ca. 60 GB). Du brauchst `git`, `curl` und den Treiber deiner Grafikkarte. Wer das Skript vorher lesen möchte, klont das Repository und startet `./install.sh` im Ordner.

Danach startest du thumbify mit `~/thumbify/thumbify.sh`, die Oberfläche öffnet sich unter http://127.0.0.1:7860. **Update:** `./install.sh` noch einmal starten. Mit `./install.sh --dienst` startet thumbify zusätzlich bei jeder Anmeldung von selbst (systemd) und nach einem Absturz neu.

| Variable | Wirkung |
|---|---|
| `THUMBIFY_DIR` | Zielordner, sonst `~/thumbify` |
| `THUMBIFY_DATA` | Ordner für Fotos, Modelle und LoRAs, sonst `data` im Zielordner |
| `THUMBIFY_GPU` | `cuda` (NVIDIA) oder `rocm` (AMD) erzwingen |
| `THUMBIFY_SKIP_DOWNLOAD=1` | Modelle jetzt nicht laden |

Getestet ist Linux mit einer NVIDIA RTX 5090 (CachyOS, Treiber 620). AMD unter Linux ist vorbereitet, aber ungetestet.

## Text auf dem Thumbnail

Der Knopf „Text“ an jedem Bild öffnet den Text-Editor. Du kannst mehrere Textebenen anlegen und mit der Maus verschieben. Pro Ebene wählst du Schriftart (alle auf dem PC installierten Schriften), Schnitt, Größe, Farbe, Ausrichtung, Zeilenabstand und Drehung, dazu einen Rand um die Schrift und eine Box dahinter. Eine Mini-Ansicht zeigt, ob der Text auch klein lesbar bleibt.

Gespeichert wird eine Kopie, das Bild ohne Text bleibt erhalten. Der Text bleibt bearbeitbar, und mit „Als neue Variante speichern“ legst du mehrere Fassungen für einen A/B-Test an.

## Thumbnail-Check

Jedes erzeugte Bild wird automatisch geprüft (ohne Grafikkarte, Bruchteile einer Sekunde). Du kannst auch eigene, fertige Thumbnails hochladen. Der Check misst Muster, die viele erfolgreiche Thumbnails gemeinsam haben:

- Gesicht gut erkennbar (auch in einer Mini-Ansicht) und nur ein klarer Blickfang
- Gesicht scharf und hell genug, auf Wunsch: Ähnlichkeit zu deinen Trainingsfotos
- Motiv hebt sich vom Hintergrund ab, kräftiger Kontrast und kräftige Farben
- nicht zu dunkel für den Dark Mode und nicht zu hell für den Light Mode
- ruhiger Hintergrund und Platz für Text
- kein Gesicht unten rechts, wo YouTube die Videolänge einblendet
- Text (bei fertigen Thumbnails): groß genug, nicht zu viel, nicht unter der Videolänge und nicht über dem Gesicht
- keine KI-Schrift im Bild (bei erzeugten Rohbildern)

Zu jedem Hinweis gibt es einen Vorschlag, oft als englischen Prompt-Baustein, den du mit einem Klick in deine Idee übernimmst.

KI-Rohbilder sind meist dunkler, flacher und weicher als fertig bearbeitete Thumbnails. Der Knopf „Aufhellen und schärfen“ legt deshalb eine nachbearbeitete Kopie neben das Bild (Tonwerte spreizen, aufhellen, Farben etwas kräftiger, leicht nachschärfen). Das Original bleibt unverändert. Text setzt du danach direkt in thumbify, Pfeile und Zuschnitt wie gewohnt in deinem Bildprogramm.

**Wichtig:** Es gibt kein Richtig oder Falsch. Die Muster funktionieren in vielen Nischen, aber nicht in allen (ein Tutorial mit Screenshot kann ohne Gesicht besser laufen). Der Check gibt deshalb keine Note, sondern zeigt, welche Muster ein Bild erfüllt. Was bei deinem Publikum funktioniert, zeigt am Ende nur ein Test, zum Beispiel der A/B-Test in YouTube Studio („Test & Compare“). Ob Gesichtsausdruck und Aussage zum Video passen, kann der Check nicht messen.

## Startseiten-Ansicht

Im Thumbnail-Check öffnet „Auf der Startseite ansehen“ eine nachgebaute Videoseite mit deinem Thumbnail an zufälliger Stelle. Mit den Pfeiltasten wechselst du zwischen deinen Fassungen, „Neu mischen“ setzt es an einen anderen Platz.

Vergleichsvideos holst du per Zwischenablage: auf YouTube (Startseite oder Suche) Strg + A und Strg + C, in thumbify unter „Vergleichsvideos …“ Strg + V. thumbify liest daraus nur die Video-Links und lädt öffentliche Thumbnails und Titel von YouTube. Deine Anmeldung und dein eigenes Thumbnail werden nicht übertragen. Ganz ohne Internet geht es mit eigenen Bildern. Die geladenen Thumbnails gehören den jeweiligen Kanälen und sind nur für deinen Vergleich gedacht.

## Bitte beachten

- Trainiere nur mit eigenen Fotos oder mit Fotos von Personen, die zugestimmt haben.
- thumbify steht unter der MIT-Lizenz. Die Modelle haben eigene Lizenzen: Qwen-Image-2512, Qwen2.5-VL-7B, Lightning, SFace und PP-OCRv3 Apache 2.0, YuNet MIT.
- thumbify ist ein unabhängiges Projekt und steht in keiner Verbindung zu YouTube.
