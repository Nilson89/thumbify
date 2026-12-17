#!/usr/bin/env bash
# thumbify - Installation unter Linux (Gegenstück zu install.bat).
# Richtet Python 3.12 mit dem passenden PyTorch für die Grafikkarte ein, installiert thumbify und lädt die
# Modelle (ca. 60 GB). Zum Aktualisieren noch einmal starten: Jeder Schritt überspringt, was schon da ist.
#
# In einer Zeile, von überall (holt thumbify nach ~/thumbify):
#   curl -fsSL https://raw.githubusercontent.com/Nilson89/thumbify/main/install.sh | bash
# Oder in einem vorhandenen Ordner:
#   ./install.sh                 installieren oder aktualisieren
#   ./install.sh --dienst        thumbify zusätzlich mit der Anmeldung starten (systemd, startet nach Absturz neu)
#
#   THUMBIFY_GPU=cuda|rocm       PyTorch-Variante erzwingen (sonst erkannt)
#   THUMBIFY_DATA=/grosse/platte Datenordner (Fotos, Modelle, LoRAs), sonst ./data
#   THUMBIFY_SKIP_DOWNLOAD=1     Modelle jetzt nicht laden (später: .venv/bin/python -m thumbify.download)
#   THUMBIFY_DIR=~/thumbify      Zielordner der Ein-Zeilen-Installation
#   THUMBIFY_REPO=<git-url>      Quelle der Ein-Zeilen-Installation
#   THUMBIFY_ROCM_INDEX=<url>    Paketquelle für PyTorch mit ROCm (AMD)
set -euo pipefail

say() { printf '  %s\n' "$*"; }
fail() { printf '  [FEHLER] %s\n' "$*" >&2; exit 1; }

service=0
cont=0
for arg in "$@"; do
    case "$arg" in
        --dienst|--service) service=1 ;;
        __weiter) cont=1 ;;
        *) fail "Unbekannte Option: $arg" ;;
    esac
done
args=()
[ "$service" = 1 ] && args+=(--dienst)

command -v git >/dev/null || fail "git fehlt. Installieren, z. B. 'sudo pacman -S git' oder 'sudo apt install git'."
command -v curl >/dev/null || fail "curl fehlt. Installieren, z. B. 'sudo pacman -S curl' oder 'sudo apt install curl'."

# --- per curl gestartet: erst holen, dann den Installer aus dem Ordner starten ---
self="${BASH_SOURCE[0]:-}"
if [ -z "$self" ] || [ ! -f "$(dirname "$self")/pyproject.toml" ]; then
    dir="${THUMBIFY_DIR:-$HOME/thumbify}"
    repo="${THUMBIFY_REPO:-https://github.com/Nilson89/thumbify.git}"
    if [ -d "$dir/.git" ]; then
        say "thumbify liegt schon in $dir, wird aktualisiert"
    else
        [ ! -e "$dir" ] || fail "$dir gibt es schon und ist kein thumbify-Ordner. THUMBIFY_DIR setzen."
        rm -rf "$dir.new"  # Rest eines abgebrochenen Klons
        git clone --depth 1 "$repo" "$dir.new"
        mv "$dir.new" "$dir"
    fi
    exec bash "$dir/install.sh" "${args[@]}"
fi

cd "$(dirname "$(readlink -f "$self")")"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    say "uv fehlt, wird nach ~/.local/bin installiert"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [ -d .git ] && [ "$cont" = 0 ]; then
    git pull --ff-only || say "[WARNUNG] Update nicht möglich, es geht mit dem vorhandenen Stand weiter."
    # Neu starten, damit der Rest aus der gerade geholten Fassung läuft. Mit vollem Pfad und über bash:
    # Der Aufruf kann relativ gewesen sein (bash thumbify/install.sh), und die Datei muss nicht ausführbar sein.
    exec bash "$PWD/install.sh" "${args[@]}" __weiter
fi

# Paket-Cache neben thumbify (gleiche Platte erlaubt Hardlinks in die .venv)
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"

# --- Grafikkarte(n) -------------------------------------------------
kind="${THUMBIFY_GPU:-}"
if [ -z "$kind" ]; then
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
        kind=cuda
    elif ls /sys/class/drm/card*/device/mem_info_vram_total >/dev/null 2>&1; then
        kind=rocm
    else
        fail "Keine NVIDIA- oder AMD-Grafikkarte gefunden (Treiber geladen? 'nvidia-smi' bzw. amdgpu)."
    fi
fi
gb=0
if [ "$kind" = cuda ]; then
    while IFS=, read -r i name mem; do
        m=$(( (${mem//[^0-9]/} + 512) / 1024 ))
        say "Grafikkarte $i:${name} (${m} GB)"
        if [ "$m" -gt "$gb" ]; then gb=$m; fi
    done < <(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits)
    say "PyTorch CUDA 12.8"
    index="https://download.pytorch.org/whl/cu128"
elif [ "$kind" = rocm ]; then
    for f in /sys/class/drm/card*/device/mem_info_vram_total; do
        [ -r "$f" ] || continue
        m=$(( $(cat "$f") / 1073741824 ))
        if [ "$m" -ge 4 ]; then say "Grafikkarte: AMD (${m} GB)"; fi
        if [ "$m" -gt "$gb" ]; then gb=$m; fi
    done
    say "PyTorch ROCm"
    say "[HINWEIS] AMD unter Linux ist ungetestet (getestet: NVIDIA). Klappt es nicht, bitte ein Issue mit der Ausgabe."
    index="${THUMBIFY_ROCM_INDEX:-https://download.pytorch.org/whl/rocm6.4}"
else
    fail "THUMBIFY_GPU=$kind ist unbekannt (erlaubt: cuda, rocm)."
fi
if [ "$gb" -lt 30 ]; then
    say "[WARNUNG] Nur ${gb} GB Grafikspeicher. thumbify braucht 32 GB, Training und Thumbnails werden scheitern oder sehr langsam."
fi

# --- Python ---------------------------------------------------------
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url "$index" torch torchvision
uv pip install --python .venv/bin/python -e .
# prüfen, dass kein anderes Paket ein PyTorch ohne GPU-Unterstützung nachgezogen hat
.venv/bin/python -c "import torch; print('  PyTorch', torch.__version__, 'GPU:', torch.cuda.is_available())"
.venv/bin/python -m thumbify.geraet || fail "Keine passende Grafikkarte."
# Training einmal laden: findet fehlende oder unpassende Pakete jetzt statt erst beim ersten Training
.venv/bin/python -c "import torchvision, musubi_tuner.hv_train_network; print('  Training bereit, torchvision', torchvision.__version__)" \
    || fail "Das Trainingsmodul lässt sich nicht laden."

# --- Modelle --------------------------------------------------------
if [ "${THUMBIFY_SKIP_DOWNLOAD:-0}" != 1 ]; then
    .venv/bin/python -m thumbify.download
fi

# --- Startdatei (erst als .new, dann verschoben: ein Abbruch hinterlässt nie eine halbe Datei) ---
cat > thumbify.sh.new <<'EOF'
#!/usr/bin/env bash
# Start: ./thumbify.sh   (ohne Browser: --kein-browser)
cd "$(dirname "$(readlink -f "$0")")"
exec .venv/bin/python -m thumbify "$@"
EOF
chmod +x thumbify.sh.new
mv -f thumbify.sh.new thumbify.sh

# --- auf Wunsch: mit der Anmeldung starten, nach einem Absturz neu starten ---
if [ "$service" = 1 ]; then
    command -v systemctl >/dev/null || fail "--dienst braucht systemd."
    unit="$HOME/.config/systemd/user/thumbify.service"
    mkdir -p "$(dirname "$unit")"
    # systemd liest % als Platzhalter und trennt ExecStart an Leerzeichen: % verdoppeln, Pfade in Anführungszeichen
    here="${PWD//%/%%}"
    data="${THUMBIFY_DATA:-$PWD/data}"
    data="${data//%/%%}"
    cat > "$unit.new" <<EOF
[Unit]
Description=thumbify (http://127.0.0.1:7860)

[Service]
WorkingDirectory=$here
Environment="THUMBIFY_DATA=$data"
ExecStart="$here/thumbify.sh" --kein-browser
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
EOF
    mv -f "$unit.new" "$unit"
    systemctl --user daemon-reload
    systemctl --user enable thumbify.service
    systemctl --user restart thumbify.service
    say "Dienst läuft: http://127.0.0.1:7860  (Status: systemctl --user status thumbify)"
fi
say "Fertig. Start: ./thumbify.sh   (ohne Browser: --kein-browser)"
