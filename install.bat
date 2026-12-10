@echo off
chcp 65001 >nul
setlocal
title thumbify Installation

rem ===================================================================
rem  thumbify - Installation fuer Windows 10/11
rem  Installiert Git und uv (per winget), holt thumbify von GitHub, richtet
rem  Python mit PyTorch fuer deine Grafikkarte ein und laedt die KI-Modelle
rem  (ca. 60 GB). Diese eine Datei reicht, einfach doppelklicken.
rem  Erneut ausfuehren = Update.
rem ===================================================================

set "REPO=https://github.com/Nilson89/thumbify.git"
if not exist "%~dp0pyproject.toml" goto :holen

rem --- Laeuft im thumbify-Ordner --------------------------------------
cd /d "%~dp0"
rem Erst den neuesten Stand holen, dann die neue install.bat starten. Alles in einem Block:
rem Windows liest .bat-Dateien waehrend der Ausfuehrung von der Platte, und Git ersetzt diese hier.
if /i not "%~1"=="__weiter" if exist ".git" (
    call :refreshpath
    git pull --ff-only || echo  [WARNUNG] Update von GitHub nicht moeglich, es geht mit dem vorhandenen Stand weiter.
    call "%~f0" __weiter && exit /b 0 || exit /b 1
)
rem Paket-Cache neben thumbify statt im Benutzerprofil (C: ist oft voll; gleiche Platte erlaubt Hardlinks)
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%~dp0.cache\uv"
echo.
echo  =============================================
echo   thumbify Installation
echo  =============================================
echo.
echo  Benoetigt: Grafikkarte mit 32 GB Grafikspeicher, 32 GB RAM,
echo  etwa 80 GB freien Speicher und eine Internetverbindung.
echo  Ordner: %CD%
echo.
if /i not "%~2"=="__ohnepause" pause

where winget >nul 2>&1 || (echo  [FEHLER] winget fehlt. Installiere den "App-Installer" aus dem Microsoft Store. & goto :fail)
call :ensure git Git.Git "Git" || goto :fail
call :ensure uv astral-sh.uv "uv" || goto :fail
call :refreshpath
where git >nul 2>&1 || (echo  [FEHLER] Git ist installiert, aber noch nicht im PATH. Fenster schliessen und neu starten. & goto :fail)
where uv >nul 2>&1 || (echo  [FEHLER] uv ist installiert, aber noch nicht im PATH. Fenster schliessen und neu starten. & goto :fail)

rem --- Grafikkarte erkennen ------------------------------------------
call :gpukind
if "%TORCH%"=="none" (
    echo  [FEHLER] Keine passende Grafikkarte gefunden ^(AMD Radeon RX 7000/9000, Radeon PRO oder NVIDIA^).
    goto :fail
)
echo  Grafikkarte: %GPUNAME%
if not "%GPUGB%"=="0" if %GPUGB% LSS 30 echo  [WARNUNG] Die Karte hat nur %GPUGB% GB Grafikspeicher. thumbify braucht 32 GB, Training und Thumbnails werden scheitern oder sehr langsam.

rem --- Python-Umgebung ----------------------------------------------
echo.
echo  [1/3] Python-Umgebung einrichten ...
if not exist ".venv\Scripts\python.exe" uv venv --python 3.12 .venv || goto :fail
if "%TORCH%"=="rocm" (
    rem AMDs PyTorch mit ROCm fuer Windows, passend zur GPU-Familie
    uv pip install --python .venv\Scripts\python.exe --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-%GFX%]" torchvision || goto :fail
) else (
    uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision || goto :fail
)
uv pip install --python .venv\Scripts\python.exe -e . || goto :fail
rem pruefen, dass kein anderes Paket ein PyTorch ohne GPU-Unterstuetzung nachgezogen hat
set "ROCM_SDK_TARGET_FAMILY=custom"
.venv\Scripts\python.exe -c "import torch; print('  PyTorch', torch.__version__)"
.venv\Scripts\python.exe -m thumbify.geraet
rem Training einmal laden: findet fehlende oder unpassende Pakete jetzt statt erst beim ersten Training
.venv\Scripts\python.exe -c "import torchvision, musubi_tuner.hv_train_network; print('  Training bereit, torchvision', torchvision.__version__)" || (echo  [FEHLER] Das Trainingsmodul laesst sich nicht laden. & goto :fail)

rem --- Modelle ------------------------------------------------------
echo.
echo  [2/3] KI-Modelle laden (ca. 60 GB, je nach Leitung 30 bis 90 Minuten) ...
.venv\Scripts\python.exe -m thumbify.download || goto :fail

rem --- Startdatei ---------------------------------------------------
> "thumbify.cmd" echo @echo off
>> "thumbify.cmd" echo set "ROCM_SDK_TARGET_FAMILY=custom"
>> "thumbify.cmd" echo "%%~dp0.venv\Scripts\python.exe" -m thumbify %%*

echo.
echo  [3/3] Fertig. Starte thumbify mit Doppelklick auf thumbify.cmd in diesem Ordner:
echo  %CD%
echo  Die Oberflaeche oeffnet sich im Browser unter http://127.0.0.1:7860
echo.
pause
exit /b 0

rem ===================================================================
:holen
rem Einzeln heruntergeladen: thumbify erst von GitHub holen
echo.
echo  =============================================
echo   thumbify Installation
echo  =============================================
echo.
echo  Das Skript installiert Git und uv, holt thumbify von GitHub
echo  und laedt die KI-Modelle (ca. 60 GB).
echo.
rem Schon installiert? Dann dort aktualisieren, sonst das Laufwerk mit dem meisten Platz vorschlagen
set "TARGET=C:\thumbify"
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "$l=@(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Sort-Object FreeSpace -Descending); $v=$l | Where-Object { Test-Path ($_.DeviceID+'\thumbify\.git') } | Select-Object -First 1; if(-not $v){$v=$l[0]}; $v.DeviceID+'\thumbify'"`) do set "TARGET=%%D"
echo  Wohin soll thumbify? Es braucht etwa 80 GB Platz.
echo  Enter = %TARGET%
set /p "TARGET=  Ordner: "
set "TARGET=%TARGET:"=%"
echo.
where winget >nul 2>&1 || (echo  [FEHLER] winget fehlt. Installiere den "App-Installer" aus dem Microsoft Store. & goto :fail)
call :ensure git Git.Git "Git" || goto :fail
call :refreshpath
where git >nul 2>&1 || (echo  [FEHLER] Git ist installiert, aber noch nicht im PATH. Fenster schliessen und neu starten. & goto :fail)
if exist "%TARGET%\.git" (
    echo  thumbify ist schon da, hole Updates ...
    git -C "%TARGET%" pull --ff-only || goto :fail
) else (
    if exist "%TARGET%\" (
        echo  [FEHLER] "%TARGET%" gibt es schon, ist aber kein thumbify-Ordner. Bitte einen neuen Ordner angeben.
        goto :fail
    )
    git clone "%REPO%" "%TARGET%" || goto :fail
)
if not exist "%TARGET%\install.bat" (echo  [FEHLER] In "%TARGET%" fehlt die install.bat. & goto :fail)
call "%TARGET%\install.bat" __weiter __ohnepause && exit /b 0 || exit /b 1

:gpukind
rem Auswahl in tools\gpu-wahl.ps1 (ignoriert Prozessorgrafik, fragt bei mehreren passenden Karten nach)
set "TORCH=none" & set "GFX=" & set "GPUNAME=" & set "GPUGB=0"
set "GPUFILE=%TEMP%\thumbify-gpu.txt"
del "%GPUFILE%" >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\gpu-wahl.ps1" -Out "%GPUFILE%"
if not exist "%GPUFILE%" exit /b 0
for /f "usebackq tokens=1-4 delims=|" %%A in ("%GPUFILE%") do (set "TORCH=%%A" & set "GFX=%%B" & set "GPUNAME=%%C" & set "GPUGB=%%D")
del "%GPUFILE%" >nul 2>&1
if "%GFX%"=="-" set "GFX="
if "%GPUNAME%"=="-" set "GPUNAME="
exit /b 0

:ensure
where %1 >nul 2>&1 && exit /b 0
echo   - Installiere %~3 ...
winget install --id %2 -e --source winget --accept-package-agreements --accept-source-agreements --silent
exit /b 0

:refreshpath
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%P"
exit /b 0

:fail
echo.
echo  Installation abgebrochen. Die Meldung oben zeigt den Grund.
echo  install.bat kann einfach noch einmal gestartet werden.
pause
exit /b 1
