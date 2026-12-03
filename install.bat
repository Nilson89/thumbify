@echo off
chcp 65001 >nul
setlocal
title thumbify Installation

rem ===================================================================
rem  thumbify - Installation fuer Windows 10/11
rem  Installiert Git und uv (per winget), richtet Python mit PyTorch fuer
rem  deine Grafikkarte ein und laedt die KI-Modelle (ca. 60 GB).
rem  Einfach doppelklicken. Erneut ausfuehren = Update.
rem ===================================================================

cd /d "%~dp0"
echo.
echo  =============================================
echo   thumbify Installation
echo  =============================================
echo.
echo  Benoetigt: Grafikkarte mit 32 GB Grafikspeicher, 32 GB RAM,
echo  etwa 80 GB freien Speicher und eine Internetverbindung.
echo.
pause

where winget >nul 2>&1 || (echo  [FEHLER] winget fehlt. Installiere den "App-Installer" aus dem Microsoft Store. & goto :fail)
call :ensure uv astral-sh.uv "uv" || goto :fail
call :refreshpath
where uv >nul 2>&1 || (echo  [FEHLER] uv ist installiert, aber noch nicht im PATH. Fenster schliessen und neu starten. & goto :fail)

rem --- Grafikkarte erkennen ------------------------------------------
call :gpukind
if "%TORCH%"=="none" (
    echo  [FEHLER] Keine passende Grafikkarte gefunden ^(AMD Radeon RX 7000/9000, Radeon PRO oder NVIDIA^).
    goto :fail
)
echo  Grafikkarte: %GPUNAME%

rem --- Python-Umgebung ----------------------------------------------
echo.
echo  [1/3] Python-Umgebung einrichten ...
if not exist ".venv\Scripts\python.exe" uv venv --python 3.12 .venv || goto :fail
if "%TORCH%"=="rocm" (
    rem AMDs PyTorch mit ROCm fuer Windows, passend zur GPU-Familie
    uv pip install --python .venv\Scripts\python.exe --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-%GFX%]" || goto :fail
) else (
    uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision || goto :fail
)
uv pip install --python .venv\Scripts\python.exe -e . || goto :fail

rem --- Modelle ------------------------------------------------------
echo.
echo  [2/3] KI-Modelle laden (ca. 60 GB, je nach Leitung 30 bis 90 Minuten) ...
.venv\Scripts\python.exe -m thumbify.download || goto :fail

rem --- Startdatei ---------------------------------------------------
> "thumbify.cmd" echo @echo off
>> "thumbify.cmd" echo set "ROCM_SDK_TARGET_FAMILY=custom"
>> "thumbify.cmd" echo "%%~dp0.venv\Scripts\python.exe" -m thumbify %%*

echo.
echo  [3/3] Fertig. Starte thumbify mit Doppelklick auf thumbify.cmd
echo  Die Oberflaeche oeffnet sich im Browser unter http://127.0.0.1:7860
echo.
pause
exit /b 0

:gpukind
set "TORCH=none" & set "GFX=" & set "GPUNAME="
where nvidia-smi >nul 2>&1 && (
    set "TORCH=cuda"
    for /f "usebackq delims=" %%G in (`nvidia-smi --query-gpu=name --format=csv^,noheader`) do set "GPUNAME=%%G"
    exit /b 0
)
for /f "usebackq tokens=1,* delims=|" %%A in (`powershell -NoProfile -Command "$n=(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon' } | Select-Object -First 1).Name; $g=switch -regex ($n) { 'R9700|RX 907' {'gfx1201'} 'RX 906' {'gfx1200'} 'RX 79|W79|W78' {'gfx1100'} 'RX 78|RX 77|W77' {'gfx1101'} default {''} }; \"$g|$n\""`) do (set "GFX=%%A" & set "GPUNAME=%%B")
if defined GFX set "TORCH=rocm"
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
pause
exit /b 1
