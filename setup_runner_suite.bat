@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Setup - HighRes Runner Suite Stage 6

echo =======================================================
echo   HighRes Runner Suite Stage 6 - Setup
echo =======================================================
echo.

if not exist "settings.json" (
    if exist "settings.example.json" (
        echo [0/7] Erstelle settings.json aus settings.example.json ...
        copy "settings.example.json" "settings.json" >nul
        echo        Bitte input_folder und output_folder in settings.json anpassen.
        echo.
    )
)

where python >nul 2>&1
if errorlevel 1 (
    echo [FEHLER] Python wurde nicht gefunden.
    echo Bitte Python 3.10 oder 3.11 installieren und danach erneut starten.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/7] Erzeuge lokale Python-Umgebung .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [FEHLER] Virtuelle Umgebung konnte nicht erstellt werden.
        echo.
        echo Meist ist kein echtes Python installiert - nur der Microsoft-Store-Platzhalter.
        echo   1. Echtes Python installieren:  winget install -e --id Python.Python.3.12
        echo      oder von https://www.python.org/downloads/ mit "Add python.exe to PATH".
        echo   2. Store-Aliase deaktivieren: Einstellungen, Apps, Erweiterte App-Einstellungen,
        echo      App-Ausfuehrungsaliase, dann python.exe und python3.exe ausschalten.
        echo   3. Neues Terminal oeffnen und setup_runner_suite.bat erneut starten.
        pause
        exit /b 1
    )
) else (
    echo [1/7] Lokale Python-Umgebung .venv ist vorhanden.
)

call ".venv\Scripts\activate.bat"

echo [2/7] Aktualisiere pip, setuptools und wheel ...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [FEHLER] pip konnte nicht aktualisiert werden.
    pause
    exit /b 1
)

echo [3/7] Installiere PyTorch ...
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo Keine NVIDIA-GPU erkannt. Installiere PyTorch CPU-Version.
    python -m pip install --upgrade torch torchvision torchaudio
) else (
    echo NVIDIA-GPU erkannt. Installiere PyTorch CUDA 12.8-Version - RTX 50xx braucht cu128.
    rem Eine CPU-Version mit hoeherer Nummer wuerde pip sonst behalten: vorher entfernen.
    python -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" >nul 2>&1
    if errorlevel 1 python -m pip uninstall -y torch torchvision torchaudio
    python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
)
if errorlevel 1 (
    echo [FEHLER] PyTorch-Installation fehlgeschlagen.
    pause
    exit /b 1
)

echo [4/7] Installiere Runner-Suite-Bibliotheken in der neuesten Version ...
rem Kein "--upgrade-strategy eager": das ersetzt PyTorch CUDA durch die neuere CPU-Version von PyPI.
python -m pip install --upgrade -r requirements.txt
if errorlevel 1 (
    echo [FEHLER] Installation aus requirements.txt fehlgeschlagen.
    pause
    exit /b 1
)

echo [5/7] Installiere oder aktualisiere ExifTool und ImageMagick ...
where winget >nul 2>&1
if errorlevel 1 (
    echo [WARNUNG] winget nicht gefunden. Bitte ExifTool und ImageMagick manuell installieren:
    echo           https://exiftool.org
    echo           https://imagemagick.org/script/download.php
) else (
    call :winget_ensure OliverBetz.ExifTool
    call :winget_ensure ImageMagick.ImageMagick
)

echo [6/7] Installiere KI-Upscaling (Real-ESRGAN/GFPGAN) und bereinige OpenCV ...
python install_enhancer_deps.py
if errorlevel 1 (
    echo [WARNUNG] Real-ESRGAN/GFPGAN konnten nicht installiert werden.
    echo           Die Suite laeuft trotzdem; run_enhancer.bat faellt dann auf FSRCNN/Lanczos zurueck.
)

echo [7/7] Pruefe CUDA und Bibliotheken ...
python check_cuda_environment.py
if errorlevel 1 (
    echo [FEHLER] CUDA-/Bibliothekspruefung fehlgeschlagen.
    pause
    exit /b 1
)

echo.
echo Installierte Versionen:
python -c "import importlib.metadata as m; print({p: m.version(p) for p in ['Pillow', 'piexif', 'opencv-contrib-python', 'ultralytics', 'torch']})"
where exiftool >nul 2>&1
if errorlevel 1 (
    echo ExifTool: nicht im PATH - nach der Installation ein NEUES Terminal oeffnen.
) else (
    for /f %%v in ('exiftool -ver') do echo ExifTool: %%v
)
where magick >nul 2>&1
if errorlevel 1 (
    echo ImageMagick: nicht im PATH - nach der Installation ein NEUES Terminal oeffnen.
) else (
    magick -version | findstr /b /c:"Version"
)

rem Kein Modell-Check noetig: yolov8*-pose.pt wird beim ersten Lauf automatisch
rem von ultralytics geladen (und .onnx bei Bedarf automatisch exportiert).

echo.
echo =======================================================
echo   SETUP FERTIG
echo =======================================================
echo Starte danach: run_elite_suite.bat
echo.
pause
exit /b 0

:winget_ensure
rem Aktualisiert das Paket, falls vorhanden; installiert es sonst. Fehler sind nicht fatal.
winget upgrade -e --id %~1 --silent --accept-package-agreements --accept-source-agreements >nul 2>&1
winget install -e --id %~1 --silent --accept-package-agreements --accept-source-agreements
exit /b 0
