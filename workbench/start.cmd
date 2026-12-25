@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if not defined SPAANNO_PYTHON set "SPAANNO_PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "SPAANNO_PYTHON=%~dp0.venv\Scripts\python.exe"
"%SPAANNO_PYTHON%" -B -c "import sys,importlib.util as u;sys.exit(0 if sys.version_info>=(3,11) and all(u.find_spec(k) for k in ['numpy','scipy','sklearn','torch','h5py','pandas','anndata','scanpy']) else 1)"
if errorlevel 1 (
    echo Please install Python 3.12 and dependencies first.
    echo py -3.12 -m venv .venv
    echo .venv\Scripts\python.exe -m pip install .
    pause
    exit /b 1
)
"%SPAANNO_PYTHON%" -B "%~dp0server.py" %*
if errorlevel 1 pause
