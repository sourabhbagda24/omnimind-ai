@echo off
setlocal
cd /d "%~dp0"
if not defined OMNI_PORT set "OMNI_PORT=8000"
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONUTF8=1
if exist .venv\Scripts\python.exe goto setup
where py >nul 2>nul
if errorlevel 1 goto fallback
py -3.13 -m venv .venv
if not errorlevel 1 goto setup
py -3.12 -m venv .venv
if not errorlevel 1 goto setup
py -3.11 -m venv .venv
if not errorlevel 1 goto setup
:fallback
python -m venv .venv
if errorlevel 1 goto failed
:setup
.venv\Scripts\python.exe -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)"
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Open http://127.0.0.1:%OMNI_PORT% in your browser.
echo Press Ctrl+C to stop the server. No API key or CUDA needed.
.venv\Scripts\python.exe -m uvicorn omnimind.app:app --host 127.0.0.1 --port "%OMNI_PORT%" --limit-concurrency 24 --timeout-keep-alive 5
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup failed. Check the error above and ensure Python 3.11-3.13 is installed.
pause
exit /b 1
