@echo off
setlocal
cd /d "%~dp0"
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONUTF8=1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto failed
if not exist artifacts_mnist28\manifest.json (
 echo Existing MNIST bundle missing. Complete OCR setup first.
 goto failed
)
if exist artifacts_language_v4\manifest.json (
 "%PY%" -c "from omnimind.research_v4 import load_bundle; a,r=load_bundle('artifacts_language_v4'); assert not r.get('smoke_only'); print('Language bundle verified')"
 if errorlevel 1 goto failed
) else (
 "%PY%" -m research.train_language_v4
 if errorlevel 1 goto failed
)
if exist artifacts_vision_v4\manifest.json (
 "%PY%" -c "from omnimind.research_v4 import load_bundle; a,r=load_bundle('artifacts_vision_v4'); assert not r.get('smoke_only'); print('Vision bundle verified')"
 if errorlevel 1 goto failed
) else (
 "%PY%" -m research.train_vision_v4
 if errorlevel 1 goto failed
)
"%PY%" -m pytest -q
if errorlevel 1 goto failed
echo Research setup complete. Run start_research.bat
exit /b 0
:failed
echo Research setup stopped. Existing OCR models and completed research bundles remain intact.
exit /b 1
