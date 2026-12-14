@echo off
setlocal
cd /d "%~dp0"
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set PYTHONUTF8=1
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (
  echo Run start_omnimind.bat first to create the existing virtual environment.
  exit /b 1
)
"%PY%" -c "import torch; from packaging.version import Version; assert Version(torch.__version__.split('+')[0]) >= Version('2.6')" >nul 2>nul
if errorlevel 1 (
  "%PY%" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 goto failed
)
"%PY%" -m pip install -r requirements-train.txt -r requirements-dev.txt
if errorlevel 1 goto failed
if exist artifacts_mnist28\manifest.json (
  "%PY%" -c "from omnimind.vision28 import load_bundle; load_bundle('artifacts_mnist28'); print('Existing MNIST models verified')"
  if errorlevel 1 goto failed
) else (
  "%PY%" -m research.train_mnist
  if errorlevel 1 goto failed
)
if exist artifacts_sequence\manifest.json (
  "%PY%" -c "from omnimind.sequence_ocr import load_bundle; m,r=load_bundle('artifacts_sequence'); assert not r.get('smoke_only'); print('Existing sequence models verified')"
  if errorlevel 1 goto failed
) else (
  "%PY%" -m research.train_sequence
  if errorlevel 1 goto failed
)
if /I "%~1"=="all" (
  "%PY%" -m pip install -r requirements-ocr.txt
  if errorlevel 1 goto failed
  "%PY%" -m omnimind.text_ocr
  if errorlevel 1 goto failed
  if not exist artifacts_optimization\report.json (
    "%PY%" -m research.benchmark_cpu
    if errorlevel 1 goto failed
  )
)
"%PY%" -m pytest -q
if errorlevel 1 goto failed
echo Setup complete. Run start_ocr.bat to open the integrated workspace.
exit /b 0
:failed
echo Setup failed. See the error above. Completed bundles remain intact; rerun after fixing the error.
exit /b 1
