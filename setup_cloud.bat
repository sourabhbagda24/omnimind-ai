@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
if not exist .venv\Scripts\python.exe exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements-cloud-local.txt || exit /b 1
.venv\Scripts\python.exe -m omnimind.cloud_inference qwen --prepare || exit /b 1
.venv\Scripts\python.exe -m omnimind.cloud_inference vlm --prepare || exit /b 1
echo Cloud setup complete. Run start_cloud.bat
