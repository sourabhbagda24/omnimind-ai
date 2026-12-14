@echo off
setlocal
cd /d "%~dp0"
if not defined OMNI_PORT set "OMNI_PORT=8000"
if not defined OMNI_REPEAT_CACHE set "OMNI_REPEAT_CACHE=1"
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set HF_HUB_DISABLE_TELEMETRY=1
if not exist .venv\Scripts\python.exe exit /b 1
if not defined OMNI_ARTIFACT_DIR (
 if exist artifacts_cpu_v3\manifest.json set "OMNI_ARTIFACT_DIR=%CD%\artifacts_cpu_v3"
 if not defined OMNI_ARTIFACT_DIR if exist artifacts_cpu_v2\manifest.json set "OMNI_ARTIFACT_DIR=%CD%\artifacts_cpu_v2"
)
echo Open http://127.0.0.1:%OMNI_PORT%/real-world
.venv\Scripts\python.exe -m uvicorn omnimind.realworld_app:app --host 127.0.0.1 --port "%OMNI_PORT%" --limit-concurrency 12 --timeout-keep-alive 5
