@echo off
setlocal
cd /d "%~dp0"
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set HF_HUB_DISABLE_TELEMETRY=1
if not exist .venv\Scripts\python.exe goto fail
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements-realworld.txt || goto fail
.venv\Scripts\python.exe -c "import torch, torchvision, transformers, peft, rapidocr, pypdf, pypdfium2, datasets, sklearn; from sentencepiece import sentencepiece_model_pb2; print('Dependencies import OK')" || goto fail
if not exist artifacts_realworld\wine\manifest.json (
 .venv\Scripts\python.exe -m research.realworld_train --task wine || goto fail
)
if not exist artifacts_realworld\news\manifest.json (
 .venv\Scripts\python.exe -m research.realworld_train --task news
 if errorlevel 1 echo WARNING: Topic dataset training incomplete. Retry separately when internet works.
)
.venv\Scripts\python.exe -m pytest tests/test_realworld.py -q || goto fail
echo Real-world setup complete. Run start_realworld.bat. Additional benchmark and GPU training are opt-in.
exit /b 0
:fail
echo Real-world setup stopped. Read the error above. Previous models were not overwritten.
exit /b 1
