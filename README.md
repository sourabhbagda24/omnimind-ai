# OmniMind AI

**Live demo:** https://omnimind-ai-1i6i.onrender.com
(free hosting, first request may take about a minute)

**Public demo:** lightweight CPU models only.
**Local version:** adds SQuAD, ChartQA, TextVQA, OCR and RAG.

**Verified:** GitHub Actions CI passing, 13/13 live HTTP smoke checks.

**Known limits:** low ChartQA accuracy and slow uncached responses on heavy models.




# OmniMind AI — CPU-first Visual Intelligence & Model Research Lab

A working, reproducible research portfolio project that connects **classical machine learning, computer vision, deep learning, custom transformer training, LoRA adaptation, reinforcement learning, knowledge distillation and INT8 model optimization** through a single live inference application.

**Release 1.0 scope:** single handwritten-digit recognition and synthetic two-bar chart reasoning. It is not a general multimodal assistant, a commercial AI service, or a claim of large-scale LLM training. No industrial automation. No external API key or GPU is needed to run the included trained models.

## Quick start — full workspace on Windows

Open this folder in VS Code. If the existing `.venv` is working, run `.\start_realworld.bat` in PowerShell and open <http://127.0.0.1:8000>. It includes the basic dashboard, OCR, CPU Research Lab, the experimental Cloud Lab and Real-world AI. Stop with Ctrl+C. The full server loads larger models on demand. It uses the bundled `artifacts_cpu_v3` vision bundle by default.

**Hinglish** — VS Code ke PowerShell mein `.\start_realworld.bat` chalao. Browser mein upar ka localhost URL kholo. Server band karne ke liye terminal mein Ctrl+C dabao.

For v5 model imports, streamed responses, Kaggle preparation and reproducible comparisons, see [the v5 engineering report](docs/V5_ENGINEERING.md). Container profiles are described in [Deployment](DEPLOYMENT.md).

| Launcher | Pages |
|---|---|
| `start_omnimind.bat` | Basic dashboard and API |
| `start_ocr.bat` | Basic + handwritten and digit OCR |
| `start_research.bat` | OCR + CPU Research Lab |
| `start_cloud.bat` | Research + experimental Qwen and SmolVLM adapter lab |
| `start_realworld.bat` | All pages, including document OCR and real-data classifiers |

The launchers default to port 8000. If another process owns that port, check with `netstat -ano -p tcp | Select-String ':8000\s'`. Set `$env:OMNI_PORT = '8001'` before launching to use <http://127.0.0.1:8001>. You can run one full server for all dashboards. The API docs are at `/docs` and `/real-world/docs`.

### Basic setup on a fresh Windows environment

1. Extract the ZIP. Open the `OmniMind_AI` folder (the one containing `start_omnimind.bat`) in VS Code.
2. Use Python 3.11–3.13. Python 3.13 is fine for the lightweight server; Python 3.11/3.12 is recommended for optional cloud training dependencies.
3. In the VS Code PowerShell terminal, run:

```powershell
.\start_omnimind.bat
```

4. Open **http://127.0.0.1:8000**. First setup downloads runtime packages from PyPI. Keep the terminal open. Stop with Ctrl+C.

The ZIP contains actual trained numeric checkpoints and experiment reports. It does not download a large model at startup and does not retrain automatically. The inference runtime intentionally avoids PyTorch, sklearn and CUDA.

Manual alternative:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m uvicorn omnimind.app:app --host 127.0.0.1 --port 8000 --limit-concurrency 24
```

## What to try in the browser

- **Overview:** measured held-out metrics, architecture and process telemetry.
- **Vision Playground:** select a real held-out digit example, run a model, compare all six serving models, see probabilities and a pixel-occlusion attribution map. Draw or upload a single digit to explore domain shift. External input accuracy is not guaranteed.
- **Multimodal Reasoning:** generate an exact synthetic chart with two bars (0–19), analyze its pixels, compare base and LoRA-adapted transformer outputs, and inspect independently verified numerical facts. The model is deliberately allowed to be wrong; verified calculations are separately displayed. Only this exact chart format is supported; arbitrary charts, PDFs, and video are not supported.
- **Benchmark Arena:** held-out accuracy, macro F1, log loss, latency, confusion matrices, JSON evidence export.
- **Training & Fine-Tuning:** actual loss curves and before/after exact-match results; cloud recipes clearly marked not run.
- **Optimization & RL:** actual FP32/INT8 comparison, distillation control experiment, DQN rewards and routing-policy comparison.
- **Model Registry:** numeric checkpoint checksums and reproducibility commands.
- **REST API:** interactive documentation at `/docs`; `/openapi.json` provides its schema.

## System design

```mermaid
flowchart TD
  A[Image / synthetic chart / numerical input] --> B[Bounded decoding and visual preprocessing]
  B --> C[Logistic regression / RBF SVM / CNN]
  B --> D[INT8 distilled student]
  D --> E[Learned DQN router]
  E --> C
  B --> F[Exact-template chart value extraction]
  F --> G[Deterministic verified facts]
  G --> H[Base and LoRA-adapted tiny Transformer]
  C --> I[Predictions, scores and occlusion maps]
  H --> J[Generated output and exact verification]
  I --> K[FastAPI dashboard]
  J --> K
  L[Offline training / evidence / numeric checkpoints] --> K
```

This is intentionally one lightweight read-only serving process. Adding Kafka, Kubernetes, Celery or many heavyweight ML services would make the demo harder to run on an 8 GB laptop without providing a measured benefit. The frontend uses plain HTML/CSS/JavaScript, not React, to avoid a second package installation and build process. Separate optional GPU environments handle larger pretrained models.

## Historical results (original bundled CPU experiment)

Digits: scikit-learn's 1,797-record UCI optical recognition dataset, stratified 1,078 train / 359 validation / 360 held-out test records. Training and validation used for fitting, selection, calibration and routing; the test records are separate. The benchmark is exploratory, not an independently blinded production assessment.

| Model | Held-out accuracy |
|---|---:|
| Logistic regression | 95.56% |
| RBF SVM (one-vs-rest) | 98.06% |
| Random forest (comparison only) | 96.11% |
| CNN teacher | 98.06% |
| Undistilled student control | 97.78% |
| Distilled student FP32 | 96.94% |
| Distilled student INT8 | 96.94% |
| Learned DQN router | 98.06% |
| Simple threshold router | 98.33% |

- INT8 numeric parameters: 7,240 → 2,048 bytes (**3.54x compression**, no observed accuracy change in this test). This is parameter storage, not total model file size, RAM, or guaranteed speed improvement. The quantized arithmetic is implemented in NumPy, not a specialized inference kernel.
- Distillation did **not** beat the undistilled control. That negative result is retained.
- DQN accuracy did **not** beat the threshold baseline, but its measured mean reward was 0.9226 vs 0.9180, at mean normalized cost 0.0385 vs 0.0487. These costs are explicitly simulated, not billing or measured latency.
- Tiny Transformer: 43,731 base parameters, 10,008 trainable low-rank adapter parameters, rank 8. Actual from-scratch training and frozen-base LoRA. On 80 pair-disjoint synthetic test examples, structured report exact-match rose from 0% to **48.75%**. Sum exact-match is only 2.5% after adaptation. This is a deliberately small model and a task-format adaptation experiment, **not** evidence of general LLM reasoning. Deterministic arithmetic is the authoritative result. See `docs/pair_only_ablation.json` for the failed initial pair-only report experiment (archived metrics, initial weights not included).

All numerical evidence is in `artifacts/vision_report.json` and `artifacts/language_report.json`. Full confusion matrices, exact-match examples, training histories, measured latency and parameter statistics are included. Results will differ across environments. No metric is an aspirational target presented as achieved.

## Technology actually used

Python, NumPy, SciPy, scikit-learn, PyTorch, Pillow, FastAPI, Pydantic, Uvicorn, HTML/CSS/JavaScript, Pytest and HTTPX. Algorithms: logistic regression, RBF SVM, random forest, CNN, MLP, temperature scaling, KL-based knowledge distillation, dynamic INT8 quantization, DQN with replay and target network, causal self-attention, custom Transformer, low-rank adaptation, pixel occlusion attribution. Serving weights use NPZ without pickle. Docker/Compose, Render and GitHub Actions configuration included; remote CI and container build are not verified in the creation environment.

Optional research tooling: Hugging Face Transformers, PEFT, Accelerate, BitsAndBytes (QLoRA), ONNX Runtime, MLflow. These are opt-in experiments, not dependencies required to run the live CPU application. Real pretrained-model fine-tuning is **pending GPU execution**.

## Reproduce tests and model training

Open a second terminal if the app is running:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt 'pypdf>=5,<7' 'pypdfium2>=4.30,<6'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/smoke_test.py http://127.0.0.1:8000
```

For real Chrome interaction tests, install Playwright into the environment and set `CHROMIUM_PATH` to your installed Chrome or Chromium executable. With the full server running, use `.\.venv\Scripts\python.exe -m scripts.browser_check --output release_evidence/browser_check`. The script saves screenshots, HTTP statuses and the test result. Run `.\.venv\Scripts\python.exe -m scripts.validate_local --output release_evidence/local_models.json` for held-out UCI and MNIST checks plus live API predictions. Add `--heavy` to exercise RapidOCR with a generated printed image if its models are local.

Train Wine and News from local datasets using `.\.venv\Scripts\python.exe -m research.realworld_train --offline --output release_evidence/classifier_experiment`. News needs the cached 20 Newsgroups dataset. For new UCI vision runs, `research.train_vision --cv-folds 3 --output <experiment_directory>` adds train-only stratified Random Forest cross-validation. New vision exports include Random Forest serving weights. To serve one, add a complete language experiment and run the manifest script for that directory. Older bundles keep the Random Forest comparison row and their six existing serving models.

Retrain only when you choose (requires PyTorch and scikit-learn; stop the serving process first; use a separate experiment environment if desired):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
$experiment = 'release_evidence/reproduced_cpu'
.\.venv\Scripts\python.exe -m research.train_vision --epochs 40 --router-episodes 3000 --output $experiment
.\.venv\Scripts\python.exe -m research.train_language --base-epochs 60 --lora-epochs 45 --output $experiment
.\.venv\Scripts\python.exe scripts/manifest.py --artifacts $experiment
.\.venv\Scripts\python.exe -m pytest -q
```

Do not update just one file in `artifacts` while serving. The tests validate the supplied split and metrics; alternate seeds intentionally require revisiting split-specific expectations. Training on another platform may vary slightly. Use `--output <experiment_directory>` to preserve the shipped evidence; run both trainers with the same output directory and regenerate the manifest using `--artifacts <experiment_directory>`. Set `OMNI_ARTIFACT_DIR` to an **absolute** path for a complete new experiment if you want to serve it.

## Real LLM / VLM fine-tuning on Kaggle or Colab (not yet executed)

See `docs/CLOUD_TRAINING.md` and `notebooks/Cloud_Training.ipynb`. These scripts train real adapters, compare base and adapted models on a held-out synthetic number/chart dataset, and save evaluation JSON plus actual adapter weights. This requires CUDA, network access, model downloads, compatible dependencies and available free GPU quotas. The ZIP does not contain pretrained external model weights or completed cloud runs. No DPO, PPO, GRPO, general multimodal video understanding, general detection or production model registry is claimed as implemented. The demonstrated RL algorithm is DQN, not PPO.

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md). Public inference is a read-only portfolio demo. No arbitrary model uploads, web-triggered training, arbitrary URLs, secrets, or agent execution. Hosting still needs HTTPS, throttling and appropriate resource controls. CPU latency is not representative of Render performance. No public deployment is claimed.

## Repo structure

```text
omnimind/          CPU serving, numerical inference, CV, tiny Transformer, dashboard
research/          offline real training, GPU recipes, optional ONNX/MLflow scripts
artifacts/         trained weights, held-out data, SHA256 manifest, actual metrics
notebooks/         cloud training starter notebook
scripts/           smoke tests, browser verification, artifact manifest
release_evidence/  actual local verification and environment information
tests/            automated tests
docs/             model card, dataset scope, experiments and cloud instructions
```

## Evidence, ownership and licensing

Read [docs/MODEL_CARD.md](docs/MODEL_CARD.md) before using predictions. The UCI Optical Recognition of Handwritten Digits dataset is credited to E. Alpaydin and C. Kaynak (UCI Machine Learning Repository; https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). scikit-learn provides the loaded 1,797-image test subset as `load_digits`; our own split is independent of the original UCI train/test convention. Synthetic charts and text tasks are explicitly generated. Verify all upstream model/dataset licenses before redistribution or commercial use. The included trained weights are experimental portfolio artifacts; no claim of third-party endorsement. Add your own author details and choose a source-code license before public publication.
