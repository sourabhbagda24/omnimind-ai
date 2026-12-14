# OmniMind AI local verification

Windows 11, Python 3.13.17, CPU PyTorch, December 11, 2026. The full launcher served `http://127.0.0.1:8000` on loopback. The last restart returned a healthy response in about 1.31 seconds after the probe began. Existing model, data and checkpoint files were preserved. New weights and measurements are under the [verification evidence](../release_evidence/verification_20261211_140917_861/).

## Start and test

Run `.\start_realworld.bat` in the workspace PowerShell terminal. Open `http://127.0.0.1:8000` for the dashboard or `/ocr` and `/real-world` for those workspaces. Stop a terminal-launched server with Ctrl+C. Set `$env:OMNI_PORT = '8001'` to use a second port when 8000 is occupied. The launcher uses the existing `.venv` without activating it.

**Hinglish** — Terminal mein full launcher chalao, browser mein localhost kholo, aur task choose karo. OCR mein ek digit ke liye Single, gap wale digits ke liye Separated, aur touching digits ke liye Connected mode choose karo. Equation ke text ko check karke calculate dabao.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B scripts/smoke_test.py http://127.0.0.1:8000
.\.venv\Scripts\python.exe -B -m scripts.validate_local --heavy --output release_evidence/local_models.json
$env:CHROMIUM_PATH = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
.\.venv\Scripts\python.exe -B -m scripts.browser_check --output release_evidence/browser_check
```

The full pytest suite requires the test, training and PDF dependencies listed in the README. A fresh workspace-local `--basetemp` path is an alternative when the operating-system pytest temp directory is inaccessible. The initial baseline was 213 passing tests using that workspace workaround. The package check and all six JavaScript syntax checks succeeded.

## Results

Paths in the Evidence column are relative to the verification evidence folder.

| Test | Input | Expected | Observed | Status | Evidence |
|---|---|---|---|---|---|
| Full Uvicorn startup | Windows launcher, port 8000 | Loopback listener and healthy API | HTTP 200 after restart | PASS | `final_startup.log`, `final_health.txt` |
| Python test suite | Existing tests plus serialization, forest and navigation regressions | No failures | 216 passed. Starlette emitted an HTTPX TestClient deprecation warning | PASS | `pytest.xml`, `pytest-final.txt` |
| Basic HTTP smoke | Bundled examples, invalid pixels, chart and registry requests | 10 checks | 10 passed after restart | PASS | `http_smoke_final.json` |
| MNIST OCR | Official test glyphs rendered as uploads | Recognize a single digit, preserve a leading zero, recognize connected sequence | Produced 7, 04 and 42 | PASS | `final_models.json` |
| OCR negative inputs | Two digits in single mode, blank image and corrupt image | Clear HTTP 422 responses | 422 on each | PASS | `final_models.json` |
| Equation | Synthetic 2+3 image, then exact 2+6×7 calculation | Separate recognition and calculation | Equation transcription required confirmation. Calculator returned 44 | PASS | `final_models.json` |
| News and Wine | Cached real datasets, isolated export, live predictions | Valid numeric artifacts and runnable predictions | Trained and exported both. Wine and baseball-topic requests passed | PASS | `classifiers/`, `final_models.json` |
| Random Forest export | Held-out UCI digits and newly exported numeric forest | Match scikit-learn and load through the prediction API | All held-out probabilities matched within tolerance. Exported model served the expected class and occlusion data | PASS | `vision_training/vision_report.json`, `forest_api.txt` |
| Printed OCR | Generated image with a known invoice number | Real RapidOCR text contains 123 | 123 extracted | PASS | `final_models.json` |
| Real handwriting | One labelled IAM test line uploaded through Chrome | Transcription appears for manual review | TrOCR returned text in about 10.65 seconds on first load. Two words differed from the supplied label | PASS for integration, transcription imperfect | `iam-test-row-0.json`, `browser_release/handwriting_result.json` |
| Browser navigation and form regression | Chrome at 1366×768 and 390×844 with real model requests | Current results, no scroll jump on the active tab, clear OCR errors, usable mobile widths | Nine browser workflows passed, including equation review and recalculation. Five mobile pages verified and nine screenshots saved. No unexpected console errors | PASS | `browser_release/browser_results.json`, PNG screenshots |
| Optimization | 1,000 official MNIST test images | Successful ONNX and OpenVINO runs with matching FP32 outputs | FP32 parity passed. INT8 agreed with NumPy on 999 of 1,000 samples | PASS | `optimization/report.json` |
| GPU-trained adapters on CPU | Local Qwen and SmolVLM adapter and base files | Generate real predictions with sufficient RAM | Base and adapter files found. Generation was skipped with approximately 667 MiB free at the check | SKIP | `cloud_cpu.json` |
| Docker and Render | Existing configuration | Valid Compose configuration and running Docker engine for build | Compose parsed. Docker engine pipe unavailable. Render and remote CI were unexecuted | PARTIAL | `compose.yaml`, `Dockerfile`, `render.yaml` at project root |

## Measured model results

- The active CPU v3 bundle was independently re-evaluated on all 360 stored UCI test digits. Accuracy was 95.00% logistic regression, 97.78% SVM, 98.89% CNN, 95.00% INT8 and 98.33% learned routing. The simple threshold policy reached 99.17% and mean reward 0.9343, compared with the learned policy at 0.9183. Rewards use the experiment's simulated compute cost.
- The separate 12-epoch vision run used 1,078 training, 359 validation and 360 test examples. It produced 96.11% Random Forest accuracy on the held-out test split. Training-only cross-validation scored 95.83%, 97.77% and 96.10%. The run also trained a CNN, student and DQN for 1,000 episodes. The new learned router scored 97.22% and the threshold baseline 95.83%. Active dashboard weights still use CPU v3.
- On the 100-image balanced MNIST upload check, candidate accuracy was 92%, acceptance coverage was 90% and accepted accuracy was 98.89%. Five glyphs were rejected at the layout stage. Upload preprocessing took roughly 8 ms p50. On 90 newly composed lines from held-out MNIST glyphs, exact match was 83.33% spaced, 66.67% touching and 93.33% equations, with 30 inputs per group. `sequence_heldout.json` includes character error rates and the random seed.
- News TF-IDF logistic regression reached 78.02% accuracy and 77.90% macro F1 on 2,361 official test posts across six topics. Wine logistic regression reached 100% and the MLP 97.78% on just 45 test rows. The new reports contain per-class precision, recall, F1 and confusion matrices.
- The MNIST ONNX model was 37,570 bytes at FP32 and 15,200 bytes at INT8, a 2.47× compression ratio. Accuracy was 98.6% FP32, 98.5% INT8 and 98.6% OpenVINO FP32. With 200 warmed single-image calls each, p50 was 0.038, 0.082 and 0.182 ms respectively. FP32 was faster than INT8 in this run. Hashes and prediction agreement are in the optimization report.
- A separate three-epoch base plus three-epoch LoRA smoke run used 320 synthetic training pairs and 80 test pairs. It completed successfully but got 0% structured-report exact match before and after adaptation. The smoke weights were kept separate from serving.

## Remaining coverage

- A larger independently labelled English handwriting, natural touching-digit and equation dataset is needed for a statistically meaningful accuracy claim. The connected-digit tests so far use composed MNIST examples.
- Qwen and SmolVLM generation need an offline run with more free RAM. The 0.5B Qwen FP32 and 256M SmolVLM FP16 weight estimates alone are about 2 GB and 0.5 GB respectively, with additional memory needed for the runtime and generation. The SQuAD, ChartQA and TextVQA adapter files are absent from this copy. The optional CUDA recipes were reviewed and left available for a GPU environment.
- Photo classification, pretrained detection, RAG and summarization have routes and dependency checks. This verification did not exercise every heavyweight backend. Repeat those workflows with the required cached pretrained models and labelled inputs.
- Local Docker image build needs a running Docker daemon. GitHub Actions and Render are configured. Public deployment has not been performed.

The IAM input is test row 0 from the public [Teklia IAM-line dataset](https://huggingface.co/datasets/Teklia/IAM-line). It is a single integration fixture. The exact wording is recorded with its label and needs manual review in the OCR result.

## Files changed

| Area | Files | Reason and regression evidence |
|---|---|---|
| Training and model inference | `research/realworld_train.py`, `research/train_vision.py`, `omnimind/models.py`, `omnimind/app.py` | NumPy values previously failed during JSON conversion. Export now serializes reports before publishing files, stages outputs and supports a separate offline destination. New Random Forest exports include numeric trees, training timing and optional cross-validation. Tests verify serialization safety and forest probability parity after reload. |
| OCR and dashboard UI | `omnimind/ocr_app.py`, `omnimind/text_ocr.py`, `omnimind/realworld_app.py`, `omnimind/static/app.js`, `omnimind/static/index.html`, `omnimind/static/ocr.js`, `omnimind/static/ocr.html` | Late requests could render old predictions and failed uploads could leave previous input visible. Input revisions invalidate stale results, resets clear previews and the main sidebar shows available workspaces. The active navigation tab keeps its scroll position. TrOCR preprocessing runs once per request. |
| Startup, CI and documentation | All five `start_*.bat` launchers, `.github/workflows/ci.yml`, `README.md`, `docs/LOCAL_VERIFICATION.md` | `OMNI_PORT` overrides the loopback port. CI now installs dependencies the existing full suite imports and checks all frontend scripts. The default full launcher and optional modes are documented. |
| Validation and benchmarks | `scripts/browser_check.py`, `scripts/validate_local.py`, `research/benchmark_cpu.py`, `tests/test_models.py`, `tests/test_ocr.py`, `tests/test_realworld.py` | Browser checks cover live requests and delayed responses. Local evaluation records held-out results and negative inputs. Optimization records mean/p50/p95, model bytes, hashes and prediction agreement. |
