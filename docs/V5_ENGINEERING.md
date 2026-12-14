# OmniMind AI v5 engineering verification

Run `.\start_realworld.bat` from the project PowerShell terminal. Open <http://127.0.0.1:8000/real-world>. The full application also serves the existing research, OCR and Cloud Lab pages. Stop a terminal-launched server with Ctrl+C. Set `$env:OMNI_PORT = '8001'` if port 8000 is occupied.

**Hinglish** — Real-world page par task select karo, image ya document upload karo, aur **Run actual model** dabao. Text generation mein jo output aa chuka hai woh turant dikhne lagta hai. Input badalne par purana response cancel hota hai.

## Adapter imports and Kaggle

`realworld_runs/squad` and `realworld_runs/chartqa` were imported from the two ZIPs in Downloads. The importer checks the task, pinned base-model revision, PEFT config and safetensors tensor keys, then writes SHA-256 digests. It refuses to overwrite a run. The inference worker verifies the import hashes and loads the tokenizer or processor saved with the adapter. `OMNI_REALWORLD_RUNS` can point at a different run directory.

| Imported training report | Baseline | Adapter | Scope |
|---|---:|---:|---|
| SQuAD exact match | 46% | 72% | 100 questions from one held-out article title. Archived Tesla T4 run. |
| ChartQA strict exact match | 18% | 21% | 100 sampled test charts. Archived Tesla T4 run. |
| ChartQA relaxed match | 18% | 22% | Same examples, using the numeric tolerance reported by that run. |

Locally, the imported ChartQA adapter tied at 512, 768 and 1024 px on the same 12 validation charts (1/12 exact, 2/12 relaxed). The 1024 px trial reused the completed 512 px baseline on identical rows. The selected 512 px configuration reached 8/24 strict and 11/24 relaxed on a separate held-out ChartQA test sample, averaging 8.68 seconds per inference on the laptop. The 24 examples differ from the archived 100. The resolution trials found no accuracy lift, so the saved 512 px adapter setting stays the default. `OMNI_CHARTQA_EDGE` can explicitly select any of the three sizes. See `chartqa_cpu.json`, `chartqa_1024.json` and `chartqa_1024_resource.json`.

The full TextVQA job was submitted as [private Kaggle notebook version 1](https://www.kaggle.com/code/sourabhbagda/omnimind-textvqa-t4) after browser authentication and a quota check showing 24.55 GPU hours remaining. The original notebook already contained an 8-train, 4-validation, 4-test smoke experiment. The new private job requests two epochs, 600 training, 60 validation and 100 held-out examples on a Tesla T4. It preserves the original notebook and smoke outputs. Submission and verification status are recorded in [`textvqa_kaggle_run.json`](../release_evidence/v5_upgrade/textvqa_kaggle_run.json).

Kaggle completed both epochs on a Tesla T4. Validation selected the epoch-one adapter. Recomputing the saved predictions on the same 100 held-out TextVQA images gave **55% → 64% exact match**, **62.69% → 71.17% token F1** and **51.2% → 60.8% VQA consensus**. The adapter was imported and verified under `realworld_runs/textvqa`, and the local dashboard registry detected it. Local CPU generation was skipped with 648 MiB of RAM available.

For future runs, the commands below package only selected Python sources and dependency instructions. The CLI stores authentication in the user profile outside the project.

```powershell
$KaggleUser = 'your-kaggle-username'
.\.venv\Scripts\python.exe -m scripts.package_kaggle $KaggleUser exports/textvqa-kernel
kaggle kernels push -p exports/textvqa-kernel --accelerator NvidiaTeslaT4
```

The CUDA recipe marks train, validation and final evaluation groups, uses labelled TextVQA validation for final evaluation, and records the selection metric, image edge and CUDA peak. `--init-run` supports a compatible prior ChartQA adapter as the measured starting checkpoint for a continuation experiment. Existing archives are kept intact. Kaggle CLI authentication and accelerator configuration follow the [official authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md) and [kernel guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## Original serving and verification

- `/real-world/api/run` retains the original JSON response. `/real-world/api/stream` returns NDJSON status, heartbeat, decoded text fragments and one terminal result or error. Heavy jobs run in a cancellable single-worker slot. Lightweight models use a bounded in-process cache. Dashboard registries render large JSON only when opened.
- Photo inference checks the cached ONNX artifact against the original trained model and uses unchanged bilinear resize and ImageNet normalization. Without the ONNX model or runtime, the original PyTorch backend remains available. The bundled read-only photo model is a 10-class CIFAR-10 classifier. Set `OMNI_PHOTO_BACKEND=onnx_int4_head` before launching to opt into the smaller model with two INT4 classifier matrices.
- Connected OCR uses a width-four CTC prefix beam and recomputes the candidate's minimum character confidence on a valid alignment when the beam changes the text. Low-confidence transcripts still require review. The held-out data in the comparison are generated strings from real MNIST glyphs and synthetic operators, rather than natural connected handwriting.
- The local full Compose profile mounts existing adapters and model cache read-only. The Render profile remains the lightweight CPU portfolio app. CI checks the Python suite and JavaScript sources, validates the Compose profiles and builds and smoke-tests the lightweight image. See [deployment configuration](../DEPLOYMENT.md).

Measurement evidence is under [`release_evidence/v5_upgrade`](../release_evidence/v5_upgrade/). Local photo, chart and OCR test fixtures use [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10), [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) and the bundled official MNIST dataset. SQuAD and TextVQA endpoint fixtures use [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) and [TextVQA](https://huggingface.co/datasets/lmms-lab-encoder/textvqa).

| CPU measurement | Matched baseline | Candidate | Interpretation |
|---|---:|---:|---|
| Photo accuracy and p50, 160 CIFAR-10 images | PyTorch 107/160, 29.29 ms | ONNX FP32 107/160, 2.69 ms | Full label agreement. Default photo backend. Different resize, horizontal flip and interpolation choices lost on the separate selection slice. |
| OpenVINO photo FP32 | PyTorch 107/160 | 107/160, 8.94 ms p50 | Full label agreement. Benchmark profile. |
| Photo INT8 QDQ | ONNX FP32 107/160 | 30/160 | Accuracy regression. Artifact retained in benchmark evidence only. |
| Photo INT4 classifier head, measured together with FP32 | 107/160, 3.46 ms p50, 6.12 MB | 108/160, 3.76 ms p50, 4.10 MB | 95% label agreement. One additional correct sample is too small to establish an accuracy gain. The convolutions remain FP32. |
| Touching strings, 150 held-out synthetic OCR examples | Greedy 110/150, 47 character edits | Beam 111/150, 45 edits | Modest gain. Selection and test used disjoint official test glyph pools. |

The ONNX photo request loaded in about 1.60 seconds and the next request took about 30 ms end to end, with the same input and server. These are observed cold and warm requests. Model-only timings exclude upload, image preprocessing and HTTP.

Both Compose configurations parsed successfully. The local Docker build attempt stopped before image construction because the Docker Desktop engine pipe was unavailable. CI and Render configuration is written. Neither hosted CI nor public deployment has been run in this session.

The original Python suite passed 219 tests. The ten basic HTTP smoke checks passed after that restart. Nine live Chrome workflows passed, including a real photo upload through the streaming endpoint. That v5 live HTTP check also verified PDF text extraction and the missing-TextVQA error before the adapter was installed. See `pytest_final.txt`, `basic_smoke_final.json`, `browser/browser_results.json` and `http_light.json` in the evidence folder.

The imported SQuAD and ChartQA adapters both generated and streamed text through the real HTTP endpoint. The single smoke answer for each differed from its dataset reference. Those were integration passes and accuracy misses. End-to-end CPU times were about 133 seconds for the SQuAD request and 71 seconds for the ChartQA request on the laptop. See `http_heavy.json`. The archived before/after results were also independently recomputed from the same 100 saved predictions in each ZIP and matched the archive reports. See `archived_scores_recomputed.json`.

```powershell
$Evidence = 'release_evidence/v5_upgrade'
.\.venv\Scripts\python.exe -m research.sequence_cpu "$Evidence/sequence_repeat.json" --count 450
.\.venv\Scripts\python.exe -m research.photo_cpu "$Evidence/fixtures/photo_val" "$Evidence/fixtures/photo_test" "$Evidence/photo_repeat"
.\.venv\Scripts\python.exe -m research.chartqa_cpu "$Evidence/fixtures/chart_val" "$Evidence/fixtures/chart_test" "$Evidence/chartqa_repeat.json" --selection-limit 12 --test-limit 24
.\.venv\Scripts\python.exe -m scripts.v5_live_check "$Evidence/fixtures" "$Evidence/http_repeat.json" --heavy
```

Run the heavyweight model checks sequentially on an 8 GB laptop. The ChartQA benchmark uses CPU FP32; the initial FP16 attempt was slower and was stopped. The SQuAD adapter uses a cached base and FP16 CPU loading to reduce its memory footprint. `onnx-ir` is only needed to reproduce INT4 export with the installed ONNX Runtime version. Deployment uses the exported model.

## Changed files

| Area | Files |
|---|---|
| Runtime | `omnimind/adapter_store.py`, `omnimind/realworld_worker.py`, `omnimind/realworld_app.py`, `omnimind/sequence_ocr.py`, `omnimind/static/realworld.js` |
| Training and model comparisons | `research/realworld_finetune.py`, `research/chartqa_cpu.py`, `research/photo_cpu.py`, `research/sequence_cpu.py` |
| Imports, packaging and tests | `scripts/import_realworld_adapter.py`, `scripts/package_kaggle.py`, `scripts/v5_live_check.py`, `scripts/browser_check.py`, `tests/test_realworld.py`, `tests/test_ocr.py` |
| Deployment and documentation | `Dockerfile`, `.dockerignore`, `compose.full.yaml`, `.github/workflows/ci.yml`, `.gitignore`, `requirements-ocr.txt`, `README.md`, `DEPLOYMENT.md`, `docs/V5_ENGINEERING.md` |
| Added model assets | `realworld_runs/squad`, `realworld_runs/chartqa`, `artifacts_realworld/photo_cpu` |

## Follow-up verification

The existing TextVQA adapter was trained on a Kaggle Tesla T4 and imported from the completed run. In that run’s 100-example holdout, exact match rose from 55% to 64% and VQA consensus accuracy rose from 51.2% to 60.8%. The local streaming endpoint answered “2012” for official TextVQA example 21, matching all ten human references. The first observed cold request took 79.5 seconds. The follow-up reused the trained adapter for every request.

On the fixed 160-image CIFAR-10 holdout, the pretrained FP32 ONNX ResNet-20 scored 127/160 (79.38%), compared with 107/160 (66.88%) for the locally trained MobileNetV3 FP32 ONNX model. Of the 46 samples where correctness changed, ResNet-20 gained 33 and lost 13. Model-only median latency was 3.45 ms for ResNet-20 and 4.05 ms for MobileNetV3 in the same benchmark. The Torch and ONNX logits passed numerical parity. The live dashboard classified the held-out dog image correctly. ResNet-20 is the default when its bundle is installed, and the two original ONNX options remain selectable.

ChartQA’s RapidOCR-conditioned prompt was selected after scoring 2/12 exact and 3/12 relaxed on validation, up from 1/12 and 2/12. On the independent 24-chart holdout, it scored 4/24 exact and 6/24 relaxed, down from 8/24 and 11/24 for the image-only prompt. The application uses the image-only prompt. The earlier archived 21% exact score used a separate 100-example slice. The full paired results are in `chart_ocr_comparison.json`.

The follow-up passed 221 Python tests, nine Chrome workflows and ten basic HTTP smoke checks. The Windows timeout regression verifies a terminal 504 for both endpoints, slot release and temporary-file cleanup on the local host. Both Docker Compose profiles passed configuration validation. Docker Desktop reported `HCS_E_CONNECTION_TIMEOUT` when attaching its WSL data disk. Both image builds stopped before image construction because the Linux engine pipe was unavailable. GitHub CI now includes a full-image build and smoke job, and Render is configured to wait for checks. Hosted execution requires the connected Git repository and Render service.

| Local streaming request | Cache miss, wall time | First nonblank token | Median of 3 cache hits |
|---|---:|---:|---:|
| SQuAD | 58.27 s | 55.77 s | 6.39 ms |
| ChartQA | 17.82 s | 16.64 s | 5.55 ms |
| TextVQA | 21.71 s | 19.87 s | 12.30 ms |

Each row measures one saved public example. Cache hits reused the original answer and skipped model inference. The SQuAD and ChartQA samples produced streamed answers that differed from their reference labels. Cold timings varied with activity on the laptop. An earlier concurrent run timed out for SQuAD and ChartQA and exposed the Windows cleanup issue. The sequential retest completed successfully. The implementation speeds up exact repeats. These runs do not establish a general cold-start speedup.

The benchmark fixtures and detailed measurements are local under `release_evidence/v5_followup`. The photo release manifest includes the checkpoint address and SHA-256. See `photo_live.json`, `resnet20/evaluation.json`, `live_final.json`, `textvqa_final.json`, `textvqa_live_baseline.json` and `browser/browser_results.json`. `live_repeat.json` is the earlier run with the timeout failures.

To rerun the live stream check from the Windows launcher with its default repeat cache enabled, use the existing saved public fixtures.

```powershell
.\.venv\Scripts\python.exe -m scripts.v5_live_check release_evidence/v5_upgrade/fixtures release_evidence/v5_followup/recheck.json --heavy --repeats 3
```

## Release preparation

Docker Desktop's Linux engine recovered after a clean shutdown of the idle WSL runtime and a Docker Desktop start. Both installed WSL distributions were stopped beforehand. The Docker data disk and distro registrations were preserved. Both Compose variants parse with the narrower read-only Hugging Face `hub` mount.

The Render Blueprint targets the lightweight portfolio dashboard. Its free web service configuration passed local validation against Render's published JSON schema. The full AI image is intended for loopback or a trusted private host with model mounts. GitHub Actions builds and exercises both targets, checks model manifests and audits Python packages in the lightweight image. The workflow supports a manual run. A connected Git repository is required to execute it on GitHub. Public publication and the public HTTPS smoke test require the owner's approval and target repository.

The release provenance check matched the six lightweight artifact hashes and the recorded full-runtime artifact manifests, including the ResNet-20 ONNX file. It also matched 12 SQuAD, 14 ChartQA and 14 TextVQA import files to their manifests. The cached Qwen and SmolVLM `model.safetensors` files matched the upstream LFS SHA-256 digests at the pinned revisions. The downloaded ResNet-20 source checkpoint matched its saved release digest. These checks establish content identity against the named references. The local import manifests do not carry a release signature.

The first security scans identified available updates for Pillow, pip and Debian packages. The Docker targets now upgrade those packages, pin the Python base image digest and copy model files from an allowlisted build context. The Hugging Face token in the parent cache directory is excluded from the model mount. The default application user is non-root. Both deployment profiles use loopback for this verification. The deployment smoke verifies browser headers and request size enforcement, and the lightweight profile checks that the full API is absent.

With Pillow 13.0.0 loaded in an isolated test directory, all 221 Python regressions passed. The Windows timeout cleanup fix retries briefly if the OS is still holding a worker log. The project's trained weights, Kaggle experiment history and benchmark evidence stayed intact.

The OS-patched lightweight image passed 13 local HTTP checks. PyPA's audit found no known advisories in the 18 installed Python distributions at verification time. Debian's `debsecan` reported zero advisories with a fix available for the final image's installed Debian packages. The hosted TLS edge and any future disclosures are outside these checks. See `release_basic_secure_smoke.json`, `release_basic_secure_audit.json` and `release_basic_secure_debian_audit.log`.

The final full image passed 14 local HTTP checks, a held-out photo upload and PDF extraction using existing public fixtures. The saved adapters were visible through the full registry. The full image updates `filelock`, `fsspec` and `setuptools`, and drops the training-only `datasets` library from its installed serving environment. `pip check` passed. The full audit still reports six distinct advisory IDs in Transformers 4.57.6. The listed fixes are in Transformers 5 releases, which have not been qualified with the existing adapters. The full profile stays private. See `release_full_secure_smoke.json`, `release_full_secure_models.json` and `release_full_secure_audit.json`.

The final full Docker image also returned “2012” for TextVQA example 21, matching all ten references. Its single serial cache-miss request took **652.84 seconds to the first nonblank token** and **815.97 seconds end to end** on the laptop. This is a measured container latency limitation. The earlier Windows run of the same example took 21.71 seconds end to end under different conditions. ChartQA's earlier archived exact match remains 21% on its 100 examples. The OCR prompt regressed on the separate holdout, and the SQuAD and ChartQA streaming samples had accuracy misses. No models were retrained for this release.

The final images are available locally as `omnimind:basic-v5-secure` and `omnimind:full-v5-secure`. The verification containers were stopped and the original Windows server returned HTTP 200 on `/api/health`. No hosted workflow, public deployment or billable service was started. See `release_full_secure_textvqa_serial.json`, `release_runtime_isolation.txt` and the final `release_docker_*_secure.log` files in the follow-up evidence directory.
