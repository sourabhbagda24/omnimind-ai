# Deployment guide

## Local (recommended first)

Run `start_omnimind.bat` from VS Code / PowerShell. This binds to `127.0.0.1` and is accessible only on your own computer. See README for tests. If port 8000 is in use, stop the previous gateway or start with `--port 8001` manually.

## Docker / Compose

```sh
docker compose up --build
```

Open http://127.0.0.1:8000. The `basic` image installs lightweight inference dependencies and runs one CPU process as a non-root user. It serves the digit, chart numeracy and toy-language portfolio dashboard. Compose sets a read-only filesystem, drops Linux capabilities and binds the port to loopback. Run `python scripts/smoke_test.py --profile basic` against the running container.

### Full v5 profile for local Docker

The `full` target includes the CPU PyTorch, torchvision, ONNX Runtime, OCR and PDF stack. The Compose override mounts user model runs, TrOCR, the Cloud Lab runs and the Hugging Face `hub` subdirectory read-only. Set `OMNI_HF_CACHE_DIR` to the cache root containing `hub` before using the override. The Hugging Face token in the parent cache directory stays outside the container. Optional model files must already be present. The container sets `HF_HUB_OFFLINE=1`.

```powershell
$env:OMNI_HF_CACHE_DIR = "$env:USERPROFILE\.cache\huggingface"
docker compose -f compose.yaml -f compose.full.yaml config --quiet
docker compose -f compose.yaml -f compose.full.yaml up --build
```

Open `http://127.0.0.1:8000/real-world` and run `python scripts/smoke_test.py --profile full`. `OMNI_REALWORLD_RUNS` selects the local adapter directory. The normal Windows launcher defaults to `realworld_runs` in the workspace. Keep the full AI service on a trusted host or loopback. Its resource requirements and dependency surface differ from the lightweight Render service.

The original JSON job route remains at `/real-world/api/run`. `/real-world/api/stream` accepts the same request and returns newline-delimited JSON. A stream can contain progress, heartbeats and decoder text fragments, followed by a terminal `result` or `error`. Configure any reverse proxy used locally for this route to pass NDJSON through without buffering. Streaming errors carry their application status in the terminal frame.

The Windows launcher enables `OMNI_REPEAT_CACHE=1` for exact repeat requests to the local SQuAD, ChartQA and TextVQA adapters. The process retains up to 16 successful answers for five minutes. The cache is empty after restart, and the feature is disabled by default in Docker. Set `OMNI_REPEAT_CACHE=0` before launching locally to disable it. Cached responses report `cache_hit: true` and use the terminal result frame for their answer.

When the ResNet-20 ONNX bundle is present, the full profile uses it for the ten CIFAR-10 photo classes. `OMNI_PHOTO_BACKEND=onnx_fp32` selects the previous MobileNetV3 bundle, and `OMNI_PHOTO_BACKEND=onnx_int4_head` selects its quantized head. The bundled ResNet-20 source and license are recorded under `artifacts_realworld/photo_resnet20`.

## Public staging on Render

1. Prepare the approved Git repository from the project source and serving artifacts. Keep the local adapters, Hugging Face cache, backups, datasets and benchmark evidence in the workspace. Check the staged files against `.gitignore`. Repository visibility and service visibility are separate decisions.
2. Run the GitHub Actions workflow on the release revision before connecting Render. It checks Python, JavaScript and model manifests, builds and smokes both Docker targets, and audits the lightweight image's Python packages. A manual workflow run is available.
3. After the owner approves public deployment, connect the approved repository using `render.yaml`. The Blueprint uses the free web plan, `/api/health`, the default `basic` Docker stage and the platform-injected `PORT`. It waits for repository checks before automatic deployments. If a paid plan is required, obtain separate approval.
4. Once the platform reports the service is healthy, run `python scripts/smoke_test.py https://YOUR-SERVICE.onrender.com --profile basic`. Check the first and subsequent requests in a browser and inspect the platform logs. Record the verified release revision and URL. Use Render's previous successful deploy for rollback if the new revision fails.

The CPU demo is deliberately small; actual free-tier memory/latency has not been measured. Container dependencies can exceed account limits depending on the environment. If it fails, reduce CPU threads, inspect logs, or choose sufficient hosting resources. Do not claim general real-time VLM inference on free CPU hosting.

## Security / reliability checklist

- HTTPS at the hosting edge; set network throttling/WAF and resource limits, especially for public access.
- Serving is read-only: no training jobs, user accounts, external URLs or arbitrary model file uploads. Only trusted bundled artifacts are loaded using `allow_pickle=False`; checksums are not signatures.
- Image uploads are capped at 700 KB decoded and 1 megapixel, with permitted image formats; HTTP body limit 1.1 MB; inference semaphore and server concurrency cap. Do not upload sensitive images; data is processed in memory, not saved by this application. Hosting logs may be retained by the provider.
- Public API has no authentication by design for a portfolio demo, not for sensitive customer use. Add a suitable edge rate limiter, authentication for private data, centralized monitoring, dependency updates and independent review before commercial use. No claim of enterprise security or vulnerability-free operation.
- To test local browser interactions, optionally install Playwright and Chromium, then run `python scripts/browser_check.py --base-url http://127.0.0.1:8000 --output release_evidence/browser_release`. The latest Chrome results are documented in [v5 engineering verification](docs/V5_ENGINEERING.md).
