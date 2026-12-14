# OmniMind OCR update (CPU-first)

## Copy or apply

Use `apply_ocr_update.py` with the existing project virtual environment from the project root:

```powershell
.\.venv\Scripts\python.exe "$env:USERPROFILE\Downloads\apply_ocr_update.py" --apply
```

Use `--dry-run` (default without `--apply`) to preview. `--show omnimind/ocr_core.py` prints a complete embedded source file. The installer writes source files only, preserves the original model artifacts, retains existing copies of the two MNIST prerequisites, and backs up changed files. It inserts the OCR navigation link without replacing unrelated dashboard HTML.

Stop the server first. Setup everything once (internet and free disk space needed):

```powershell
.\setup_ocr.bat all
```

This trains MNIST classifiers if absent, trains a small CRNN on synthetic sequences, downloads the official Microsoft TrOCR checkpoint and converts it locally to safetensors, benchmarks CPU inference engines, and runs the test suite. Existing complete bundles are reused. `setup_ocr.bat` without `all` skips optional TrOCR and optimization. Model training is CPU-only; it can be computationally intensive. Do not close the terminal while training. If a download fails, fix the network and rerun; do not delete original artifacts. An incomplete output directory must be renamed or removed explicitly before retraining.

```powershell
.\start_ocr.bat
```

Open http://127.0.0.1:8000/ocr . The original dashboard remains at `/`, with its original endpoints and selected artifact directory. `/vision28` is a compatibility alias for the new OCR workspace when using the new entrypoint.

## Input modes

- Single digit: one high-contrast digit, 28x28 preprocessing, LR/SVM/CNN comparison, CNN/SVM agreement and fixed confidence/margin rejection. Not a guarantee of correct handwriting recognition.
- Separated digits: horizontal row, at most 12, visible gaps. Retains leading zeroes, labels rejected digits `?`. Projection segmentation may split or merge glyphs; use sequence mode for touching digits.
- Connected sequence: 1–8 digits, CRNN (CNN+bidirectional GRU+CTC). Synthetic training and synthetic evaluation are separate at the source-glyph level. Actual connected handwriting accuracy remains unknown. Model may refuse or misread. CTC score is not calibrated.
- Basic arithmetic: same sequence recognizer for integer +, -, multiplication, division, optional final `=`. Verify/edit the recognized expression before solving. Exact rational arithmetic supports 2–4 unsigned operands of up to six digits; OCR training is only synthetic two-operand expressions of up to two digits per operand. No arbitrary math layout, fractions drawn vertically, or advanced equations.
- English handwritten text: official pretrained TrOCR small checkpoint, one text line per image. Not trained by this project, not a general-page OCR system, and not yet locally evaluated. Weights download once, text inference remains local. Review output manually.

## Tests

Run `python -m pytest -q` in the virtual environment. From a second terminal while the server is running:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_ocr_live.py
```

For independent handwritten examples, save images using the page's Save input PNG button, create `handwriting_eval/labels.csv` with the header `file,mode,label`, and keep these files out of training. Example entries (create the matching image files yourself):

```csv
file,mode,label
4.png,single,4
0047.png,multi,0047
112.png,sequence,112
math.png,equation,12+34=
hello.png,text,Hello world
```

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_ocr_live.py --manifest handwriting_eval/labels.csv
```

This generates `ocr_live_report.json` with exact-match, character error rate, coverage, accepted accuracy, failures and per-image outcomes. For equation labels, use ASCII `*` and `/` to match the sequence recognizer. Do not tune on this independent set.

## Evidence and remaining work

The update was checked against the earlier source with 171 passing Python tests (28 new), 6 existing simulated chart regression tests, JS syntax checks, and a local HTTP arithmetic smoke test. Sequence training code ran on a tiny resized-UCI smoke fixture; no smoke weights are included or allowed in normal serving. That tiny smoke run did not learn usable recognition (0% exact match). Actual MNIST download was unavailable in the build environment; the full MNIST/CRNN training, TrOCR download/inference, and optional ONNX/OpenVINO execution have not been verified here. No production accuracy, GPU training, or speedup is claimed. The benchmark scripts produce measured local evidence, even when an optional backend fails or is slower. A browser-level end-to-end test is still needed. Existing 8x8 distillation, INT8 and DQN models are not silently migrated to 28x28; their earlier reports and models are preserved. The tiny Transformer's generalization and pretrained Qwen/VLM fine-tuning remain separate future research tasks.
