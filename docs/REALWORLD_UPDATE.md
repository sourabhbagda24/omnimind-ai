# OmniMind AI v5 — Real-world suite

## Install and run (Windows)
From the existing OmniMind_AI root: `python apply_realworld_update.py --apply --setup` (use your existing .venv). The installer writes source, backs up changed files, then installs the additional dependencies without deliberately replacing PyTorch, trains the bundled real UCI Wine dataset, attempts the 20 Newsgroups training download, and runs offline tests. If network fails for newsgroups, the registry stays `not_run`; retry `python -m research.realworld_train --task news`. Run `start_realworld.bat` and open `http://127.0.0.1:8000/real-world`. Existing entrypoints and synthetic adapters remain preserved. First inference in a new model can download pretrained weights. All upload processing is local; internet is for model/dataset downloads. Do not expose this local single-user server directly to the public.

## Live use cases
- Object detection: real JPEG/PNG photo, pretrained SSDLite MobileNetV3 COCO; boxes are measured in processed image pixels. 80 COCO object categories, not arbitrary objects. No self-trained detection claim.
- Printed document OCR: JPEG/PNG/TIFF or up to 12-page PDF, 8 MiB input max. Text PDFs use their text layer; scanned pages are rendered and passed through RapidOCR. Force OCR for mixed content. Text order is heuristic, not a table/layout reconstruction engine; full-page cursive handwriting is not guaranteed. Existing TrOCR single-line mode remains.
- RAG: upload PDF or paste text, ask document questions. BM25 and MiniLM embeddings fused with reciprocal rank fusion. Returns evidence excerpts and page references. DistilBERT extractive QA or Qwen base; optional SQuAD adapter or trained routing policy. No guaranteed answer correctness or absence detection. Input limits: max 100k characters indexed and 400 chunks; selected top 3 chunks. All content is untrusted evidence, never executes file contents or external tools.
- LLM QA/summarization: Qwen2.5 0.5B pretrained base; optional SQuAD adapter for QA. Not synthetic QLoRA adapter. Summary uses first 6,000 characters and flags truncation. Generated text needs verification.
- Real-image caption and visual QA: frozen pretrained SmolVLM-256M; not the synthetic chart adapter. Optional real ChartQA and TextVQA adapters. CPU performance and accuracy may be modest; actual live tests are required.
- Topic classifier: six 20 Newsgroups topics, TF-IDF logistic regression, real official train/test split and baseline. Small historical domain. Tabular comparison: UCI Wine, standardized logistic regression and MLP, fixed split, majority baseline. Numeric NPZ/JSON export with checksums.

## Actual benchmarks (run after setup; may be slow on CPU)
`python -m research.realworld_benchmark --task all --samples 20`
- Retrieval: recall@1, recall@5, MRR@5 on sampled SQuAD contexts with distractors.
- Contextual bandit: offline full-information rewards, answer F1 minus measured warm inference seconds penalty; held-out topic groups and always-model baselines. This is not a DQN. Original DQN remains available. No simulated cost or claim it wins.
- LLM quantization: Qwen dynamic INT8 linear layers, measured serialized state size, exact/F1 and warmed CPU latency on same prompts. Embedding and lm_head remain float. The benchmark can fail if installed Torch lacks a compatible dynamic quantization backend. It does not change your GPU-trained 4-bit adapter.

## Real-data GPU fine-tuning (Kaggle, CUDA)
Upload the updated project source or the installer in `--gpu-source` mode (no prior Windows environment or trained artifacts needed). Install `transformers==4.57.6 peft==0.18.1 accelerate 'datasets>=3.2,<4' 'huggingface-hub>=0.34,<1' bitsandbytes sentencepiece` and use the writable project directory. Small smoke: `python -m research.realworld_finetune --task squad --qlora --epochs 1 --train 8 --validation 4 --test 4 --output smoke_squad`. Full run examples:

```
python -m research.realworld_finetune --task squad --qlora --epochs 2 --train 600 --validation 60 --test 100
python -m research.realworld_finetune --task chartqa --epochs 2 --train 600 --validation 60 --test 100
python -m research.realworld_finetune --task textvqa --epochs 2 --train 600 --validation 60 --test 100
```
For a separately trained real photo classifier: `python -m research.train_photo_classifier --epochs 4 --train-limit 20000`. Import `artifacts_realworld/photo` to the same relative Windows path. It uses CIFAR-10 photos, a frozen ImageNet MobileNetV3 feature extractor and a trained classification head; official test is evaluated once.

These are genuine supervised answer-token training recipes, not pre-executed runs. Public datasets: rajpurkar/squad (CC BY-SA 4.0), HuggingFaceM4/ChartQA (dataset card GPL-3.0), lmms-lab-encoder/textvqa (check image/source terms before redistribution). Streaming needs Internet; TextVQA has large source shards. Use official held-out subsets, disjoint exact image groups or titles, validation-only epoch selection. Report strict EM/F1, relaxed numeric ChartQA or approximate consensus TextVQA and actual peak GPU memory. Base model's prior dataset exposure is unknown. Do not claim full benchmark or general reasoning. Export `realworld_runs/squad`, `realworld_runs/chartqa`, `realworld_runs/textvqa` including evaluation.json and adapter/ to the Windows project under the same names. Restart dashboard. Fine-tuned Qwen QLoRA adapter runs on FP32 base locally; VLM real adapter uses FP32 by default and must be re-tested locally. Smoke reports are not full benchmarks.

## Independent live evaluation
Make a JSON manifest of your own labelled examples. Example schema (replace with real files/expected answers):
```
[{"task":"ocr","file":"scanned_invoice.png","expected":"exact transcription"},
 {"task":"vqa","file":"photo.jpg","question":"What is on the table?","expected":["a book","book"]},
 {"task":"detect","file":"photo.jpg","expected_boxes":[{"label":"book","box":[10,20,80,100]}]},
 {"task":"rag","file":"handbook.pdf","question":"What is the deadline?","expected":"Monday"}]
```
`python -m research.evaluate_realworld manifest.json` with server running. Records actual API results, errors, CER, answer EM/F1 or detection precision/recall at IoU>=0.5. Labels must be independently provided, and boxes must use processed image dimensions. No fabricated examples are included as benchmark results. Summary quality needs human review. Full suite and public deployment are not verified until tested on the user's environment.
