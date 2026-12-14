# Optional real pretrained-model fine-tuning (Kaggle / Colab)

These are actual training programs, not mock training dashboards. They have been syntax-checked but **not executed on a GPU here**. Their dependency/model compatibility and results must be verified in a CUDA runtime. No free GPU allocation is guaranteed. Start with a small smoke run before full training.

## Steps

1. Upload the project ZIP to a private notebook or Kaggle dataset. Extract it into the writable notebook workspace, `cd` into `OmniMind_AI`.
2. Enable GPU accelerator and internet (if available). Select a runtime with compatible PyTorch/CUDA and preferably Python 3.11/3.12. Run `nvidia-smi`.
3. Install `requirements.txt` and `requirements-cloud.txt`. Do not replace the runtime's working CUDA PyTorch unnecessarily. Restart the kernel if requested. For QLoRA, install a compatible `bitsandbytes` version in that CUDA environment. Use model IDs or pinned Hub revisions; verify upstream licenses.
4. Execute one GPU recipe at a time. The actual model is downloaded from Hugging Face. Keep access tokens private in notebook secrets; the default public models generally do not require a token. Never commit a token to GitHub.

```bash
python -m research.finetune_qwen --epochs 1 --train-limit 12 --eval-limit 4
python -m research.finetune_qwen --epochs 2 --train-limit 180 --eval-limit 40 --output cloud_runs/qwen-lora
# After compatible bitsandbytes is installed:
python -m research.finetune_qwen --qlora --epochs 2 --train-limit 180 --eval-limit 40 --output cloud_runs/qwen-qlora
python -m research.finetune_vlm --epochs 1 --train-limit 8 --eval-limit 4
python -m research.finetune_vlm --epochs 1 --train-limit 80 --eval-limit 20 --output cloud_runs/smolvlm
```

Qwen SFT uses prompt masking (only assistant tokens contribute to loss), frozen-base PEFT LoRA, optional NF4 QLoRA, exact JSON evaluation on held-out operand pairs. SmolVLM uses images rendered from the synthetic chart, assistant-only masking and language-attention LoRA; it verifies that selected attention modules exist. The recipes enforce prefix alignment and stop on incompatible tokenizer templates rather than silently training wrong labels. Model responses are parsed and graded against exact JSON values; failures remain in output.

Artifacts produced by a successful run: `cloud_runs/.../adapter/` (safetensors and configuration), `evaluation.json` (base and adapted outputs, exact JSON accuracy, seed, split, revision when available, peak CUDA memory and losses). Copy these results from the notebook before session termination. The model IDs, data scope and methods must be clearly stated in the Hugging Face model card. Do not substitute fake results if a GPU run fails.

The external adapters are not automatically loaded by the local CPU application. Their architecture and memory budget differ from the custom NumPy model. A future integration can add a separate inference service after actual training, hardware measurements and license checks. See official model documentation: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct ; https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct ; https://huggingface.co/docs/transformers/model_doc/smolvlm ; https://huggingface.co/docs/peft/ .

## Optional ONNX/MLflow

After installing training dependencies and compatible `onnx` and `onnxruntime`, run `python -m research.export_onnx` to export the student and compare its logits with the numeric runtime. This optional ONNX execution has not been verified here. For experiment tracking, `python -m research.log_mlflow` imports the actual stored experiment evidence into a local MLflow tracking run (install `mlflow` in a separate environment). It logs existing results, not new training. MLflow is not needed for the demo and has not been run here.
