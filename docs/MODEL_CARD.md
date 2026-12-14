# OmniMind AI model and dataset card

## Intended use

Educational and portfolio research about model training, inference, optimization and evaluation. Predict one handwritten digit from an 8x8 normalized image. Analyze only an exact synthetic two-bar template; compute verified numeric facts and compare with small Transformer output. Not for general OCR, accessibility-critical reasoning, financial or medical decisions, general-purpose visual question answering, industrial control, or safety-critical automation.

## Data

- Digits: `sklearn.datasets.load_digits`, 1,797 8x8 grayscale samples from UCI Optical Recognition of Handwritten Digits. Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html ; UCI: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits . Original authors E. Alpaydin and C. Kaynak. Our split: 1,078 train, 359 validation, 360 held-out test, seed 42. `heldout.npz` stores original record indices and test pixels. No user photos used during training. Check upstream attribution/license requirements for your publication.
- Language task: deterministic synthetic pairs 0–19 and sum/max/parity targets. Unordered pair groups split to avoid swapped-pair leakage. 320 ordered training pairs, 80 ordered held-out pairs. Structured-report adaptation receives independently computed facts. This tests format generalization, not general mathematics. Different pairs may have the same derived facts.
- Charts: synthetic, exact raster from `omnimind/vision.py`. Pixel-based bar geometry and template verification, not a trained chart model or general chart OCR. Font/rendering differences across platforms may mean a template generated elsewhere is rejected. Generate and analyze on the same server.

## Models

- Logistic regression; one-vs-rest RBF SVM; random forest research baseline.
- CNN two 3x3 conv layers with max pooling and linear head; 64→24→10 student MLP, teacher-student KL at temperature 2; same-architecture student control; validation temperature scaling.
- INT8 weight and dynamic activation quantization; int32 accumulation; float bias/scales. No specialized CPU kernel. Compression figure includes trainable weight/bias/scale arrays only.
- DQN policy over an offline two-stage environment: initial quantized student, accept or escalate to SVM/CNN; reward +1 correct / −1 incorrect minus simulated cost. Validation examples used as experience; held-out test examples reserved for policy scoring. Cost assumptions are chosen by author, not measured deployment cost.
- Tiny causal Transformer, 2 blocks, 4 heads, 48-d hidden size, vocabulary 51, context 16. Real training from scratch; LoRA rank 8 alpha 16 on frozen base linears; merged weights exported to numeric NPZ and separate adapter arrays provided. Base and adapted model inference implemented in NumPy and checked against PyTorch. This is a tiny domain-specific model (43,731 base parameters), not a pretrained general-purpose LLM.

## Evidence and limitations

See reports for all scores, not just best cases. The SVM/CNN held-out score is 98.06%; threshold router 98.33%; DQN 98.06%. Distillation did not improve accuracy; INT8 accuracy matched FP32 student on this split. The pair-only neural report experiment failed (0% exact match), prompting fact-grounded formatting and rehearsal. Revised LoRA report exact-match 48.75%; arithmetic sum weak. Since the architecture was iterated based on exploratory metrics, these are not an independently blinded final validation. Verified results are deterministic and shown apart from model output. Probability calibration does not establish reliable uncertainty on arbitrary photos. Pixel occlusion measures score changes, not a causal explanation. No production-scale fairness, robustness or adversarial assessment was performed.

All serving checkpoint data is numeric NPZ (`allow_pickle=False`) with SHA256 file checks; no signature. Use trusted checkpoints only. Results are limited to small datasets and synthetic tasks; real-world generalization and larger models require additional training and evaluation. External Qwen and SmolVLM recipes are included but unexecuted. Their model weights, pretrained adapters, DPO/GRPO and video capabilities are not bundled.
