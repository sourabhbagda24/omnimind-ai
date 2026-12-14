"""Identity and local availability of the real-data PEFT bundles."""

import json
import hashlib
import os
from pathlib import Path

from .realworld_core import ROOT

QWEN = 'Qwen/Qwen2.5-0.5B-Instruct'
QREV = '7ae557604adf67be50417f59c2c2f167def9a775'
VLM = 'HuggingFaceTB/SmolVLM-256M-Instruct'
VREV = 'd039ab0d4b9311b617e8ffec1d06c8464364aeb3'
MODELS = {'squad': (QWEN, QREV), 'chartqa': (VLM, VREV), 'textvqa': (VLM, VREV)}


def run_root():
    return Path(os.environ.get('OMNI_REALWORLD_RUNS', ROOT/'realworld_runs'))


def validate_run(path, task, model, revision, *, verify_checksums=False):
    adapter = path/'adapter'
    needed = ['adapter_model.safetensors', 'adapter_config.json', 'tokenizer_config.json']
    if task != 'squad':
        needed.append('preprocessor_config.json')
    if not (path/'evaluation.json').is_file() or any(
        not (adapter/name).is_file() or (adapter/name).stat().st_size == 0 for name in needed
    ):
        raise ValueError(f'{task} evaluation or adapter files are incomplete.')
    report = json.loads((path/'evaluation.json').read_text(encoding='utf-8'))
    config = json.loads((adapter/'adapter_config.json').read_text(encoding='utf-8'))
    if (report.get('task'), report.get('model'), report.get('revision')) != (task, model, revision):
        raise ValueError(f'{task} evaluation does not identify the expected task and base revision.')
    if (config.get('base_model_name_or_path') != model or config.get('peft_type') != 'LORA'
            or config.get('revision') not in (None, revision)):
        raise ValueError(f'{task} adapter configuration does not match the expected LoRA model.')
    manifest = path/'import_manifest.json'
    if verify_checksums and manifest.is_file():
        hashes = json.loads(manifest.read_text(encoding='utf-8'))
        files = [path/'evaluation.json', *(file for file in adapter.iterdir() if file.is_file())]
        for file in files:
            with file.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != hashes.get(file.relative_to(path).as_posix()):
                raise ValueError(f'{task} adapter checksum mismatch: {file.name}')
    return adapter, report
