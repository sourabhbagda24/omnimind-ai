"""Import an existing task archive without replacing a local model run."""

import argparse
import hashlib
import json
import shutil
import stat
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from omnimind.adapter_store import MODELS, run_root, validate_run

ROOT_FILES = {'evaluation.json', 'progress.json'}
ADAPTER_FILES = {
    'adapter_config.json', 'adapter_model.safetensors', 'README.md', 'vocab.json', 'merges.txt',
    'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'special_tokens_map.json',
    'added_tokens.json', 'preprocessor_config.json', 'processor_config.json', 'generation_config.json',
}


def import_run(archive, task, output):
    from safetensors import safe_open

    target = output/task
    if target.exists():
        raise FileExistsError(f'Run already exists: {target}')
    output.mkdir(parents=True, exist_ok=True)
    # Publish a sibling directory with the workspace's normal inherited permissions.
    # Windows creates TemporaryDirectory with private ACLs that survive rename.
    staging = output/f'.import-{uuid.uuid4().hex}'
    staging.mkdir()
    try:
        with zipfile.ZipFile(archive) as bundle:
            written = set()
            for entry in bundle.infolist():
                parts = PurePosixPath(entry.filename).parts
                if entry.is_dir() and parts in ((task,), (task, 'adapter')):
                    continue
                allowed = (len(parts) == 2 and parts[1] in ROOT_FILES) or (
                    len(parts) == 3 and parts[1] == 'adapter' and parts[2] in ADAPTER_FILES)
                if (not parts or parts[0] != task or not allowed or parts in written
                        or entry.file_size > 100 * 1024**2 or stat.S_ISLNK(entry.external_attr >> 16)):
                    raise ValueError(f'Unexpected archive member: {entry.filename}')
                written.add(parts)
                dest = staging.joinpath(*parts[1:])
                dest.parent.mkdir(exist_ok=True)
                with bundle.open(entry) as source, dest.open('xb') as file:
                    shutil.copyfileobj(source, file)
        adapter, report = validate_run(staging, task, *MODELS[task])
        with safe_open(adapter/'adapter_model.safetensors', framework='np') as weights:
            if not weights.keys() or any('lora_' not in key for key in weights.keys()):
                raise ValueError('Expected LoRA tensors in safetensors file.')
        digests = {}
        for file in sorted(staging.rglob('*')):
            if file.is_file():
                with file.open('rb') as content:
                    digests[file.relative_to(staging).as_posix()] = hashlib.file_digest(content, 'sha256').hexdigest()
        (staging/'import_manifest.json').write_text(json.dumps(digests, indent=2), encoding='utf-8')
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=MODELS)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=run_root())
    args = parser.parse_args()
    report = import_run(args.archive, args.task, args.output)
    print(json.dumps({'path': str(args.output/args.task), 'before': report.get('before'),
                      'after': report.get('after')}, indent=2))


if __name__ == '__main__':
    main()
