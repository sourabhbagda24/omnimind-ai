"""Verify the saved v5 model artifacts against their recorded digests."""

import argparse
import hashlib
import json
from pathlib import Path

from omnimind.adapter_store import MODELS, run_root, validate_run
from omnimind.realworld_core import ROOT


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_files(folder, expected):
    if not expected:
        raise ValueError(f'Empty checksum inventory for {folder.name}.')
    for name, recorded in expected.items():
        if Path(name).name != name or digest(folder/name) != recorded:
            raise ValueError(f'Checksum mismatch for {folder.name}/{name}.')
    return expected


def verify(full, hub, metadata):
    names = ['artifacts']
    if full:
        names += ['artifacts_cpu_v3', 'artifacts_mnist28', 'artifacts_sequence',
                  'artifacts_language_v4', 'artifacts_vision_v4', 'artifacts_realworld/wine',
                  'artifacts_realworld/news', 'artifacts_realworld/photo']
    result = {'verified_against_saved_manifests': {}}
    verified = result['verified_against_saved_manifests']
    for name in names:
        folder = ROOT/name
        manifest = read_json(folder/'manifest.json')
        verified[name] = verify_files(folder,manifest.get('sha256',manifest))
    if full:
        root = ROOT/'artifacts_realworld'
        cpu = read_json(root/'photo_cpu'/'manifest.json')
        if cpu['source_weights_sha256'] != verified['artifacts_realworld/photo']['weights.safetensors']:
            raise ValueError('The MobileNetV3 exports refer to different source weights.')
        verified['artifacts_realworld/photo_cpu'] = verify_files(
            root/'photo_cpu',{'photo_fp32.onnx':cpu['sha256'],'photo_int4_head.onnx':cpu['int4_head_sha256']})
        resnet = read_json(root/'photo_resnet20'/'manifest.json')
        verified['artifacts_realworld/photo_resnet20'] = verify_files(
            root/'photo_resnet20',{'photo_fp32.onnx':resnet['sha256']})
        result['resnet20_source'] = {key:resnet[key] for key in ('source','source_sha256')}
        folder = ROOT/'artifacts_optimization'
        result['benchmark_exports_without_prior_digests'] = {path.name:digest(path) for path in sorted(folder.glob('*.onnx'))}
    if hub is not None:
        result['adapter_runs'] = {}
        for task,(model,revision) in MODELS.items():
            path = run_root()/task
            manifest = read_json(path/'import_manifest.json')
            adapter,report = validate_run(path,task,model,revision,verify_checksums=True)
            required = {'evaluation.json', *(f'adapter/{file.name}' for file in adapter.iterdir() if file.is_file())}
            if (path/'progress.json').is_file():
                required.add('progress.json')
            if manifest.keys() != required:
                raise ValueError(f'Unexpected checksum inventory for {task}.')
            if 'progress.json' in manifest:
                verify_files(path,{'progress.json':manifest['progress.json']})
            result['adapter_runs'][task] = {'model':model,'revision':revision,'dataset':report['dataset'],
                                            'verified_files':len(manifest)}
        result['base_weights'] = {}
        for task,filename in (('squad','qwen'),('textvqa','smolvlm')):
            model,revision = MODELS[task]
            snapshot = hub/('models--'+model.replace('/','--'))/'snapshots'/revision
            upstream = {entry['path']:entry['lfs']['oid'] for entry in read_json(metadata/f'provenance_{filename}_tree.json')
                        if entry['path'].endswith('.safetensors') and 'lfs' in entry}
            result['base_weights'][model] = {'revision':revision,'upstream_digests_verified':verify_files(snapshot,upstream)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--hub',type=Path,help='Local Hugging Face hub directory for optional private models')
    parser.add_argument('--metadata',type=Path,help='Directory containing pinned Hugging Face tree responses')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if (args.hub is None) != (args.metadata is None):
        parser.error('--hub and --metadata must be supplied together')
    report = verify(args.full,args.hub,args.metadata)
    text = json.dumps(report,indent=2)+'\n'
    if args.output:
        args.output.write_text(text,encoding='utf-8')
    print(text,end='')


if __name__ == '__main__':
    main()
