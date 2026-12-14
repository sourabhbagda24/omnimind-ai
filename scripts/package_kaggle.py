"""Build a private Kaggle script kernel from only the required project source."""

import argparse
import base64
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    'omnimind/__init__.py','omnimind/adapter_store.py','omnimind/realworld_core.py',
    'omnimind/realworld_worker.py','research/__init__.py','research/realworld_finetune.py',
)


def package(output, account, task, image_edge):
    output.mkdir(parents=True,exist_ok=False)
    content = io.BytesIO()
    with zipfile.ZipFile(content,'w',zipfile.ZIP_DEFLATED) as bundle:
        for name in SOURCES:
            bundle.write(ROOT/name,name)
    payload = base64.b64encode(content.getvalue()).decode('ascii')
    (output/'train.py').write_text(f'''import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

source = Path('/kaggle/working/omnimind-source')
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as bundle:
    bundle.extractall(source)
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.6', 'peft==0.18.1', 'accelerate>=1.5,<2', 'datasets>=3.2,<4',
    'huggingface-hub>=0.34,<1', 'sentencepiece==0.2.1', 'safetensors>=0.5,<1'])
subprocess.check_call([sys.executable, '-m', 'research.realworld_finetune',
    '--task', {task!r}, '--image-edge', {str(image_edge)!r}, '--epochs', '2', '--train', '600',
    '--validation', '60', '--test', '100', '--output', '/kaggle/working/{task}'], cwd=source)
''',encoding='utf-8')
    metadata = {'id':f'{account}/omnimind-{task}-t4','title':f'OmniMind {task} T4',
                'code_file':'train.py','language':'python','kernel_type':'script','is_private':True,
                'enable_gpu':True,'enable_internet':True,'machine_shape':'NvidiaTeslaT4',
                'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    (output/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('account', help='Your Kaggle username')
    parser.add_argument('output',type=Path)
    parser.add_argument('--task',choices=('textvqa','chartqa'),default='textvqa')
    parser.add_argument('--image-edge',type=int,choices=(512,768,1024),default=768)
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.account):
        parser.error('Supply your Kaggle username, not a URL or secret.')
    package(args.output,args.account,args.task,args.image_edge)


if __name__ == '__main__':
    main()
