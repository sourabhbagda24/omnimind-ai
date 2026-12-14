"""Offline single-line English handwriting OCR using an official TrOCR checkpoint."""
import hashlib
import json
from pathlib import Path

MODEL_ID='microsoft/trocr-small-handwritten'
REVISION='b4648cf'


def hashes(path):
    out={}
    for p in sorted(path.iterdir()):
        if p.is_file() and p.name!='omni_manifest.json':
            with p.open('rb') as f: out[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
    return out


def prepare(path):
    import torch
    from packaging.version import Version
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    if Version(torch.__version__.split('+')[0])<Version('2.6.0'):
        raise RuntimeError('Use a current patched PyTorch version >= 2.6 for weights-only loading.')
    path=Path(path)
    if path.exists():
        verify(path); print('Existing TrOCR bundle verified:',path); return
    # The official repo contains .bin weights. Use PyTorch weights-only loader,
    # no remote custom model code; convert once to safetensors for local serving.
    processor=TrOCRProcessor.from_pretrained(MODEL_ID,revision=REVISION)
    model=VisionEncoderDecoderModel.from_pretrained(MODEL_ID,revision=REVISION,use_safetensors=False,weights_only=True,trust_remote_code=False)
    temp=path.with_name(path.name+'.partial')
    if temp.exists(): raise RuntimeError('Remove incomplete directory '+str(temp)+' and retry.')
    temp.mkdir(parents=True)
    processor.save_pretrained(temp)
    model.save_pretrained(temp,safe_serialization=True)
    (temp/'omni_manifest.json').write_text(json.dumps({'source':MODEL_ID,'revision':REVISION,'sha256':hashes(temp)},indent=2),encoding='utf-8')
    verify(temp); temp.rename(path); print('Prepared:',path)


def verify(path):
    path=Path(path)
    m=json.loads((path/'omni_manifest.json').read_text(encoding='utf-8'))
    if m.get('source')!=MODEL_ID or m.get('revision')!=REVISION or m['sha256']!=hashes(path):
        raise ValueError('TrOCR bundle failed integrity check.')
    if not any(p.suffix=='.safetensors' for p in path.iterdir()): raise ValueError('Missing safetensors model')


def load_local(path):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    verify(path)
    processor=TrOCRProcessor.from_pretrained(str(path),local_files_only=True)
    model=VisionEncoderDecoderModel.from_pretrained(str(path),local_files_only=True,use_safetensors=True,trust_remote_code=False)
    return processor,model.eval().cpu()


def recognize(image,processor,model):
    from .ocr_core import text_line_image
    return recognize_line(text_line_image(image), processor, model)


def recognize_line(line, processor, model):
    import torch
    with torch.inference_mode():
        px=processor(images=line,return_tensors='pt').pixel_values
        ids=model.generate(px,max_new_tokens=64,num_beams=1,do_sample=False)
    return processor.batch_decode(ids,skip_special_tokens=True)[0].strip()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('artifacts_trocr')); prepare(p.parse_args().output)
