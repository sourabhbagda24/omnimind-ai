"""Consolidated OCR entrypoint. Preserves the original research app and routes."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,ConfigDict,Field
from .app import app,STATIC
from .vision import decode_image
from .vision28 import load_bundle as load_digits
from .ocr_core import recognize_digits,sequence_pixels,calculate

ROOT=Path(__file__).resolve().parents[1]
MNIST=Path(os.getenv('OMNI_MNIST_DIR',str(ROOT/'artifacts_mnist28')))
SEQUENCE=Path(os.getenv('OMNI_SEQUENCE_DIR',str(ROOT/'artifacts_sequence')))
TROCR=Path(os.getenv('OMNI_TROCR_DIR',str(ROOT/'artifacts_trocr')))
OPT=Path(os.getenv('OMNI_OPT_DIR',str(ROOT/'artifacts_optimization')))
# One OCR inference at a time; keep only one heavyweight model resident.
SLOT=threading.Lock()
DIGITS_CACHE=None
HEAVY_NAME=None
HEAVY=None


def digit_bundle():
    global DIGITS_CACHE
    if DIGITS_CACHE is None: DIGITS_CACHE=load_digits(MNIST)
    return DIGITS_CACHE


def heavy_bundle(name):
    global HEAVY,HEAVY_NAME
    if HEAVY_NAME!=name or HEAVY is None:
        HEAVY=None; HEAVY_NAME=None
        import gc; gc.collect()
        import torch
        torch.set_num_threads(2)
        if name=='sequence':
            from .sequence_ocr import load_bundle
            model,report=load_bundle(SEQUENCE)
            if report.get('smoke_only'):
                raise ValueError('Smoke-only sequence weights cannot be served. Train MNIST sequence model.')
            HEAVY=(model,report)
        else:
            from .text_ocr import load_local
            HEAVY=load_local(TROCR)
        HEAVY_NAME=name
    return HEAVY


def report(path):
    m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if set(m['sha256'])!={'weights.npz','report.json'}: raise ValueError('Invalid manifest')
    raw=(path/'report.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=m['sha256']['report.json']: raise ValueError('Report checksum mismatch')
    return json.loads(raw)


def state(path,marker='manifest.json'):
    return 'files_present_not_yet_loaded' if (path/marker).is_file() else 'not_prepared'


class OCRRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    image:str=Field(max_length=1_000_000)
    mode:Literal['single','multi','sequence','equation','text']='single'


class OldRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    image:str=Field(max_length=1_000_000)


class MathRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    expression:str=Field(min_length=1,max_length=80)


@app.get('/ocr',include_in_schema=False)
@app.get('/vision28',include_in_schema=False)
def ocr_page():
    return FileResponse(STATIC/'ocr.html',headers={'Cache-Control':'no-store'})


@app.get('/api/ocr/status')
def status():
    return {'digit':state(MNIST),'sequence':state(SEQUENCE),'text':state(TROCR,'omni_manifest.json'),
            'optimization':'report_present' if (OPT/'report.json').is_file() else 'not_run',
            'loaded_heavy_model':HEAVY_NAME,'mode':'CPU local OCR'}


@app.get('/api/ocr/benchmarks')
def benchmarks():
    result={}
    for n,p in [('mnist',MNIST),('sequence',SEQUENCE)]:
        try: result[n]=report(p)
        except (OSError,ValueError,KeyError): result[n]=None
    try:
        result['optimization']=json.loads((OPT/'report.json').read_text(encoding='utf-8'))
    except (OSError,ValueError): result['optimization']=None
    return result


@app.get('/api/vision28/benchmark')
def old_benchmark():
    try: return report(MNIST)
    except (OSError,ValueError,KeyError): raise HTTPException(503,'MNIST bundle not prepared or invalid.')


@app.post('/api/ocr/calculate')
def solve(body:MathRequest):
    try: return calculate(body.expression)
    except ValueError as e: raise HTTPException(422,str(e)) from e


def run_ocr(body):
    if not SLOT.acquire(blocking=False): raise HTTPException(429,'OCR busy. Retry after the active request.')
    start=time.perf_counter()
    try:
        try: image=decode_image(body.image)
        except ValueError as e: raise HTTPException(422,str(e)) from e
        if body.mode in ('single','multi'):
            try: a,_=digit_bundle()
            except (OSError,ValueError,KeyError) as e: raise HTTPException(503,'MNIST bundle not prepared or invalid. Run setup.') from e
            try: out=recognize_digits(image,a,body.mode)
            except ValueError as e: raise HTTPException(422,str(e)) from e
        elif body.mode in ('sequence','equation'):
            try: pixels=sequence_pixels(image)
            except ValueError as e: raise HTTPException(422,str(e)) from e
            try: model,_=heavy_bundle('sequence')
            except (OSError,ValueError,KeyError,ImportError,RuntimeError) as e: raise HTTPException(503,'Sequence model not ready. Run sequence training and check dependencies.') from e
            from .sequence_ocr import infer_sequence
            candidate,score=infer_sequence(model,pixels)
            valid=bool(candidate) and (candidate.isascii() and candidate.isdigit() and len(candidate)<=8 if body.mode=='sequence' else True)
            if body.mode=='equation':
                try: calculate(candidate)
                except ValueError: valid=False
            accepted=bool(valid and score>=.75)
            out={'candidate':candidate,'prediction':candidate if accepted else None,'accepted':accepted,
                 'score':score,'warning':'Uncalibrated minimum CTC character score; trained on synthetic strings. Always verify.'}
            if body.mode=='equation': out['requires_confirmation']=True
        else:
            from .ocr_core import text_line_image
            try: line = text_line_image(image)
            except ValueError as e: raise HTTPException(422,str(e)) from e
            try: processor,model=heavy_bundle('text')
            except (OSError,ValueError,KeyError,ImportError,RuntimeError) as e: raise HTTPException(503,'TrOCR not prepared or unavailable. Run the optional text setup.') from e
            from .text_ocr import recognize_line
            candidate=recognize_line(line,processor,model)
            out={'candidate':candidate,'prediction':None,'accepted':False,'score':None,
                 'warning':'Pretrained English single-line OCR; manual verification required. No confidence guarantee.'}
        return {**out,'mode':body.mode,'latency_ms':round((time.perf_counter()-start)*1000,2)}
    finally: SLOT.release()


@app.post('/api/ocr/recognize')
def recognize(body:OCRRequest):
    return run_ocr(body)


@app.post('/api/vision28/predict')
def old_predict(body:OldRequest):
    result=run_ocr(OCRRequest(image=body.image,mode='single')); d=result['digits'][0]
    return {**d,'latency_ms':result['latency_ms'],'warning':result['warning']}
