"""Cloud-trained model lab mounted on the existing research/OCR application."""
import gc
import json
import logging
import os
import subprocess
import sys
from typing import Literal
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from .research_app import app, STATIC
from . import ocr_app
from .cloud_inference import ROOT, MODELS, metadata
from .vision import chart, png_data

log = logging.getLogger(__name__)

class CloudRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['qwen','vlm']
    a: int = Field(ge=0,le=19,strict=True)
    b: int = Field(ge=0,le=19,strict=True)
    compare: bool = False

@app.get('/cloud-lab',include_in_schema=False)
def page():
    return FileResponse(STATIC/'cloud_lab.html',headers={'Cache-Control':'no-store'})

@app.get('/api/cloud-lab/chart')
def image(a:int=0,b:int=0):
    if not (0<=a<=19 and 0<=b<=19):
        raise HTTPException(422,'Values must be in 0–19')
    return {'image':png_data(chart(a,b))}


def metric_set(m):
    return {k:v for k,v in m.items() if k!='examples' and isinstance(v,(int,float))}

@app.get('/api/cloud-lab/status')
def status():
    out={}
    for kind in MODELS:
        try:
            _, model, rev, r=metadata(kind)
            metrics={}
            for phase in ('before','after'):
                v=r[phase]
                metrics[phase]=metric_set(v) if kind=='qwen' else {k:metric_set(z) for k,z in v.items() if isinstance(z,dict)}
            out[kind]={'status':'adapter_files_present_not_yet_live_verified','model':model,'revision':rev,
                       'training_method':r.get('method'),'training_device':r.get('device'),
                       'peak_cuda_mib':r.get('peak_cuda_bytes',0)/1024**2,'gpu_evaluation':metrics,'scope':r.get('scope')}
            if kind=='vlm' and 'mismatched_image_control' in r:
                out[kind]['gpu_mismatched_image_control']=metric_set(r['mismatched_image_control'])
        except (OSError,ValueError,KeyError,TypeError) as exc:
            out[kind]={'status':'not_ready','detail':str(exc)}
    return out

@app.post('/api/cloud-lab/predict')
def predict(b:CloudRequest):
    try:
        metadata(b.kind)
    except (OSError,ValueError,KeyError) as exc:
        raise HTTPException(503,str(exc)) from exc
    if not ocr_app.SLOT.acquire(blocking=False):
        raise HTTPException(429,'Another model is running; retry afterwards.')
    try:
        # Free any cached TrOCR/sequence weights before launching a separate process.
        ocr_app.HEAVY=None
        ocr_app.HEAVY_NAME=None
        gc.collect()
        cmd=[sys.executable,'-m','omnimind.cloud_inference',b.kind,'--a',str(b.a),'--b',str(b.b)]
        if b.compare: cmd.append('--compare')
        env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUTF8':'1','TOKENIZERS_PARALLELISM':'false'}
        # Each request exits its model process, releasing memory even when switching model types.
        p=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
        if p.returncode!=0:
            log.error('Cloud model worker exited %s:\n%s\n%s',p.returncode,p.stdout[-3000:],p.stderr[-5000:])
            raise HTTPException(503,'CPU model worker failed. Check the VS Code server terminal for the exact error. No prediction was produced.')
        line=next((s for s in reversed(p.stdout.splitlines()) if s.startswith('OMNI_RESULT=')),None)
        if line is None:
            raise HTTPException(503,'Model worker did not return a prediction.')
        return json.loads(line.split('=',1)[1])
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504,'Model loading or generation timed out. Verify base-model download and available RAM.') from exc
    finally:
        ocr_app.SLOT.release()
