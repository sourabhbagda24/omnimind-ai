"""New research lab routes on the existing OCR application."""
import os,threading
from functools import lru_cache
from pathlib import Path
from typing import Literal
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,ConfigDict,Field,model_validator
from .ocr_app import app,STATIC,digit_bundle,SLOT
from .research_v4 import load_bundle,generate,target,display,student_probs,route
from .vision import decode_image
from .vision28 import preprocess28,prob28

ROOT=Path(__file__).resolve().parents[1]
LANG=Path(os.getenv('OMNI_LANGUAGE_V4_DIR',str(ROOT/'artifacts_language_v4')))
VISION=Path(os.getenv('OMNI_VISION_V4_DIR',str(ROOT/'artifacts_vision_v4')))

@lru_cache(maxsize=2)
def bundle(path):
    try: a,r=load_bundle(path)
    except (OSError,ValueError,KeyError) as e: raise HTTPException(503,'Research model not available or failed integrity verification. Run setup_research.bat.') from e
    if r.get('smoke_only'): raise HTTPException(503,'Smoke-only artifact cannot be served.')
    return a,r

class Reason(BaseModel):
    model_config=ConfigDict(extra='forbid')
    a:int=Field(ge=0,le=99,strict=True); b:int=Field(ge=0,le=99,strict=True)
    task:Literal['sum','max','parity','report']='sum'

class Vision(BaseModel):
    model_config=ConfigDict(extra='forbid')
    sample_id:int|None=Field(default=None,ge=0,lt=20,strict=True)
    image:str|None=Field(default=None,max_length=1_000_000)
    @model_validator(mode='after')
    def exactly_one(self):
        if (self.sample_id is None)==(self.image is None): raise ValueError('Supply one sample_id or one image.')
        return self

@app.get('/research-lab',include_in_schema=False)
def page(): return FileResponse(STATIC/'research_v4.html',headers={'Cache-Control':'no-store'})

@app.get('/api/research-v4/benchmarks')
def benchmarks():
    out={}
    for name,path in [('language',LANG),('vision',VISION)]:
        try: out[name]=bundle(path)[1]
        except HTTPException: out[name]=None
    return out

@app.post('/api/research-v4/reason')
def reason(b:Reason):
    weights,_=bundle(LANG); expected=target(b.task,b.a,b.b); out={}
    for prefix in ('base','tuned'):
        w={k[len(prefix)+1:]:v for k,v in weights.items() if k.startswith(prefix+'_')}; ids=generate(b.task,b.a,b.b,w)
        out[prefix]={'generated':display(b.task,ids),'exact_match':ids==expected}
    return {**out,'expected':display(b.task,expected),'scope':'Report is generated from verified facts; other tasks are neural predictions.'}

@app.post('/api/research-v4/vision')
def vision(b:Vision):
    a,r=bundle(VISION); label=None
    if b.sample_id is not None:
        if b.sample_id>=len(a['example_images']): raise HTTPException(422,'Sample not present.')
        x=a['example_images'][b.sample_id]; label=int(a['example_labels'][b.sample_id])
    else:
        try: x=preprocess28(decode_image(b.image))
        except ValueError as e: raise HTTPException(422,str(e)) from e
    if not SLOT.acquire(blocking=False): raise HTTPException(429,'OCR busy; retry.')
    try:
        ta,_=digit_bundle(); cache={}
        def get(n):
            if n not in cache: cache[n]=prob28(n,x,ta)[0]
            return cache[n]
        # In the live comparison all models run; DQN routing itself invokes models lazily.
        p,path,cost=route(x,a,lambda:get('svm'),lambda:get('cnn'),'dqn' if bool(a['policy_dqn']) else 'threshold',float(a['threshold']))
        probs={'student_fp32':student_probs(x,a)[0],'student_int8':student_probs(x,a,True)[0],'cnn':get('cnn'),'svm':get('svm'),'selected_router':p}
        return {'pixels':x.tolist(),'label':label,'models':{k:{'prediction':int(v.argmax()),'score':float(v.max())} for k,v in probs.items()},'router':{'policy':r['routing']['selected_policy'],'path':path,'simulated_cost':cost},'scope':'Research comparison only; OCR acceptance policy remains separate.'}
    finally: SLOT.release()
