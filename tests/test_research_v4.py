import json
from pathlib import Path
import numpy as np
import pytest
from omnimind.research_v4 import prompt,target,display,features,route,student_logits
from research.train_language_v4 import split,arrays
from fastapi.testclient import TestClient
from omnimind.research_app import app

@pytest.mark.parametrize('a,b',[(0,0),(4,9),(99,99),(20,99),(17,2)])
def test_encoding(a,b):
    assert display('sum',target('sum',a,b))==str(a+b)
    assert display('max',target('max',a,b))==str(max(a,b))
    assert display('parity',target('parity',a,b))==('odd' if (a+b)%2 else 'even')
    assert display('report',target('report',a,b))==f'total {a+b}, largest {max(a,b)}, parity '+('odd' if (a+b)%2 else 'even')
    x,y=arrays([(a,b)],['sum','max','parity','report']); assert x.shape==y.shape==(4,24)

def test_split():
    original=json.loads(Path('artifacts/language_report.json').read_text(encoding='utf-8'));parts=split(42,200,original);s=[{tuple(sorted(p)) for p in part} for part in parts]
    assert all(not (s[i]&s[j]) for i in range(4) for j in range(i+1,4))

def test_features():
    assert features(np.ones((2,28,28),np.float32)).shape==(2,196)
    assert features(np.ones((28,28),np.float32)).max()==1

def test_router_lazy():
    a={'q1':np.zeros((24,196),np.int8),'q2':np.zeros((10,24),np.int8),'b1':np.zeros(24,np.float32),'b2':np.r_[10.,np.zeros(9)].astype(np.float32),'scale1':np.ones(24,np.float32),'scale2':np.ones(10,np.float32),'temp_int8':np.array(1.)}
    def fail(): raise AssertionError('Unnecessary expensive call')
    p,path,c=route(np.zeros((28,28)),a,fail,fail,'threshold',.9);assert p.argmax()==0 and path==['int8'] and c==.03

def test_api():
    c=TestClient(app);assert c.get('/research-lab').status_code==200;assert c.get('/api/research-v4/benchmarks').status_code==200;assert c.get('/ocr').status_code==200
    assert c.post('/api/research-v4/reason',json={'a':100,'b':1}).status_code==422
    assert c.post('/api/research-v4/vision',json={}).status_code==422
