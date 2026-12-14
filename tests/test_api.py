import pytest
from fastapi.testclient import TestClient
from omnimind.app import app
from omnimind.vision import chart,png_data
from PIL import Image
c=TestClient(app)
@pytest.mark.parametrize('url',['/','/api/health','/api/metrics','/api/benchmark','/api/registry','/api/examples','/docs','/openapi.json','/static/app.js','/static/style.css'])
def test_get(url):
    r=c.get(url); assert r.status_code==200; assert r.headers['x-content-type-options']=='nosniff'
@pytest.mark.parametrize('model',['logistic','svm','cnn','student','int8','adaptive'])
def test_inference(model):
    r=c.post('/api/predict',json={'sample_id':0,'model':model}); assert r.status_code==200; d=r.json(); assert len(d['comparisons'])==6; assert len(d['probabilities'])==10; assert d['label'] is not None; assert len(d['occlusion'])==8
@pytest.mark.parametrize('body',[{}, {'sample_id':1,'pixels':[1]*64},{'pixels':[0]*63},{'pixels':[2]*64},{'pixels':[0]*64},{'sample_id':1,'model':'bogus'},{'sample_id':-1},{'sample_id':1,'other':True},{'image':'not-base64'},{'image':'data:image/gif;base64,R0lGODlh'},{'image':png_data(Image.new('RGB',(50,50),'white'))}])
def test_invalid(body): assert c.post('/api/predict',json=body).status_code==422
@pytest.mark.parametrize('task',['sum','max','parity','report'])
def test_reason(task):
    d=c.post('/api/reason',json={'a':5,'b':8,'task':task}).json(); assert d['verified']=={'sum':13,'largest':8,'parity':'odd'}; assert 'exact_match' in d['adapted']
@pytest.mark.parametrize('a,b',[(0,0),(19,19),(3,7),(0,19)])
def test_chart(a,b):
    r=c.get(f'/api/chart/example?a={a}&b={b}'); assert r.status_code==200; d=c.post('/api/chart/reason',json={'image':r.json()['image']}); assert d.status_code==200; assert d.json()['verified']['sum']==a+b
@pytest.mark.parametrize('body',[{'a':20,'b':1},{'a':-1,'b':1},{'a':1.5,'b':1},{'a':'1','b':2},{'a':0,'b':0,'task':'unknown'}])
def test_reason_invalid(body): assert c.post('/api/reason',json=body).status_code==422
def test_large_body(): assert c.post('/api/predict',content=b'x'*1_200_000,headers={'content-type':'application/json'}).status_code==413
def test_no_cache(): assert c.get('/api/benchmark').headers['cache-control']=='no-store'
def test_no_training_api(): assert c.post('/api/train',json={}).status_code==404
def test_bad_chart(): assert c.post('/api/chart/reason',json={'image':png_data(Image.new('RGB',(256,192),'white'))}).status_code==422
def test_sample_missing(): assert c.post('/api/predict',json={'sample_id':9999}).status_code==404
def test_no_explanation(): assert c.post('/api/predict',json={'sample_id':0,'explain':False}).json()['occlusion'] is None
