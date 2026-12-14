import numpy as np
import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient
from omnimind.ocr_core import ink_plane,column_regions,sequence_pixels,calculate,recognize_digits
from omnimind.sequence_ocr import CRNN,decode_ctc,save_bundle,load_bundle,infer_sequence
from omnimind.vision import png_data
from omnimind import ocr_app


def test_ctc_beam_sums_alignments_and_preserves_uncertainty():
    from omnimind.sequence_ocr import ALPHABET, aligned_confidence, prefix_beam

    probabilities = np.full((2, len(ALPHABET)+1), 1e-12)
    probabilities[:, :2] = (.6, .4)
    log_probs = np.log(probabilities)
    assert decode_ctc(probabilities.argmax(axis=1))[0] == ''
    assert prefix_beam(log_probs, width=4) == '0'
    assert aligned_confidence(log_probs, '0') == pytest.approx(.4)


def image(two=False,touching=False):
    im=Image.new('RGB',(280,140),'white'); d=ImageDraw.Draw(im)
    d.line([(30,20),(30,115)],fill='black',width=10)
    if two: d.line([(30 if touching else 110,20),(180,20),(150,115)],fill='black',width=10)
    return im


def test_columns():
    _,mask=ink_plane(image(True)); spans=column_regions(mask); assert len(spans)==2
    _,mask=ink_plane(image(True,True)); assert len(column_regions(mask))==1


@pytest.mark.parametrize('mode',['L','RGB'])
def test_sequence_shape(mode):
    a=sequence_pixels(image(True).convert(mode)); assert a.shape==(32,256) and a.max()>0.5 and a.min()==0


def test_reject_blank():
    with pytest.raises(ValueError): ink_plane(Image.new('RGB',(50,50),'white'))


@pytest.mark.parametrize('expr,expected',[('12+34=','46'),('6×7','42'),('8÷3','8/3'),('2+3*4','14'),('5-3*2','-1'),('00+07','7'),('4/2*3','6')])
def test_arithmetic(expr,expected): assert calculate(expr)['exact']==expected


@pytest.mark.parametrize('expr',['9/0','__import__("os")','2**9','5+','1e5+2','(1+2)*3','1+2=3','1234567+2','2//2'])
def test_bad_arithmetic(expr):
    with pytest.raises(ValueError): calculate(expr)


def test_ctc():
    assert decode_ctc([0,2,2,0,2,3,0],[.9]*7)[0]=='112'
    assert decode_ctc([0,0])[0]==''


def test_numeric_bundle(tmp_path):
    import torch
    torch.set_num_threads(2); model=CRNN().eval(); path=tmp_path/'seq'
    save_bundle(path,model,{'scope':'fixture','smoke_only':True}); other,_=load_bundle(path)
    x=torch.zeros(1,1,32,256)
    with torch.no_grad(): torch.testing.assert_close(model(x),other(x))
    p,s=infer_sequence(other,sequence_pixels(image())); assert isinstance(p,str) and 0<=s<=1
    (path/'report.json').write_text('{}')
    with pytest.raises(ValueError): load_bundle(path)


def test_recognition_policy(monkeypatch):
    def fake(name,pixels,weights):
        p=np.full((1,10),.001);p[0,4 if name=='cnn' else 5]=.991;return p
    monkeypatch.setattr('omnimind.ocr_core.prob28',fake)
    result=recognize_digits(image(True),{},'multi');assert not result['accepted'] and result['display']=='??'
    with pytest.raises(ValueError): recognize_digits(image(True),{},'single')


def test_routes_without_weights(monkeypatch,tmp_path):
    monkeypatch.setattr(ocr_app,'MNIST',tmp_path/'none');monkeypatch.setattr(ocr_app,'SEQUENCE',tmp_path/'none');monkeypatch.setattr(ocr_app,'TROCR',tmp_path/'none');monkeypatch.setattr(ocr_app,'OPT',tmp_path/'none');monkeypatch.setattr(ocr_app,'DIGITS_CACHE',None)
    c=TestClient(ocr_app.app)
    assert c.get('/').status_code==200
    assert 'Handwriting' in c.get('/ocr').text
    assert c.get('/api/ocr/status').json()['digit']=='not_prepared'
    assert c.get('/api/ocr/benchmarks').json()['mnist'] is None
    assert c.post('/api/ocr/recognize',json={'mode':'single','image':png_data(image())}).status_code==503
    assert c.post('/api/ocr/calculate',json={'expression':'12+34='}).json()['exact']=='46'
    assert c.post('/api/ocr/calculate',json={'expression':'1/0'}).status_code==422


def test_routes_with_fixture(monkeypatch):
    monkeypatch.setattr(ocr_app,'digit_bundle',lambda:({},{}))
    def fake(name,pixels,weights):
        p=np.full((1,10),.001);p[0,0]=.991;return p
    monkeypatch.setattr('omnimind.ocr_core.prob28',fake)
    c=TestClient(ocr_app.app)
    r=c.post('/api/ocr/recognize',json={'mode':'multi','image':png_data(image(True))}); assert r.status_code==200 and r.json()['prediction']=='00'
    r=c.post('/api/vision28/predict',json={'image':png_data(image())}); assert r.status_code==200 and r.json()['prediction']==0
    assert c.post('/api/ocr/recognize',json={'mode':'single','image':png_data(image(True))}).status_code==422
    assert c.post('/api/ocr/recognize',json={'mode':'single','image':'bad'}).status_code==422


def test_sequence_and_equation_routes(monkeypatch):
    monkeypatch.setattr(ocr_app,'heavy_bundle',lambda n:(object(),{}))
    monkeypatch.setattr('omnimind.sequence_ocr.infer_sequence',lambda model,pixels:('12+34=',.9))
    c=TestClient(ocr_app.app); img=png_data(image(True))
    r=c.post('/api/ocr/recognize',json={'mode':'equation','image':img}).json()
    assert r['candidate']=='12+34=' and r['requires_confirmation'] and 'exact' not in r
    r=c.post('/api/ocr/recognize',json={'mode':'sequence','image':img}).json()
    assert not r['accepted'] and r['prediction'] is None
    monkeypatch.setattr('omnimind.sequence_ocr.infer_sequence',lambda model,pixels:('0047',.9))
    assert c.post('/api/ocr/recognize',json={'mode':'sequence','image':img}).json()['prediction']=='0047'
    monkeypatch.setattr('omnimind.sequence_ocr.infer_sequence',lambda model,pixels:('0047',.3))
    assert not c.post('/api/ocr/recognize',json={'mode':'sequence','image':img}).json()['accepted']


def test_text_route(monkeypatch):
    monkeypatch.setattr(ocr_app,'heavy_bundle',lambda n:(object(),object()))
    monkeypatch.setattr('omnimind.text_ocr.recognize_line',lambda line,processor,model:'Hello world')
    r=TestClient(ocr_app.app).post('/api/ocr/recognize',json={'mode':'text','image':png_data(image())}).json()
    assert r['candidate']=='Hello world' and r['prediction'] is None and not r['accepted']


def test_smoke_sequence_cannot_serve(monkeypatch,tmp_path):
    path=tmp_path/'seq';save_bundle(path,CRNN(),{'smoke_only':True})
    monkeypatch.setattr(ocr_app,'SEQUENCE',path);monkeypatch.setattr(ocr_app,'HEAVY',None);monkeypatch.setattr(ocr_app,'HEAVY_NAME',None)
    r=TestClient(ocr_app.app).post('/api/ocr/recognize',json={'mode':'sequence','image':png_data(image())})
    assert r.status_code==503
