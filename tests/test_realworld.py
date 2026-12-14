"""Offline regression tests. Model stubs are labelled as such; no claims about pretrained accuracy."""
import base64,io,json,hashlib
import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace
from omnimind.realworld_core import (decode_upload,image_from_bytes,ocr_lines,extract_pages,chunks,bm25,retrieve,qa_metrics,char_error,route_state,learn_bandit)
from omnimind.realworld_worker import classify,load_classifier,run,ROOT,ART
from research.evaluate_realworld import iou,detection_metrics
from research.realworld_finetune import score

def png():
    f=io.BytesIO(); Image.new('RGB',(48,24),'white').save(f,'PNG'); return f.getvalue()

def pdf(text=None):
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject,NameObject,DecodedStreamObject
    w=PdfWriter(); p=w.add_blank_page(width=200,height=180)
    if text:
        font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
        p[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):w._add_object(font)})})
        stream=DecodedStreamObject(); stream.set_data(('BT /F1 10 Tf 15 100 Td ('+text+') Tj ET').encode()); p[NameObject('/Contents')]=w._add_object(stream)
    f=io.BytesIO(); w.write(f); return f.getvalue()

def test_file_roundtrip(): assert decode_upload(base64.b64encode(png()).decode())==png()
@pytest.mark.parametrize('bad',['','not base64','a==='])
def test_bad_file(bad):
    with pytest.raises(ValueError): decode_upload(bad)

def test_image(): assert image_from_bytes(png()).size==(48,24)
def test_non_image():
    with pytest.raises(ValueError): image_from_bytes(b'abc')

def test_alpha_composite():
    f=io.BytesIO(); Image.new('RGBA',(3,3),(0,0,0,0)).save(f,'PNG'); assert image_from_bytes(f.getvalue()).getpixel((0,0))==(255,255,255)

def test_pdf_real_text():
    pages=extract_pages(pdf('The real document contains a reference number ABC123.'),'test.pdf',lambda:pytest.fail('Embedded text must not invoke OCR'))
    assert pages[0]['method']=='embedded PDF text' and 'ABC123' in pages[0]['text']

def test_scanned_pdf_stub():
    def factory():
        return lambda im: SimpleNamespace(txts=('printed line',),boxes=np.array([[[0,0],[8,0],[8,4],[0,4]]]),scores=(.8,))
    rows=extract_pages(pdf(),'scan.pdf',factory); assert rows[0]['method']=='printed OCR' and rows[0]['text']=='printed line'

def test_ocr_empty_stub(): assert ocr_lines(Image.new('RGB',(10,10)),lambda _:SimpleNamespace(txts=None,boxes=None,scores=None))==[]
def test_text_file(): assert extract_pages(b'Hello, world','sample.txt',None)[0]['text']=='Hello, world'
def test_chunk_page_references():
    rows=chunks([{'page':4,'text':' '.join(['word']*300)}]); assert len(rows)==3 and all(x['page']==4 for x in rows)

def test_retrieval():
    docs=[{'id':1,'page':1,'text':'London is in England'},{'id':2,'page':2,'text':'The invoice total is 500 dollars'}]
    assert retrieve('invoice total',docs)[0]['id']==2
    assert retrieve('volcanoes',docs)==[]

def test_hybrid_semantic_stub():
    docs=[{'id':1,'page':2,'text':'Car'},{'id':2,'page':4,'text':'Finance'}]
    assert retrieve('automobile',docs,np.array([[1.,0],[1.,0],[0,1.]]))[0]['page']==2

def test_metrics(): assert qa_metrics('The Eiffel Tower',['Eiffel Tower'])=={'exact':1.,'f1':1.}; assert char_error('cat','cut')==pytest.approx(1/3)
def test_numeric_chart_metric(): assert score('100',['102'],'chartqa')['relaxed']==1

def test_router_uses_measured_cost():
    rows=[{'question':'What is it?','context':'short','actions':{'extractive':{'f1':.8,'seconds':.1},'qwen':{'f1':.8,'seconds':10}}}]
    assert learn_bandit(rows)[route_state('What is it?','short')]=='extractive'

def test_detection_metric():
    assert iou([0,0,10,10],[0,0,10,10])==1
    p=[{'label':'cat','box':[0,0,10,10],'score':.9}]; g=[{'label':'cat','box':[0,0,10,10]}]; assert detection_metrics(p,g)['precision']==1

def test_wine_real_data():
    if not (ART/'wine'/'manifest.json').is_file(): pytest.skip('Run realworld_train --task wine first')
    _,r=load_classifier('wine'); out=classify('wine',','.join(map(str,r['example_features']))); assert set(out['predictions'])=={'logistic','mlp'}; assert r['train']==133 and r['test']==45
    assert all(abs(sum(x['scores'].values())-1)<1e-6 for x in out['predictions'].values())

def test_manifest_rejects_corruption(tmp_path,monkeypatch):
    import omnimind.realworld_worker as w
    monkeypatch.setattr(w,'ART',tmp_path); d=tmp_path/'wine'; d.mkdir(); (d/'weights.npz').write_bytes(b'bad'); (d/'report.json').write_text('{}'); (d/'manifest.json').write_text(json.dumps({'weights.npz':'wrong','report.json':'wrong'}))
    with pytest.raises(ValueError,match='checksum'): w.load_classifier('wine')


def test_news_export_roundtrips_numpy_values_and_preserves_valid_bundle(tmp_path, monkeypatch):
    from omnimind import realworld_worker as worker
    from research.realworld_train import save

    monkeypatch.setattr(worker, 'ART', tmp_path)
    weights = {'idf': np.array([1], dtype=np.float32),
               'w': np.array([[0], [1]], dtype=np.float32), 'b': np.zeros(2)}
    report = {'dataset': 'test fixture', 'scope': 'serialization fixture',
              'vocabulary': {'space': np.int64(0)}, 'classes': np.array(['cars', 'space']),
              'metrics': {'score': np.float32(.75), 'matrix': np.array([[1, 0], [0, 1]])}}
    save('news', weights, report, tmp_path)
    _, loaded = worker.load_classifier('news')
    assert loaded['metrics'] == {'score': .75, 'matrix': [[1, 0], [0, 1]]}
    assert worker.classify('news', 'space')['predictions']['tfidf_logistic']['label'] == 'space'

    with pytest.raises(TypeError, match='not JSON serializable'):
        save('news', {**weights, 'w': np.zeros((2, 1))}, {**report, 'invalid': object()}, tmp_path)
    assert worker.classify('news', 'space')['predictions']['tfidf_logistic']['label'] == 'space'

def test_ocr_file_required():
    with pytest.raises(ValueError): run({'task':'ocr'})

def test_real_pdf_worker():
    r=run({'task':'ocr','filename':'a.pdf','file':base64.b64encode(pdf('Contract reference ABC123 is approved.')).decode()}); assert 'ABC123' in r['text']


def test_integrated_navigation_and_favicon():
    from fastapi.testclient import TestClient
    from omnimind.realworld_app import app

    with TestClient(app) as client:
        workspaces = client.get('/api/workspaces').json()
        assert set(workspaces) == {'/ocr', '/research-lab', '/cloud-lab', '/real-world'}
        for path in workspaces:
            assert client.get(path).status_code == 200
        assert client.get('/favicon.ico').headers['content-type'] == 'image/svg+xml'


def test_stream_envelope_and_worker_error(tmp_path, monkeypatch):
    import tempfile
    from fastapi.testclient import TestClient
    from omnimind.realworld_app import app

    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    with TestClient(app) as client:
        response = client.post('/real-world/api/stream', json={'task':'ocr'})
        assert response.headers['content-type'].startswith('application/x-ndjson')
        events = [json.loads(line) for line in response.text.splitlines()]
        assert events[0]['type'] == 'status'
        assert events[-1]['type'] == 'error' and events[-1]['data']['status'] == 422
        assert 'Upload PDF' in events[-1]['data']['detail']
        if (ART/'wine'/'manifest.json').is_file():
            _, report = load_classifier('wine')
            response = client.post('/real-world/api/stream', json={
                'task':'wine','text':','.join(map(str,report['example_features'])),
            })
            actual = json.loads(response.text)
            assert actual['type'] == 'result' and actual['data']['ok']


def test_adapter_archive_rejects_escaping_entries(tmp_path):
    from zipfile import ZipFile
    from scripts.import_realworld_adapter import import_run

    archive = tmp_path/'bad.zip'
    with ZipFile(archive, 'w') as file:
        file.writestr('chartqa/../../../outside.txt', 'unexpected')
    with pytest.raises(ValueError, match='Unexpected archive member'):
        import_run(archive, 'chartqa', tmp_path/'runs')
    assert not (tmp_path/'outside.txt').exists()
    assert not (tmp_path/'runs'/'chartqa').exists()


def test_model_timeouts_release_slot(tmp_path, monkeypatch):
    import sys
    import tempfile

    from fastapi.testclient import TestClient
    from omnimind import realworld_app as web

    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    monkeypatch.setattr(web,'WORKER_TIMEOUT',0.5)
    monkeypatch.setattr(web,'worker_command',lambda *args: [sys.executable,'-c','import time; time.sleep(30)'])
    with TestClient(web.app) as client:
        assert client.post('/real-world/api/run',json={'task':'ocr'}).status_code==504
        response = client.post('/real-world/api/stream',json={'task':'ocr'})
        frames = [json.loads(line) for line in response.text.splitlines()]
        assert [frame['type'] for frame in frames]==['status','error']
        assert frames[-1]['data']['status']==504
    assert not list(tmp_path.iterdir())


def test_repeat_cache_routes_and_artifact_invalidation(tmp_path, monkeypatch):
    from collections import OrderedDict
    from types import SimpleNamespace

    from fastapi.testclient import TestClient
    from omnimind import realworld_app as web

    monkeypatch.setenv('OMNI_REPEAT_CACHE','1')
    monkeypatch.setattr(web, 'run_root', lambda:tmp_path)
    monkeypatch.setattr(web, 'repeat_cache', OrderedDict())
    adapter=tmp_path/'squad'/'adapter'
    adapter.mkdir(parents=True)
    artifact=adapter/'adapter_model.safetensors'
    artifact.write_bytes(b'first')
    (adapter.parent/'evaluation.json').write_text('{}')
    body={'task':'qa','backend':'squad','text':'The answer is six.','question':'How many?'}
    local=SimpleNamespace(client=SimpleNamespace(host='127.0.0.1'))
    public=SimpleNamespace(client=SimpleNamespace(host='192.0.2.1'))
    job=web.Job(**body)
    key=web.repeat_key(job,local)
    assert key is not None
    assert web.repeat_key(job,public) is None
    assert web.repeat_key(web.Job(**{**body,'question':'Who?'}),local)!=key

    answer={'ok':True,'result':{'answer':'six'},'worker_elapsed_ms':100}
    web.remember_response(key,answer)
    with TestClient(web.app,client=('127.0.0.1',12345)) as client:
        payload=client.post('/real-world/api/run',json=body).json()
        assert payload['cache_hit'] and payload['result']==answer['result']
        events=[json.loads(line) for line in client.post('/real-world/api/stream',json=body).text.splitlines()]
        assert [event['type'] for event in events]==['status','result']
        assert events[-1]['data']['cache_hit'] and events[-1]['data']['worker_elapsed_ms']==0
    created, saved=web.repeat_cache[key]
    web.repeat_cache[key]=(created-web.REPEAT_CACHE_TTL,saved)
    assert web.cached_response(key) is None
    artifact.write_bytes(b'new content')
    assert web.repeat_key(job,local)!=key

def test_api_mount():
    from fastapi.testclient import TestClient
    from omnimind.realworld_app import app
    c=TestClient(app); assert c.get('/').status_code==200; assert c.get('/api/health').status_code==200; assert c.get('/real-world').status_code==200; assert c.get('/real-world/ui.js').status_code==200; assert c.get('/cloud-lab').status_code==200; assert c.get('/real-world/api/status').status_code==200; assert c.post('/real-world/api/run',json={'task':'invalid'}).status_code==422

def test_api_real_worker():
    from fastapi.testclient import TestClient
    from omnimind.realworld_app import app
    c=TestClient(app); r=c.post('/real-world/api/run',json={'task':'ocr','filename':'memo.txt','file':base64.b64encode(b'Actual text content from local file').decode()}); assert r.status_code==200,r.text; assert 'Actual text content' in r.json()['result']['text']

def test_api_body_limit():
    from fastapi.testclient import TestClient
    from omnimind.realworld_app import app
    r=TestClient(app).post('/real-world/api/run',content=b'x'*(12*1024*1024+1)); assert r.status_code==413

def test_chart_numeric_decimal_not_dropped(): assert score('12',['1.2'],'chartqa')['exact']==0 and score('12',['1.2'],'chartqa')['relaxed']==0

def test_missing_real_adapter(tmp_path,monkeypatch):
    import omnimind.realworld_worker as w
    monkeypatch.setattr(w,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='adapter first'): w.check_adapter('squad',w.QWEN,w.QREV)
