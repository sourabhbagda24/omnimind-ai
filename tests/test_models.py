import json
from pathlib import Path
import numpy as np
import pytest
from omnimind.app import A,H,LANG,VREPORT,LREPORT
from omnimind.models import MODELS,probabilities,predict,quant_linear,occlusion
from omnimind.language import evaluate_text,generate,decode,forward,prompt,target
from omnimind.vision import chart,read_chart,decode_image,png_data,preprocess
from PIL import Image,ImageDraw


def test_exported_random_forest_matches_sklearn_after_numeric_reload(tmp_path):
    from sklearn.datasets import load_digits
    from sklearn.ensemble import RandomForestClassifier
    from research.train_vision import export_forest

    digits = load_digits()
    rows = digits.data.astype(np.float32) / 16
    forest = RandomForestClassifier(n_estimators=4, max_depth=4, random_state=42)
    forest.fit(rows[:150], digits.target[:150])
    path = tmp_path/'random_forest.npz'
    np.savez_compressed(path, **export_forest(forest))
    with np.load(path, allow_pickle=False) as bundle:
        actual = probabilities('random_forest', rows[150:180], bundle)
    np.testing.assert_allclose(actual, forest.predict_proba(rows[150:180]))
@pytest.mark.parametrize('model',MODELS)
@pytest.mark.parametrize('idx',[0,1,2,3,4,5,6,7,8,9])
def test_prediction(model,idx):
    p,path,cost=predict(model,H['images'][idx],A); assert p.shape==(10,); assert np.isfinite(p).all(); assert (p>=0).all(); assert p.sum()==pytest.approx(1,abs=1e-6); assert path
    if model=='adaptive': assert path[0]=='int8'; assert any(abs(cost-c)<1e-6 for c in (.03,.08,.17,.22))
@pytest.mark.parametrize('model',['logistic','svm','cnn','student','int8'])
def test_accuracy_reproduced(model):
    p=probabilities(model,H['images'],A); acc=(p.argmax(1)==H['labels']).mean(); assert acc==pytest.approx(VREPORT['models'][model]['accuracy'],abs=1e-9)
def test_rl_reproduction():
    preds=[predict('adaptive',x,A) for x in H['images']]; assert np.mean([p[0].argmax()==y for p,y in zip(preds,H['labels'])])==pytest.approx(VREPORT['models']['adaptive']['accuracy']); assert np.mean([p[2] for p in preds])==pytest.approx(VREPORT['routing']['learned']['mean_cost'])
def test_data_splits():
    tr=set(H['train_indices']); va=set(H['validation_indices']); te=set(H['source_indices']); assert not (tr&va or tr&te or va&te); assert len(tr|va|te)==1797; assert len(te)==360
@pytest.mark.parametrize('a,b',[(0,0),(0,19),(19,0),(19,19),(7,12),(1,1),(8,3)])
def test_chart_roundtrip(a,b): assert read_chart(decode_image(png_data(chart(a,b))))==[a,b]
def test_chart_reject_modified():
    im=chart(3,4); im.putpixel((1,1),(0,0,0));
    with pytest.raises(ValueError): read_chart(im)
def test_blank():
    with pytest.raises(ValueError): preprocess(Image.new('RGB',(50,50),'white'))
def test_preprocess():
    im=Image.new('RGB',(100,100),'white'); ImageDraw.Draw(im).line((48,20,48,80),fill='black',width=8); x,meta=preprocess(im); assert x.shape==(8,8); assert x.max()>.5; assert meta['connected_components']==1
@pytest.mark.parametrize('task',['sum','max','parity','report'])
@pytest.mark.parametrize('variant',['base','tuned'])
def test_language(task,variant):
    r=evaluate_text(task,7,12,LANG[variant]); assert isinstance(r['exact_match'],bool); assert r['expected']; assert len(r['generated_ids'])<=9
@pytest.mark.parametrize('task',['sum','max','parity','report'])
def test_language_evidence(task):
    pairs=LREPORT['split']['test_pair_examples']; got=sum(evaluate_text(task,a,b,LANG['tuned'])['exact_match'] for a,b in pairs)/len(pairs); assert got==pytest.approx(LREPORT['after'][task]['exact_match'])
def test_quantized_weights_and_size():
    for i in [1,2]: assert A[f'q_w{i}'].dtype==np.int8; assert A[f'q_s{i}'].dtype==np.float32
    assert VREPORT['optimization']['compression_ratio']>2
@pytest.mark.parametrize('name',['cnn','student','svm','logistic','int8'])
def test_occlusion(name):
    p,_,_=predict(name,H['images'][0],A); m=np.asarray(occlusion(name,H['images'][0],A,int(p.argmax()))); assert m.shape==(8,8); assert np.isfinite(m).all()
