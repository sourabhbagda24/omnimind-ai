"""Train real-data classifiers; export only JSON + numeric NPZ, no pickle."""
import argparse, json, hashlib, os, tempfile
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2'); os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
from sklearn.datasets import load_wine,fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score,classification_report,f1_score,confusion_matrix
from omnimind.realworld_core import ART

CATEGORIES=['comp.graphics','comp.sys.ibm.pc.hardware','rec.autos','rec.sport.baseball','sci.electronics','sci.space']

def metrics(y,p,labels):
    return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)), 'confusion_matrix':confusion_matrix(y,p,labels=labels).tolist(), 'classification_report':classification_report(y,p,labels=labels,output_dict=True,zero_division=0)}

def numpy_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'{type(value).__name__} is not JSON serializable')

def save(task, weights, report, output=None):
    report_text = json.dumps(report, indent=2, default=numpy_json, allow_nan=False)
    summary = json.dumps({k:v for k,v in report.items() if k!='vocabulary'},
                         indent=2, default=numpy_json, allow_nan=False)
    directory = (ART if output is None else output) / task
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix='export-') as tmp:
        staging = Path(tmp)
        np.savez_compressed(staging/'weights.npz', **weights)
        (staging/'report.json').write_text(report_text, encoding='utf-8')
        files = ('weights.npz', 'report.json')
        manifest = {name: hashlib.sha256((staging/name).read_bytes()).hexdigest() for name in files}
        (staging/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        for name in (*files, 'manifest.json'):
            (staging/name).replace(directory/name)
    print(summary, flush=True)

def wine(output=None):
    d=load_wine(); x=d.data; y=d.target
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=42)
    sc=StandardScaler().fit(x[tr]); a=sc.transform(x[tr]); b=sc.transform(x[te])
    # Fixed hyperparameters, test not used for selection.
    lr=LogisticRegression(max_iter=1000,C=1).fit(a,y[tr]); mlp=MLPClassifier(hidden_layer_sizes=(24,),max_iter=1000,random_state=42,solver='lbfgs').fit(a,y[tr]); dummy=DummyClassifier(strategy='most_frequent').fit(a,y[tr]); labels=list(range(3))
    save('wine',{'mean':sc.mean_,'scale':sc.scale_,'w':lr.coef_,'b':lr.intercept_,'w1':mlp.coefs_[0],'b1':mlp.intercepts_[0],'w2':mlp.coefs_[1],'b2':mlp.intercepts_[1]}, {'dataset':'UCI Wine recognition (real chemical measurements, sklearn bundled)','train':len(tr),'test':len(te),'seed':42,'features':list(d.feature_names),'classes':list(d.target_names),'models':{'majority':metrics(y[te],dummy.predict(b),labels),'logistic':metrics(y[te],lr.predict(b),labels),'mlp':metrics(y[te],mlp.predict(b),labels)},'example_features':x[te[0]].tolist(),'example_label':int(y[te[0]]),'scope':'Small real tabular educational benchmark; no general industrial claim.'}, output)

def news(output=None, offline=False):
    options = dict(categories=CATEGORIES, remove=('headers','footers','quotes'),
                   random_state=42, download_if_missing=not offline)
    tr=fetch_20newsgroups(subset='train', **options)
    te=fetch_20newsgroups(subset='test', **options)
    vec=TfidfVectorizer(max_features=20000,min_df=2,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
    a=vec.fit_transform(tr.data); b=vec.transform(te.data)
    model=LogisticRegression(C=3,max_iter=500).fit(a,tr.target); dummy=DummyClassifier(strategy='most_frequent').fit(a,tr.target); labels=list(range(len(tr.target_names)))
    save('news',{'idf':vec.idf_.astype(np.float32),'w':model.coef_.astype(np.float32),'b':model.intercept_.astype(np.float32)}, {'dataset':'20 Newsgroups, six topic categories; official train/test split','train':len(tr.target),'test':len(te.target),'classes':tr.target_names,'vocabulary':vec.vocabulary_,'models':{'majority':metrics(te.target,dummy.predict(b),labels),'tfidf_logistic':metrics(te.target,model.predict(b),labels)},'scope':'Real discussion posts; topic classification only, historical data. Headers, footers, quotes removed; residual topic leakage possible.'}, output)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=['wine','news','all'],default='all')
    p.add_argument('--output', type=Path, default=ART)
    p.add_argument('--offline', action='store_true', help='Use the cached news dataset only.')
    a=p.parse_args()
    if a.task in ('wine','all'): wine(a.output)
    if a.task in ('news','all'): news(a.output, a.offline)
if __name__=='__main__': main()
