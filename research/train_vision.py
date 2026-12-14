"""Reproduce CPU experiments on sklearn's UCI Optical Recognition digits."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2'); os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,copy,json,time,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold,cross_validate,train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,f1_score,confusion_matrix,log_loss
from scipy.optimize import minimize_scalar
from omnimind.models import logits,probabilities,softmax,route_state,adaptive


def export_forest(forest):
    trees = [estimator.tree_ for estimator in forest.estimators_]
    roots = np.r_[0, np.cumsum([tree.node_count for tree in trees])[:-1]]
    return {
        'rf_roots': roots,
        'rf_left': np.concatenate([np.where(t.children_left < 0, -1, t.children_left + root)
                                   for t, root in zip(trees, roots)]),
        'rf_right': np.concatenate([np.where(t.children_right < 0, -1, t.children_right + root)
                                    for t, root in zip(trees, roots)]),
        'rf_feature': np.concatenate([tree.feature for tree in trees]),
        'rf_threshold': np.concatenate([tree.threshold for tree in trees]),
        'rf_counts': np.concatenate([tree.value[:, 0] for tree in trees]),
    }
class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.c1=nn.Conv2d(1,12,3,padding=1); self.c2=nn.Conv2d(12,24,3,padding=1); self.fc=nn.Linear(96,10)
    def forward(self,x):
        x=F.max_pool2d(F.relu(self.c1(x.reshape(-1,1,8,8))),2); x=F.max_pool2d(F.relu(self.c2(x)),2); return self.fc(x.flatten(1))
class Student(nn.Module):
    def __init__(self): super().__init__(); self.fc1=nn.Linear(64,24); self.fc2=nn.Linear(24,10)
    def forward(self,x): return self.fc2(F.relu(self.fc1(x)))
class Router(nn.Module):
    def __init__(self): super().__init__(); self.fc1=nn.Linear(14,32); self.fc2=nn.Linear(32,3)
    def forward(self,x): return self.fc2(F.relu(self.fc1(x)))
def arr(t): return t.detach().cpu().numpy().astype(np.float32)
def params(a,prefix,layer): a[prefix+'w']=arr(layer.weight); a[prefix+'b']=arr(layer.bias)
def tensor(x): return torch.from_numpy(np.asarray(x,dtype=np.float32))
def train_net(model,x,y,xv,yv,epochs,teacher=None,seed=42):
    opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.001); hist=[]; best=(-1,None); gen=torch.Generator().manual_seed(seed)
    xx=tensor(x); yy=torch.tensor(y,dtype=torch.long); vv=tensor(xv); tlog=None if teacher is None else teacher(xx).detach()
    for ep in range(epochs):
        model.train(); losses=[]
        for idx in torch.randperm(len(x),generator=gen).split(64):
            pred=model(xx[idx]); loss=F.cross_entropy(pred,yy[idx])
            if tlog is not None:
                t=2.; loss=.45*loss+.55*t*t*F.kl_div(F.log_softmax(pred/t,1),F.softmax(tlog[idx]/t,1),reduction='batchmean')
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): val=float((model(vv).argmax(1).numpy()==yv).mean())
        hist.append({'epoch':ep+1,'train_loss':float(np.mean(losses)),'validation_accuracy':val})
        if val>best[0]: best=(val,copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[1]); model.eval(); return hist
def calibrate(name,x,y,a):
    z=logits(name,x,a); r=minimize_scalar(lambda t:log_loss(y,softmax(z/np.exp(t)),labels=np.arange(10)),bounds=(-3,3),method='bounded'); a['temp_'+name]=np.array(np.exp(r.x),np.float32)
def train_router(x,y,a,seed,episodes):
    rng=np.random.default_rng(seed); model=Router(); target=copy.deepcopy(model); opt=torch.optim.Adam(model.parameters(),lr=.002)
    p0=probabilities('int8',x,a); p1=probabilities('svm',x,a); p2=probabilities('cnn',x,a); memory=[]; history=[]; rewards=[]; losses=[]; nsteps=0
    for ep in range(episodes):
        i=int(rng.integers(len(x))); stage=0; p=p0[i]; st=route_state(p,x[i],0); total=-.03
        while True:
            valid=[0,1,2] if stage==0 else [0,2]; eps=max(.07,1-ep/(episodes*.75))
            with torch.no_grad(): qs=model(tensor(st)).numpy()
            ac=int(rng.choice(valid)) if rng.random()<eps else max(valid,key=lambda j:qs[j]); done=True
            if ac==1 and stage==0: r=-.05; nxt=route_state(p1[i],x[i],1); done=False
            else:
                final=p2[i] if ac==2 else p; r=(1. if final.argmax()==y[i] else -1.)-(.14 if ac==2 else 0.); nxt=np.zeros(14,np.float32)
            memory.append((st,ac,r,nxt,done)); memory=memory[-5000:]; total+=r; nsteps+=1
            if len(memory)>=64:
                batch=[memory[j] for j in rng.choice(len(memory),32,replace=False)]; ss,aa,rr,ns,dd=zip(*batch)
                scores=model(tensor(np.stack(ss))).gather(1,torch.tensor(aa)[:,None]).squeeze(1)
                with torch.no_grad():
                    future=target(tensor(np.stack(ns))); future[:,1]=-1e6; goal=tensor(rr)+.97*(1-tensor(dd))*future.max(1).values
                loss=F.smooth_l1_loss(scores,goal); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step(); losses.append(float(loss.detach()))
            if nsteps%100==0: target.load_state_dict(model.state_dict())
            if done: break
            stage=1; p=p1[i]; st=nxt
        rewards.append(total)
        if (ep+1)%100==0: history.append({'episode':ep+1,'mean_reward':float(np.mean(rewards[-100:])),'td_loss':float(np.mean(losses[-100:])) if losses else None})
    for n,l in [(1,model.fc1),(2,model.fc2)]: a['r_w'+str(n)]=arr(l.weight); a['r_b'+str(n)]=arr(l.bias)
    return history
def latency(fn,x,loops=100):
    for i in range(5): fn(x[i:i+1])
    ts=[]
    for i in range(loops):
        j=i%len(x); t=time.perf_counter_ns(); fn(x[j:j+1]); ts.append((time.perf_counter_ns()-t)/1e6)
    return {'p50_ms':float(np.median(ts)),'p95_ms':float(np.percentile(ts,95))}
def evaluate(y,p):
    pred=p.argmax(1); return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),'nll':float(log_loss(y,p,labels=np.arange(10))),'confusion_matrix':confusion_matrix(y,pred,labels=np.arange(10)).tolist(), 'classification_report':classification_report(y,pred,labels=np.arange(10),output_dict=True,zero_division=0)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('artifacts')); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--router-episodes',type=int,default=3000)
    ap.add_argument('--cv-folds', type=int, choices=(0,3,5), default=0, help='Optional training-only Random Forest cross-validation.')
    args=ap.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    d=load_digits(); x=(d.data/16).astype(np.float32); y=d.target.astype(int); ids=np.arange(len(y)); tr,rest=train_test_split(ids,test_size=.4,stratify=y,random_state=args.seed); va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=args.seed)
    a={}; start=time.perf_counter(); print('Training classical ML...',flush=True)
    fit_start = time.perf_counter()
    lr=LogisticRegression(max_iter=500).fit(x[tr],y[tr]); a['lr_w']=lr.coef_.astype(np.float32); a['lr_b']=lr.intercept_.astype(np.float32)
    fit_seconds = {'logistic': time.perf_counter() - fit_start}
    fit_start = time.perf_counter()
    svs=[]; coefs=[]; bias=[]; gamma=.06
    for c in range(10):
        m=SVC(C=8,gamma=gamma).fit(x[tr],(y[tr]==c).astype(int)); svs.append(m.support_vectors_); coefs.append(m.dual_coef_[0]); bias.append(m.intercept_[0])
    a['sv']=np.concatenate(svs).astype(np.float32); a['sv_coef']=np.zeros((10,len(a['sv'])),np.float32); off=0
    for c,coef in enumerate(coefs): a['sv_coef'][c,off:off+len(coef)]=coef; off+=len(coef)
    a['sv_gamma']=np.array(gamma,np.float32); a['sv_bias']=np.array(bias,np.float32)
    fit_seconds['svm'] = time.perf_counter() - fit_start
    fit_start = time.perf_counter()
    rf=RandomForestClassifier(n_estimators=100,n_jobs=2,random_state=args.seed).fit(x[tr],y[tr])
    fit_seconds['random_forest'] = time.perf_counter() - fit_start
    a.update(export_forest(rf))
    forest_infer = lambda rows: probabilities('random_forest', rows, a)
    np.testing.assert_allclose(forest_infer(x[te]), rf.predict_proba(x[te]), atol=1e-12)
    rf_result = evaluate(y[te], forest_infer(x[te]))
    rf_result.update(latency(forest_infer, x[te], 30), serving=True)
    if args.cv_folds:
        cv = StratifiedKFold(args.cv_folds, shuffle=True, random_state=args.seed)
        scores = cross_validate(rf, x[tr], y[tr], cv=cv, scoring=['accuracy', 'f1_macro'])
        rf_result['cross_validation'] = {key: scores[key].tolist() for key in ('test_accuracy', 'test_f1_macro')}
    print('Training CNN teacher...',flush=True); teacher=CNN(); h1=train_net(teacher,x[tr],y[tr],x[va],y[va],args.epochs,seed=args.seed)
    params(a,'cnn_c1',teacher.c1); params(a,'cnn_c2',teacher.c2); params(a,'cnn_f',teacher.fc)
    print('Training distilled student and control...',flush=True); student=Student(); control=Student(); control.load_state_dict(copy.deepcopy(student.state_dict())); h2=train_net(student,x[tr],y[tr],x[va],y[va],args.epochs,teacher=teacher,seed=args.seed+1); h3=train_net(control,x[tr],y[tr],x[va],y[va],args.epochs,seed=args.seed+1)
    a['s_w1']=arr(student.fc1.weight); a['s_b1']=arr(student.fc1.bias); a['s_w2']=arr(student.fc2.weight); a['s_b2']=arr(student.fc2.bias)
    for k in [1,2]:
        w=a['s_w'+str(k)]; scale=np.maximum(np.max(np.abs(w),axis=1)/127,1e-8).astype(np.float32); a['q_w'+str(k)]=np.clip(np.rint(w/scale[:,None]),-127,127).astype(np.int8); a['q_s'+str(k)]=scale
    for name in ['logistic','svm','cnn','student','int8']: calibrate(name,x[va],y[va],a)
    np.testing.assert_allclose(logits('cnn',x[te[:10]],a),arr(teacher(tensor(x[te[:10]]))),rtol=1e-4,atol=1e-4)
    np.testing.assert_allclose(logits('student',x[te[:10]],a),arr(student(tensor(x[te[:10]]))),rtol=1e-4,atol=1e-4)
    print('Training DQN policy...',flush=True); history=train_router(x[va],y[va],a,args.seed+2,args.router_episodes)
    report={}
    for name in ['logistic','svm','cnn','student','int8']:
        p=probabilities(name,x[te],a); report[name]=evaluate(y[te],p); report[name].update(latency(lambda u:probabilities(name,u,a),x[te]))
    report['random_forest']=rf_result
    for name, seconds in fit_seconds.items():
        report[name]['fit_seconds'] = seconds
    with torch.no_grad(): report['undistilled_student']=evaluate(y[te],softmax(arr(control(tensor(x[te])))))
    pp=[]; paths={}; costs=[]; tp=[]; tc=[]
    for row in x[te]:
        p,trace,cost=adaptive(row,a); pp.append(p); key=' -> '.join(trace); paths[key]=paths.get(key,0)+1; costs.append(cost)
        s=probabilities('int8',row[None],a)[0]; route=s.max()<.9; tp.append(probabilities('cnn',row[None],a)[0] if route else s); tc.append(.17 if route else .03)
    report['adaptive']=evaluate(y[te],np.stack(pp)); report['adaptive'].update(latency(lambda u:adaptive(u,a),x[te])); report['threshold_router']=evaluate(y[te],np.stack(tp))
    def reward(p,c): return float(np.mean(np.where(np.asarray(p).argmax(1)==y[te],1,-1)-np.asarray(c)))
    routing={'learned':{'mean_cost':float(np.mean(costs)),'mean_reward':reward(pp,costs),'paths':paths},'threshold':{'mean_cost':float(np.mean(tc)),'mean_reward':reward(tp,tc)},'always_student':{'mean_cost':.03,'mean_reward':reward(probabilities('int8',x[te],a),.03)},'always_cnn':{'mean_cost':.17,'mean_reward':reward(probabilities('cnn',x[te],a),.17)}}
    fp=sum(a[k].nbytes for k in ['s_w1','s_b1','s_w2','s_b2']); iq=sum(a[k].nbytes for k in ['q_w1','q_s1','s_b1','q_w2','q_s2','s_b2'])
    np.savez_compressed(out/'vision.npz',**a); np.savez_compressed(out/'heldout.npz',images=x[te].reshape(-1,8,8),labels=y[te],source_indices=te,train_indices=tr,validation_indices=va)
    meta={'dataset':'scikit-learn load_digits (UCI optical recognition handwritten digits subset)','seed':args.seed,'split':{'train':len(tr),'validation':len(va),'test':len(te)},'class_counts_test':np.bincount(y[te],minlength=10).tolist(),'models':report,'history':{'cnn':h1,'distilled_student':h2,'undistilled_student':h3,'dqn':history},'routing':routing,'optimization':{'fp32_parameter_bytes':fp,'int8_parameter_bytes':iq,'compression_ratio':fp/iq,'accuracy_delta':report['int8']['accuracy']-report['student']['accuracy'],'method':'per-channel symmetric INT8 weights, dynamic INT8 activations, INT32 accumulation, float bias and scale'},'training_seconds':time.perf_counter()-start,'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'processor':platform.machine(),'threads':2},'notes':['Held-out metrics; model selection, calibration and DQN training use validation split only.','Undistilled student is comparison-only.','DQN costs are normalized simulated units, not dollars or latency.','Latency is single-sample local process; not HTTP.']}
    (out/'vision_report.json').write_text(json.dumps(meta,indent=2)); print(json.dumps({k:round(v['accuracy'],4) for k,v in report.items()}),flush=True)
if __name__=='__main__': main()
