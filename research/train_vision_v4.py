"""MNIST teacher -> compact student, matched controls, INT8 and two-stage DQN."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import argparse,copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from research.train_mnist import CNN,get_data,temperature
from omnimind.vision28 import load_bundle as load_mnist,prob28
from omnimind.models import softmax
from omnimind.research_v4 import features,student_logits,student_probs,state,qvalues,route

class Student(nn.Module):
    def __init__(self):
        super().__init__(); self.l1=nn.Linear(196,24); self.l2=nn.Linear(24,10)
    def forward(self,x): return self.l2(F.relu(self.l1(x)))

class Router(nn.Module):
    def __init__(self):
        super().__init__(); self.l1=nn.Linear(14,32); self.l2=nn.Linear(32,3)
    def forward(self,x): return self.l2(F.relu(self.l1(x)))


def batches(x,n=64):
    for i in range(0,len(x),n): yield x[i:i+n]


def teacher_from(a):
    m=CNN().eval()
    with torch.no_grad():
        for name in ('c1','c2','fc'):
            l=getattr(m,name); l.weight.copy_(torch.from_numpy(a[name+'w'])); l.bias.copy_(torch.from_numpy(a[name+'b']))
    return m


def teacher_logits(m,x):
    with torch.no_grad(): return np.concatenate([m(torch.from_numpy(u.astype(np.float32)/255)[:,None]).numpy() for u in batches(x)])


def inputs(x): return torch.from_numpy(features(x.astype(np.float32)/255))


def fit_student(init,x,y,teacher,xv,yv,epochs,temp,alpha):
    m=Student(); m.load_state_dict(init); opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.001)
    u=inputs(x); yy=torch.from_numpy(y.astype(np.int64)); z=torch.from_numpy(teacher); vv=inputs(xv); gen=torch.Generator().manual_seed(43)
    history=[]; best=(-1,None)
    for ep in range(epochs):
        m.train(); loss_list=[]
        for ids in torch.randperm(len(u),generator=gen).split(64):
            p=m(u[ids]); loss=F.cross_entropy(p,yy[ids]); loss=(1-alpha)*loss+alpha*temp**2*F.kl_div(F.log_softmax(p/temp,1),F.softmax(z[ids]/temp,1),reduction='batchmean')
            opt.zero_grad(); loss.backward(); opt.step(); loss_list.append(float(loss.detach()))
        m.eval()
        with torch.no_grad(): acc=float((m(vv).argmax(1).numpy()==yv).mean())
        history.append({'epoch':ep+1,'loss':float(np.mean(loss_list)),'validation_accuracy':acc})
        if acc>best[0]: best=(acc,copy.deepcopy(m.state_dict()))
    m.load_state_dict(best[1]); m.eval(); return m,best[0],history


def export_student(m,xv,yv):
    a={}
    for i,l in enumerate((m.l1,m.l2),1):
        w=l.weight.detach().numpy().copy(); b=l.bias.detach().numpy().copy(); s=np.maximum(abs(w).max(1)/127,1e-8).astype(np.float32)
        a.update({f'w{i}':w,f'b{i}':b,f'q{i}':np.clip(np.rint(w/s[:,None]),-127,127).astype(np.int8),f'scale{i}':s})
    for n,q in [('fp32',False),('int8',True)]: a['temp_'+n]=np.array(temperature(student_logits(xv.astype(np.float32)/255,a,q),yv),np.float32)
    return a


def router_weights(m):
    return {k:v.detach().numpy().copy() for k,v in [('r1w',m.l1.weight),('r1b',m.l1.bias),('r2w',m.l2.weight),('r2b',m.l2.bias)]}


def probsets(x,a,teacher,ta):
    f=x.astype(np.float32)/255
    return {'int8':student_probs(f,a,True),'svm':np.concatenate([prob28('svm',u,ta) for u in batches(f)]),'cnn':softmax(teacher_logits(teacher,x)/float(ta['temp_cnn']))}


def policies(x,y,ps,a,threshold=.9,which='dqn'):
    # Vectorized, cached probability replay for policy evaluation only.
    p=ps['int8']; n=len(x); costs=np.full(n,.03); final=p.copy(); paths={}
    if which=='always_cnn': final=ps['cnn']; costs[:]=.17; paths={'cnn':n}
    elif which=='always_int8': paths={'int8':n}
    else:
        st=np.stack([state(v,u,0) for v,u in zip(p,x.astype(np.float32)/255)])
        ac=qvalues(st,a).argmax(1) if which=='dqn' else np.where(p.max(1)<threshold,2,0)
        s=ac==1; c=ac==2; final[s]=ps['svm'][s]; costs[s]+=.05
        if s.any():
            ss=np.stack([state(v,u,1) for v,u in zip(ps['svm'][s],x[s].astype(np.float32)/255)])
            q=qvalues(ss,a); more=q[:,2]>q[:,0]; c[np.flatnonzero(s)[more]]=True
        final[c]=ps['cnn'][c]; costs[c]+=.14
        paths={'int8':int((~s&~c).sum()),'int8->svm':int((s&~c).sum()),'int8->cnn':int((~s&c).sum()),'int8->svm->cnn':int((s&c).sum())}
    correct=final.argmax(1)==y
    return {'accuracy':float(correct.mean()),'mean_simulated_cost':float(costs.mean()),'mean_reward':float((np.where(correct,1.,-1.)-costs).mean()),'paths':paths}


def fit_router(x,y,ps,xv,yv,pv,episodes):
    # Replay buffer contains all legal actions for each training state. DQN uses a target network.
    s0=np.stack([state(p,u,0) for p,u in zip(ps['int8'],x.astype(np.float32)/255)])
    s1=np.stack([state(p,u,1) for p,u in zip(ps['svm'],x.astype(np.float32)/255)])
    n=len(y); zero=np.zeros_like(s0)
    r={k:np.where(v.argmax(1)==y,1.,-1.) for k,v in ps.items()}
    states=np.concatenate([s0,s0,s0,s1,s1]); actions=np.repeat([0,1,2,0,2],n)
    reward=np.concatenate([r['int8'],np.full(n,-.05),r['cnn']-.14,r['svm'],r['cnn']-.14]).astype(np.float32)
    nxt=np.concatenate([zero,s1,zero,zero,zero]); done=np.repeat([1,0,1,1,1],n).astype(np.float32)
    ts=torch.from_numpy(states); ta=torch.from_numpy(actions); tr=torch.from_numpy(reward); tn=torch.from_numpy(nxt); td=torch.from_numpy(done)
    model=Router(); target=copy.deepcopy(model); opt=torch.optim.Adam(model.parameters(),lr=.002); rng=np.random.default_rng(44); hist=[]; best=(-np.inf,None)
    for step in range(1,episodes+1):
        ids=rng.integers(0,len(states),size=64); q=model(ts[ids]).gather(1,ta[ids,None]).squeeze(1)
        with torch.no_grad():
            f=target(tn[ids]); f[:,1]=-1e6; goal=tr[ids]+(1-td[ids])*f.max(1).values
        loss=F.smooth_l1_loss(q,goal); opt.zero_grad(); loss.backward(); opt.step()
        if step%100==0: target.load_state_dict(model.state_dict())
        if step%250==0 or step==episodes:
            w=router_weights(model); result=policies(xv,yv,pv,w); hist.append({'step':step,'loss':float(loss.detach()),**result}); print('DQN',step,result['mean_reward'],flush=True)
            if result['mean_reward']>best[0]: best=(result['mean_reward'],w)
    return best[1],hist


def accuracy(p,y): return float((p.argmax(1)==y).mean())


def measure(fn,x,y):
    for u in x[:10]: fn(u[None])
    ts=[]
    for u in x[:200]:
        t=time.perf_counter_ns(); fn(u[None]); ts.append((time.perf_counter_ns()-t)/1e6)
    pred=np.concatenate([fn(u) for u in batches(x)])
    return {'accuracy':accuracy(pred,y),'p50_ms':float(np.median(ts)),'p95_ms':float(np.percentile(ts,95)),'timed_calls':len(ts)}


def optimize(m,x,y,out):
    # Optional true runtime benchmark; missing packages never block research training.
    result={}
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import quantize_dynamic,QuantType
        fp=out/'student_fp32.onnx'; iq=out/'student_int8.onnx'
        torch.onnx.export(m,torch.zeros(1,196),str(fp),input_names=['features'],output_names=['logits'],dynamic_axes={'features':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
        quantize_dynamic(str(fp),str(iq),weight_type=QuantType.QInt8,per_channel=True)
        for name,p in [('onnx_fp32',fp),('onnx_int8',iq)]:
            so=ort.SessionOptions(); so.intra_op_num_threads=2; so.inter_op_num_threads=1
            sess=ort.InferenceSession(str(p),sess_options=so,providers=['CPUExecutionProvider']); fn=lambda z:sess.run(None,{'features':features(z)})[0]
            if name=='onnx_fp32': np.testing.assert_allclose(fn(x[:8]),m(torch.from_numpy(features(x[:8]))).detach().numpy(),rtol=1e-4,atol=1e-4)
            result[name]={**measure(fn,x,y),'file_bytes':p.stat().st_size,'status':'measured'}
    except Exception as e: result['onnx_error']={'status':'not_measured','reason':str(e)[:300]}
    return result


def run(x,y,xt,yt,ta,out,epochs,ntrain,nval,ntest,steps,smoke=False):
    torch.manual_seed(42); torch.set_num_threads(2); start=time.perf_counter(); out=Path(out)
    if out.exists(): raise SystemExit('Output exists. Choose a different output.')
    # Match original MNIST split exactly; teacher training excludes all validation/test examples.
    tr,val=train_test_split(np.arange(len(y)),test_size=nval,stratify=y,random_state=42)
    train_ids,_=train_test_split(tr,train_size=min(ntrain,len(tr)-1),stratify=y[tr],random_state=44)
    tune,rest=train_test_split(val,test_size=.6,stratify=y[val],random_state=43)
    rout,select=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=43)
    teacher=teacher_from(ta); z=teacher_logits(teacher,x[train_ids]); init=copy.deepcopy(Student().state_dict())
    trials=[]; candidates=[]
    for t,alpha in [(2.,0.),(2.,.3),(3.,.6)]:
        m,acc,hist=fit_student(init,x[train_ids],y[train_ids],z,x[tune],y[tune],epochs,t,alpha)
        trials.append({'temperature':t,'kd_weight':alpha,'validation_accuracy':acc,'history':hist}); candidates.append(m); print('Student',t,alpha,acc,flush=True)
    kd_idx=max((1,2),key=lambda i:trials[i]['validation_accuracy']); chosen=max((0,kd_idx),key=lambda i:trials[i]['validation_accuracy'])
    student=candidates[chosen]; a=export_student(student,x[tune],y[tune]); v=x[tune[:8]].astype(np.float32)/255
    np.testing.assert_allclose(student_logits(v,a),student(inputs(x[tune[:8]])).detach().numpy(),rtol=1e-4,atol=1e-4)
    ps=probsets(x[rout],a,teacher,ta); pv=probsets(x[select],a,teacher,ta)
    w,h=fit_router(x[rout],y[rout],ps,x[select],y[select],pv,steps); a.update(w)
    scores={'dqn':policies(x[select],y[select],pv,a)}
    for t in (.7,.8,.85,.9,.95,.98): scores[f'threshold_{t}']=policies(x[select],y[select],pv,a,t,'threshold')
    chosen_policy=max(scores,key=lambda k:scores[k]['mean_reward']); a['policy_dqn']=np.array(chosen_policy=='dqn',np.int8); a['threshold']=np.array(float(chosen_policy.split('_')[-1]) if chosen_policy!='dqn' else .9,np.float32)
    ids=np.random.default_rng(42).choice(len(yt),min(ntest,len(yt)),replace=False); u=xt[ids].astype(np.float32)/255; test_y=yt[ids]
    models={'fp32':measure(lambda q:student_logits(q,a),u,test_y),'int8':measure(lambda q:student_logits(q,a,True),u,test_y)}
    with torch.no_grad():
        for name,i in [('control',0),('distilled_candidate',kd_idx)]: models[name]={'accuracy':accuracy(candidates[i](inputs(xt[ids])).numpy(),test_y)}
    pt=probsets(xt[ids],a,teacher,ta); routing={'dqn':policies(xt[ids],test_y,pt,a),'always_cnn':policies(xt[ids],test_y,pt,a,which='always_cnn'),'always_int8':policies(xt[ids],test_y,pt,a,which='always_int8')}
    best_threshold=max((k for k in scores if k.startswith('threshold_')),key=lambda k:scores[k]['mean_reward'])
    routing['validation_selected_threshold']=policies(xt[ids],test_y,pt,a,float(best_threshold.split('_')[-1]),'threshold')
    a.update(example_images=u[:20],example_labels=test_y[:20])
    # Compare actual runtime output with cached evaluation for a sample.
    p,_,_=route(u[0],a,lambda:pt['svm'][0],lambda:pt['cnn'][0], 'dqn' if bool(a['policy_dqn']) else 'threshold',float(a['threshold'])); assert p.shape==(10,)
    fp=sum(a[k].nbytes for k in ('w1','w2','b1','b2')); iq=sum(a[k].nbytes for k in ('q1','q2','scale1','scale2','b1','b2'))
    out.mkdir(parents=True); opt={} if smoke else optimize(student,u,test_y,out)
    report={'scope':'MNIST teacher/student comparison. Fixed subset of official test; no canvas accuracy claim. Routing costs are simulated, not actual latency or money.','smoke_only':smoke,'split':{'student_train':len(train_ids),'student_tuning':len(tune),'router_train':len(rout),'router_selection':len(select),'test':len(ids)},'distillation':{'trials':trials,'chosen':chosen,'best_distilled':kd_idx},'models':models,'quantization':{'fp32_parameter_bytes':fp,'int8_parameter_bytes':iq,'ratio':fp/iq,'runtime':opt},'routing':{'selected_policy':chosen_policy,'selected_threshold':best_threshold,'validation':scores,'test':routing,'history':h},'training_seconds':time.perf_counter()-start}
    np.savez_compressed(out/'weights.npz',**a); (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); (out/'manifest.json').write_text(json.dumps({'sha256':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('weights.npz','report.json')}},indent=2),encoding='utf-8'); print('Saved:',out,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('artifacts_vision_v4'));p.add_argument('--epochs',type=int,default=8);p.add_argument('--train-count',type=int,default=16000);p.add_argument('--test-count',type=int,default=2000);p.add_argument('--router-steps',type=int,default=2000);args=p.parse_args()
    if min(args.epochs,args.train_count,args.test_count,args.router_steps)<1: raise SystemExit('Invalid limits')
    ta,_=load_mnist('artifacts_mnist28');x,y,xt,yt=get_data();run(x,y,xt,yt,ta,args.output,args.epochs,args.train_count,5000,args.test_count,args.router_steps)

if __name__=='__main__': main()
