"""Digit-token causal Transformer + actual frozen-base LoRA, CPU only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import argparse,copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from research.train_language import TinyTransformer
from omnimind.language import TOKEN,DIM,forward
from omnimind.research_v4 import CONTEXT,TASKS,prompt,target,generate,display


class Model(TinyTransformer):
    def __init__(self):
        super().__init__()
        self.pos=nn.Parameter(torch.randn(CONTEXT,DIM)*.02)


def arrays(pairs,tasks):
    xx=[]; yy=[]
    for a,b in pairs:
        for task in tasks:
            p=prompt(task,a,b); s=p+target(task,a,b)
            labels=s[1:]; labels[:len(p)-1]=[-100]*(len(p)-1)
            assert len(s)-1<=CONTEXT
            xx.append(s[:-1]+[0]*(CONTEXT-len(s)+1)); yy.append(labels+[-100]*(CONTEXT-len(labels)))
    return torch.tensor(xx),torch.tensor(yy)


def score(model,pairs,tasks,examples=0):
    model.eval(); result={}
    with torch.no_grad():
        for task in tasks:
            good=0; rows=[]
            for i in range(0,len(pairs),64):
                pp=pairs[i:i+64]; x=torch.tensor([prompt(task,a,b) for a,b in pp]); out=[]
                # Fixed steps do not constrain decoded tokens; truncate at the first EOS.
                for _ in range(11):
                    t=model(x)[:,-1].argmax(-1,keepdim=True); out.append(t[:,0]); x=torch.cat((x,t),1)
                    if len(out)>=max(len(target(task,a,b)) for a,b in pp): break
                for (a,b),ids in zip(pp,torch.stack(out,1).tolist()):
                    if TOKEN['<eos>'] in ids: ids=ids[:ids.index(TOKEN['<eos>'])+1]
                    ok=ids==target(task,a,b); good+=ok
                    if len(rows)<examples: rows.append({'a':a,'b':b,'generated':display(task,ids),'expected':display(task,target(task,a,b)),'exact_match':bool(ok)})
            result[task]={'exact_match':good/len(pairs),'n':len(pairs),'correct':int(good),'examples':rows}
    return result


def train(model,pairs,val,tasks,epochs,seed,lr):
    x,y=arrays(pairs,tasks)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0001)
    rng=torch.Generator().manual_seed(seed); best=(-1,None); hist=[]
    for ep in range(epochs):
        model.train(); loss_list=[]
        for ids in torch.randperm(len(x),generator=rng).split(32):
            z=model(x[ids]); loss=F.cross_entropy(z.flatten(0,1),y[ids].flatten(),ignore_index=-100)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); loss_list.append(float(loss.detach()))
        metrics=score(model,val,tasks); quality=float(np.mean([m['exact_match'] for m in metrics.values()]))
        row={'epoch':ep+1,'loss':float(np.mean(loss_list)),'validation':{k:m['exact_match'] for k,m in metrics.items()}}
        hist.append(row); print(row,flush=True)
        if quality>best[0]: best=(quality,copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[1]); model.eval(); return hist


def split(seed,train_groups,old_report):
    old_pairs=[tuple(p) for p in old_report['split']['test_pair_examples']]
    old_groups={tuple(sorted(p)) for p in old_pairs}
    rng=np.random.default_rng(seed)
    groups=[(a,b) for a in range(100) for b in range(a,100) if (a,b) not in old_groups]
    rng.shuffle(groups)
    val_groups=groups[:160]; test_groups=groups[160:320]; remain=groups[320:]
    # Include all available small pairs, plus a random sample of larger pairs.
    small=[p for p in remain if p[1]<20]; large=[p for p in remain if p[1]>=20]
    train_groups=small+large[:max(0,train_groups-len(small))]
    def ordered(gs): return [(a,b) for a,b in gs]+[(b,a) for a,b in gs if a!=b]
    assert not (set(train_groups)&(set(val_groups)|set(test_groups)|old_groups) or set(val_groups)&set(test_groups))
    return ordered(train_groups),ordered(val_groups),ordered(test_groups),old_pairs


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('artifacts_language_v4')); p.add_argument('--base-epochs',type=int,default=12); p.add_argument('--lora-epochs',type=int,default=8); p.add_argument('--train-groups',type=int,default=1800); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    if args.output.exists(): raise SystemExit('Output exists. Keep it or choose another --output.')
    if min(args.base_epochs,args.lora_epochs,args.train_groups)<1: raise SystemExit('Invalid training limits')
    torch.manual_seed(42); torch.set_num_threads(2); start=time.perf_counter()
    original=json.loads(Path('artifacts/language_report.json').read_text(encoding='utf-8'))
    tr,va,te,old=split(42,args.train_groups,original)
    if args.smoke: tr=tr[:80]; va=va[:20]; te=te[:20]; old=old[:20]; args.base_epochs=args.lora_epochs=1
    model=Model(); base_h=train(model,tr,va,TASKS[:3],args.base_epochs,42,.002)
    base=model.export(); base_n=sum(p.numel() for p in model.parameters())
    before={'matched_original_pairs':score(model,old,TASKS,3),'wide_test':score(model,te,TASKS,3)}
    fixed={n:p.detach().clone() for n,p in model.named_parameters()}; model.adapt(); ntrain=sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_h=train(model,tr,va,TASKS,args.lora_epochs,43,.002)
    for n,v in model.named_parameters():
        if n in fixed: assert torch.equal(v.detach(),fixed[n]),n
    tuned=model.export(); ids=prompt('report',12,45)
    np.testing.assert_allclose(forward(ids,tuned),model(torch.tensor([ids])).detach().numpy()[0],rtol=1e-3,atol=1e-3)
    for task in TASKS:
        pred=generate(task,12,45,tuned); expected=score(model,[(12,45)],[task])[task]['exact_match']; assert (pred==target(task,12,45))==bool(expected)
    after={'matched_original_pairs':score(model,old,TASKS,3),'wide_test':score(model,te,TASKS,3)}
    weights={**{'base_'+k:v for k,v in base.items()},**{'tuned_'+k:v for k,v in tuned.items()},**{'adapter_'+k.replace('.','_'):v.detach().numpy() for k,v in model.named_parameters() if v.requires_grad}}
    report={'scope':'Synthetic digit-token causal Transformer; neural sum/max/parity. Report is conditioned on deterministic facts. No general LLM claim.','smoke_only':args.smoke,'parameters':{'base':base_n,'lora_trainable':ntrain,'rank':8},'split':{'ordered_train':len(tr),'validation':len(va),'wide_test':len(te),'matched_old_test':len(old)},'historical':{'base':{t:original['before'][t]['exact_match'] for t in TASKS},'lora':{t:original['after'][t]['exact_match'] for t in TASKS}},'before':before,'after':after,'history':{'base':base_h,'lora':lora_h},'training_seconds':time.perf_counter()-start,'notes':['Historical matched pairs have been inspected in prior work and training corpus is larger; not a controlled architecture-only comparison. Wider held-out pairs and validation-selected checkpoints are separately reported.','No test pairs used in training; reversed operand pairs stay in one partition.','Exact match requires EOS; no deterministic arithmetic substituted for neural output.']}
    out=args.output; out.mkdir(parents=True); np.savez_compressed(out/'weights.npz',**weights); (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); (out/'manifest.json').write_text(json.dumps({'sha256':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('weights.npz','report.json')}},indent=2),encoding='utf-8'); print('Saved:',out,flush=True)

if __name__=='__main__': main()
