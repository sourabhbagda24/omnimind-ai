"""Train a tiny Transformer from scratch and perform actual frozen-base LoRA adaptation.
All number reasoning text is synthetic, with pair-disjoint train/test partitions.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from omnimind.language import TOKENS,TOKEN,DIM,HEADS,BLOCKS,CONTEXT,prompt,target,forward,generate,decode

class LowRank(nn.Module):
    def __init__(self,ni,no):
        super().__init__(); self.base=nn.Linear(ni,no); self.A=None; self.B=None; self.scale=1.
    def enable(self,rank=8,alpha=16):
        self.A=nn.Parameter(torch.randn(rank,self.base.in_features)*.02); self.B=nn.Parameter(torch.zeros(self.base.out_features,rank)); self.scale=alpha/rank
    def forward(self,x):
        y=self.base(x)
        return y if self.A is None else y+F.linear(F.linear(x,self.A),self.B)*self.scale
    def merged(self): return self.base.weight if self.A is None else self.base.weight+self.scale*(self.B@self.A)
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.ln1=nn.LayerNorm(DIM); self.qkv=LowRank(DIM,DIM*3); self.o=LowRank(DIM,DIM); self.ln2=nn.LayerNorm(DIM); self.f1=LowRank(DIM,DIM*2); self.f2=LowRank(DIM*2,DIM)
    def forward(self,x):
        b,n,d=x.shape; h=self.ln1(x); q,k,v=self.qkv(h).reshape(b,n,3,HEADS,d//HEADS).permute(2,0,3,1,4)
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,n,d); x=x+self.o(att)
        return x+self.f2(F.gelu(self.f1(self.ln2(x)),approximate='tanh'))
class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__(); self.embed=nn.Embedding(len(TOKENS),DIM); self.pos=nn.Parameter(torch.randn(CONTEXT,DIM)*.02); self.blocks=nn.ModuleList([Block() for _ in range(BLOCKS)]); self.ln=nn.LayerNorm(DIM); self.head=LowRank(DIM,len(TOKENS))
    def forward(self,x):
        h=self.embed(x)+self.pos[:x.shape[1]]
        for b in self.blocks: h=b(h)
        return self.head(self.ln(h))
    def adapt(self):
        for p in self.parameters(): p.requires_grad_(False)
        for m in self.modules():
            if isinstance(m,LowRank): m.enable()
    def export(self):
        a={'embed':self.embed.weight.detach().numpy(),'pos':self.pos.detach().numpy()}
        def add(name,l):
            w=l.merged() if isinstance(l,LowRank) else l.weight; b=l.base.bias if isinstance(l,LowRank) else l.bias
            a[name+'w']=w.detach().numpy(); a[name+'b']=b.detach().numpy()
        for i,b in enumerate(self.blocks):
            for n in ['ln1','qkv','o','ln2','f1','f2']: add(f'b{i}_{n}',getattr(b,n))
        add('ln',self.ln); add('head',self.head); return {k:v.copy() for k,v in a.items()}
def arrays(pairs,tasks):
    xx=[]; yy=[]
    for a,b in pairs:
        for task in tasks:
            p=prompt(task,a,b); s=p+target(task,a,b); labels=s[1:]; labels[:len(p)-1]=[-100]*(len(p)-1)
            xx.append((s[:-1]+[0]*CONTEXT)[:CONTEXT]); yy.append((labels+[-100]*CONTEXT)[:CONTEXT])
    return torch.tensor(xx),torch.tensor(yy)
def train(model,pairs,tasks,epochs,lr,seed):
    x,y=arrays(pairs,tasks); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0001); gen=torch.Generator().manual_seed(seed); hist=[]
    for ep in range(epochs):
        losses=[]; model.train()
        for ix in torch.randperm(len(x),generator=gen).split(64):
            z=model(x[ix]); loss=F.cross_entropy(z.flatten(0,1),y[ix].flatten(),ignore_index=-100); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
        hist.append({'epoch':ep+1,'loss':float(np.mean(losses))})
    model.eval(); return hist

def score(w,pairs,tasks):
    result={}
    for task in tasks:
        good=0; examples=[]
        for a,b in pairs:
            pred=generate(task,a,b,w); ref=target(task,a,b); good+=int(pred==ref)
            if len(examples)<5: examples.append({'a':a,'b':b,'predicted':decode(pred),'reference':decode(ref),'correct':pred==ref})
        result[task]={'exact_match':good/len(pairs),'correct':good,'n':len(pairs),'examples':examples}
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('artifacts')); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--base-epochs',type=int,default=60); ap.add_argument('--lora-epochs',type=int,default=45); args=ap.parse_args(); args.output.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter(); torch.manual_seed(args.seed); torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    # Keep swapped operand pairs together, preventing trivial reverse-order leakage.
    groups=[(a,b) for a in range(20) for b in range(a,20)]; rng=np.random.default_rng(args.seed); rng.shuffle(groups); test_groups=set(groups[:42]); train_pairs=[(a,b) for a in range(20) for b in range(20) if (min(a,b),max(a,b)) not in test_groups]; test_pairs=[(a,b) for a in range(20) for b in range(20) if (min(a,b),max(a,b)) in test_groups]
    model=TinyTransformer(); print('Training small decoder-only Transformer from scratch...',flush=True); base_hist=train(model,train_pairs,['sum','max','parity'],args.base_epochs,.003,args.seed); base=model.export(); nbase=sum(p.numel() for p in model.parameters()); fixed={n:p.detach().clone() for n,p in model.named_parameters()}; model.adapt(); ntrain=sum(p.numel() for p in model.parameters() if p.requires_grad); print('Training LoRA adapters on structured report task...',flush=True)
    adapt_hist=train(model,train_pairs,['report','sum','max','parity'],args.lora_epochs,.003,args.seed+1)
    for n,p in model.named_parameters():
        if n in fixed: assert torch.equal(fixed[n],p.detach()),f'Frozen weight changed: {n}'
    tuned=model.export(); ids=prompt('report',3,7); np.testing.assert_allclose(forward(ids,tuned),model(torch.tensor([ids])).detach().numpy()[0],rtol=1e-3,atol=1e-3)
    artifacts={**{'base_'+k:v for k,v in base.items()},**{'tuned_'+k:v for k,v in tuned.items()}}; np.savez_compressed(args.output/'language.npz',**artifacts)
    adapter={n.replace('.','_'):p.detach().numpy() for n,p in model.named_parameters() if p.requires_grad}; np.savez_compressed(args.output/'tiny_lora_adapters.npz',**adapter)
    before=score(base,test_pairs,['sum','max','parity','report']); after=score(tuned,test_pairs,['sum','max','parity','report'])
    report={'scope':'Tiny task-specific causal Transformer, not a general-purpose LLM. Actual LoRA training; synthetic arithmetic corpus.','seed':args.seed,'architecture':{'layers':BLOCKS,'dimension':DIM,'heads':HEADS,'context':CONTEXT,'vocab_size':len(TOKENS),'base_parameters':nbase,'adapter_parameters':ntrain,'rank':8,'alpha':16},'split':{'train_pairs':len(train_pairs),'test_pairs':len(test_pairs),'test_pair_examples':test_pairs,'split_method':'unordered operand pair groups; no reversed duplicates across partitions'},'before':before,'after':after,'history':{'base':base_hist,'lora':adapt_hist},'training_seconds':time.perf_counter()-start,'notes':['Base is trained only on sum/max/parity. Structured report is a new adaptation task conditioned on deterministic sum/max/parity facts, not neural arithmetic. Adapter training rehearses original tasks.','Exact token match includes EOS. Pair-disjoint split; report facts can recur across pairs and this is format generalization, not proof of arithmetic generalization.','Retention scores measure whether adaptation damages the original arithmetic tasks.','No cloud LLM or VLM training was run in this release.']}
    (args.output/'language_report.json').write_text(json.dumps(report,indent=2)); print('Report exact match',before['report']['exact_match'],after['report']['exact_match'],flush=True)
if __name__=='__main__': main()
