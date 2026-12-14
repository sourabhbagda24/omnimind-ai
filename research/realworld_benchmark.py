"""Measure real SQuAD QA retrieval, routing and Qwen dynamic INT8 (CPU)."""
import argparse,gc,json,tempfile,time,random
from pathlib import Path
import numpy as np
from omnimind.realworld_core import ART,qa_metrics,learn_bandit,route_state,retrieve
from omnimind.realworld_worker import qwen_load,qwen_generate,QA_SYSTEM,qa_user,extractive_load,extractive_answer,embed

def sample(n):
    from datasets import load_dataset
    rows=[]; titles=set()
    for r in load_dataset('rajpurkar/squad',split='validation',streaming=True).shuffle(seed=42,buffer_size=512):
        if r['title'] in titles: continue
        titles.add(r['title']); rows.append({'id':r['id'],'title':r['title'],'question':r['question'],'context':r['context'],'refs':r['answers']['text']})
        if len(rows)>=n: break
    if len(rows)<n: raise ValueError('Not enough independent topics; reduce sample count')
    return rows

def save(task,r):
    p=ART/task; p.mkdir(parents=True,exist_ok=True); tmp=p/'report.tmp'; tmp.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(p/'report.json'); print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2),flush=True)

def measure(rows,kind):
    load=time.perf_counter(); size=None; counts=None; backend=None
    if kind=='extractive':
        pipe=extractive_load(); fn=lambda r:extractive_answer(pipe,r['question'],r['context'])['answer']
    else:
        import torch
        tok,m=qwen_load('int8' if kind=='int8' else 'fp32'); fn=lambda r:qwen_generate(tok,m,QA_SYSTEM,qa_user(r['question'],r['context']),64)
        counts=sum(isinstance(v,torch.ao.nn.quantized.dynamic.Linear) for v in m.modules())
        backend=torch.backends.quantized.engine if kind=='int8' else None
        # Actual serialized model state size, not theoretical parameter count.
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'state.pt'; torch.save(m.state_dict(),f); size=f.stat().st_size
    load_seconds=time.perf_counter()-load; fn(rows[0]); out=[]
    for i,r in enumerate(rows):
        t=time.perf_counter(); pred=fn(r); sec=time.perf_counter()-t; out.append({'pred':pred,'seconds':sec,**qa_metrics(pred,r['refs'])})
        if (i+1)%5==0: print(kind,i+1,'/',len(rows),flush=True)
    del fn
    if kind=='extractive': del pipe
    else: del m,tok
    gc.collect(); return out,{'load_and_export_seconds':load_seconds,'serialized_state_bytes':size,'quantized_linear_layers':counts,'quantization_backend':backend}

def aggregate(rows):
    return {'n':len(rows),'exact':float(np.mean([r['exact'] for r in rows])),'f1':float(np.mean([r['f1'] for r in rows])),'mean_seconds':float(np.mean([r['seconds'] for r in rows])),'p95_seconds':float(np.percentile([r['seconds'] for r in rows],95))}

def quant(rows):
    a,ma=measure(rows,'fp32'); b,mb=measure(rows,'int8')
    if not mb['quantized_linear_layers']: raise RuntimeError('No actual INT8 layers')
    save('quantization',{'dataset':'SQuAD sampled validation, one per title','fp32':{**ma,**aggregate(a)},'int8':{**mb,**aggregate(b)},'serialized_compression_ratio':ma['serialized_state_bytes']/mb['serialized_state_bytes'],'speedup_p95':aggregate(a)['p95_seconds']/aggregate(b)['p95_seconds'],'rows':[{'id':r['id'],'fp32':x,'int8':y} for r,x,y in zip(rows,a,b)],'scope':'Dynamic INT8 Linear weights only; embeddings/lm_head remain float. Actual warm CPU latency, same prompts, no fake speedup. Not QLoRA 4-bit.'})

def router(rows):
    a,_=measure(rows,'extractive'); b,_=measure(rows,'qwen'); records=[{**r,'actions':{'extractive':x,'qwen':y}} for r,x,y in zip(rows,a,b)]
    n=max(1,int(len(records)*.6)); tr,te=records[:n],records[n:]; penalty=.025; policy=learn_bandit(tr,penalty)
    def eval_policy(fn):
        chosen=[r['actions'][fn(r)] for r in te]; agg=aggregate(chosen); agg['reward']=float(np.mean([x['f1']-penalty*x['seconds'] for x in chosen])); return agg
    save('router',{'dataset':'SQuAD sampled validation, titles disjoint between policy fit and evaluation','fit':len(tr),'test':len(te),'policy':policy,'reward':'answer token F1 - 0.025 * actual warmed inference seconds','learned':eval_policy(lambda r:policy.get(route_state(r['question'],r['context']),'extractive')),'always_extractive':eval_policy(lambda r:'extractive'),'always_qwen':eval_policy(lambda r:'qwen'),'rows':records,'scope':'Offline contextual bandit, not a new DQN; full-information measured rewards. Model load/retrieval excluded. RAG deployment context may differ from single-context benchmark.'})

def retrieval(rows):
    docs=[{'id':i+1,'page':i+1,'text':r['context']} for i,r in enumerate(rows)]; em=embed([r['question'] for r in rows]+[d['text'] for d in docs]); n=len(rows); out=[]
    for i,r in enumerate(rows):
        row={}
        for name,v in [('bm25',None),('hybrid',np.concatenate([em[i:i+1],em[n:]]))]:
            hits=retrieve(r['question'],docs,v,k=5); ids=[x['id'] for x in hits]; rank=ids.index(i+1)+1 if i+1 in ids else None; row[name]={'recall_at_1':float(rank==1),'recall_at_5':float(rank is not None),'mrr_at_5':1/rank if rank else 0.}
        out.append(row)
    save('retrieval',{'dataset':'SQuAD sampled validation; each question searches all sampled context paragraphs','n':n,'metrics':{m:{k:float(np.mean([r[m][k] for r in out])) for k in out[0][m]} for m in ('bm25','hybrid')},'rows':out,'scope':'Known source paragraph relevance only; no claim of document QA correctness.'})

def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=['retrieval','router','quantization','all'],default='all'); p.add_argument('--samples',type=int,default=20); a=p.parse_args()
    if not 4<=a.samples<=100: p.error('Use 4-100 samples')
    rows=sample(a.samples)
    for name,fn in [('retrieval',retrieval),('router',router),('quantization',quant)]:
        if a.task in (name,'all'): fn(rows)
if __name__=='__main__': main()
