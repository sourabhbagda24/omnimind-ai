"""Small real GPU training helpers. Requires downloaded Hugging Face models.
Cloud paths are intentionally separate from the web serving process.
"""
import json,random,os,time
from pathlib import Path
import torch
from torch.utils.data import Dataset

def pairs(seed=42):
    groups=[(a,b) for a in range(20) for b in range(a,20)]; random.Random(seed).shuffle(groups); held=set(groups[:42]); tr=[]; te=[]
    for a in range(20):
        for b in range(20): (te if (min(a,b),max(a,b)) in held else tr).append((a,b))
    rng=random.Random(seed+1); rng.shuffle(tr); rng.shuffle(te); return tr,te

def answer(a,b): return json.dumps({'sum':a+b,'largest':max(a,b),'parity':'even' if (a+b)%2==0 else 'odd'},separators=(',',':'))
def grade(text,a,b):
    try:
        obj=json.loads(text.strip()); ref=json.loads(answer(a,b))
        return isinstance(obj,dict) and set(obj)==set(ref) and type(obj['sum']) is int and type(obj['largest']) is int and obj==ref
    except (ValueError,TypeError,KeyError): return False

def gpu(seed):
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU is required for this cloud recipe; use Kaggle or Colab GPU runtime.')
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

def device_of(model): return model.get_input_embeddings().weight.device

def train_steps(model,rows,collate,epochs,lr,accum=4):
    model.train(); model.config.use_cache=False
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr); scaler=torch.amp.GradScaler('cuda',enabled=not torch.cuda.is_bf16_supported()); hist=[]; device=device_of(model); dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for epoch in range(epochs):
        order=list(rows); random.shuffle(order); losses=[]; opt.zero_grad(set_to_none=True)
        for i,item in enumerate(order):
            batch={k:v.to(device) for k,v in collate(item).items()}; group_size=min(accum,len(order)-(i//accum)*accum)
            with torch.autocast('cuda',dtype=dtype): loss=model(**batch).loss/group_size
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward(); losses.append(float(loss.detach())*group_size)
            if (i+1)%accum==0 or i==len(order)-1:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        hist.append({'epoch':epoch+1,'loss':sum(losses)/len(losses)}); print(hist[-1],flush=True)
    model.config.use_cache=True; return hist

def evaluate(model,rows,encode,decode):
    model.eval(); result=[]; device=device_of(model)
    with torch.inference_mode():
        for a,b in rows:
            batch={k:v.to(device) for k,v in encode(a,b).items()}; prefix=batch['input_ids'].shape[1]; generated=model.generate(**batch,max_new_tokens=80,do_sample=False,pad_token_id=model.config.eos_token_id if isinstance(model.config.eos_token_id,int) else None)
            text=decode(generated[0,prefix:]); result.append({'a':a,'b':b,'output':text,'expected':answer(a,b),'correct':grade(text,a,b)})
    return {'n':len(result),'exact_json_accuracy':sum(r['correct'] for r in result)/len(result),'examples':result}

def save_report(output,model_name,model,history,before,after,train,test,seed,method):
    report={'model':model_name,'revision':getattr(model.config,'_commit_hash',None),'method':method,'seed':seed,'train_pairs':train,'test_pairs':test,'history':history,'before':before,'after':after,'device':torch.cuda.get_device_name(),'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'torch':torch.__version__,'scope':'Synthetic number/chart reporting; not general reasoning or general VLM evaluation.'}
    (output/'evaluation.json').write_text(json.dumps(report,indent=2)); print('Saved results:',output/'evaluation.json',flush=True)
