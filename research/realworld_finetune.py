"""GPU-only real-data LoRA/QLoRA recipes. Run separately in Kaggle.
SQuAD: context-grounded QA, ChartQA: real chart questions, TextVQA: scene-text QA.
No downloaded dataset or weights are bundled. Validation picks epoch, test is final.
"""
import argparse,hashlib,json,random,collections,time,os
from pathlib import Path
from omnimind.realworld_core import normalize,qa_metrics
from omnimind.realworld_worker import QWEN,QREV,VLM,VREV,QA_SYSTEM,qa_user

def group_id(row,task):
    if task=='squad': return row['title']
    if task=='textvqa': return str(row['image_id'])
    im=row['image'].convert('RGB'); return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def dataset_rows(task,train_n,val_n,test_n,seed,image_edge=512):
    from datasets import Image as DatasetImage, load_dataset
    name={'squad':'rajpurkar/squad','chartqa':'HuggingFaceM4/ChartQA','textvqa':'lmms-lab-encoder/textvqa'}[task]
    ds=load_dataset(name,streaming=True)
    if task != 'squad':
        ds = ds.cast_column('image', DatasetImage(decode=False))
    def pick(split,n,forbidden,skip=None):
        rows=[]; seen=set(); src=ds[split].shuffle(seed=seed,buffer_size=256)
        for row in src:
            if skip and not skip(row): continue
            if task != 'squad':
                from io import BytesIO
                from PIL import Image, ImageOps
                picture = row['image']
                with Image.open(BytesIO(picture['bytes']) if picture.get('bytes') else picture['path']) as src:
                    image = ImageOps.exif_transpose(src).convert('RGB')
                row = {**row, 'image':image}
            gid=group_id(row,task)
            if gid in forbidden: continue
            # At most one example per group for vision splits; SQuAD allows several questions per topic.
            if task!='squad' and gid in seen: continue
            seen.add(gid)
            if task=='squad':
                refs=list(row['answers']['text']); item={'id':row['id'],'group':gid,'question':row['question'],'context':row['context'],'refs':refs}
            else:
                refs=list(row['label'] if task=='chartqa' else row['answers']); im=row['image']; im.thumbnail((image_edge,image_edge)); item={'group':gid,'question':row['query'] if task=='chartqa' else row['question'],'image':im,'refs':refs}
            if not refs or not any(str(x).strip() for x in refs): continue
            rows.append(item)
            if len(rows)>=n: break
        if len(rows)<n: raise RuntimeError(f'Only {len(rows)} distinct eligible examples in {split}; reduce requested sample count')
        return rows,{r['group'] for r in rows}
    if task=='squad':
        test,tg=pick('validation',test_n,set()); val,vg=pick('train',val_n,tg); train,trg=pick('train',train_n,tg|vg)
    elif task=='chartqa':
        test,tg=pick('test',test_n,set()); val,vg=pick('val',val_n,tg); train,trg=pick('train',train_n,tg|vg)
    else:
        # TextVQA test labels are not public. Hold out official validation for final evaluation.
        test,tg=pick('validation',test_n,set()); val,vg=pick('train',val_n,tg); train,trg=pick('train',train_n,tg|vg)
    assert not (tg&vg or tg&trg or vg&trg)
    return name,train,val,test

def score(pred,refs,task):
    m=qa_metrics(pred,refs)
    if task=='chartqa':
        # Strict normalized match and common ChartQA numeric 5% tolerance; nonnumeric uses text equality.
        def num(s):
            s=str(s).strip().replace(',',''); return float(s[:-1])/100 if s.endswith('%') else float(s)
        strict=relaxed=0.
        for ref in refs:
            try:
                b=num(ref)
            except (TypeError,ValueError):
                exact=float(normalize(pred)==normalize(ref)); strict=max(strict,exact); relaxed=max(relaxed,exact); continue
            try: x=num(pred)
            except (TypeError,ValueError): continue
            strict=max(strict,float(x==b)); relaxed=max(relaxed,float(abs(x-b)<=.05*abs(b) if b else x==b))
        m['exact']=strict; m['relaxed']=relaxed
    if task=='textvqa':
        # Leave-one-annotator-out VQA score, normalization approximated by normalize().
        p=normalize(pred); rr=[normalize(x) for x in refs]; m['vqa_consensus']=sum(min(1,sum(p==x for j,x in enumerate(rr) if j!=i)/3) for i in range(len(rr)))/len(rr)
    return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=['squad','chartqa','textvqa'],required=True); p.add_argument('--epochs',type=int,default=2); p.add_argument('--train',type=int,default=600); p.add_argument('--validation',type=int,default=60); p.add_argument('--test',type=int,default=100); p.add_argument('--qlora',action='store_true'); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path)
    p.add_argument('--image-edge', type=int, choices=(512,768,1024), default=512)
    p.add_argument('--init-run', type=Path, help='Continue a compatible prior LoRA adapter and evaluate it as the baseline.')
    a=p.parse_args()
    if min(a.epochs,a.train,a.validation,a.test)<1 or (a.qlora and a.task!='squad'): p.error('Positive sizes required; QLoRA only for SQuAD')
    out=a.output or Path('realworld_runs')/a.task
    if (out/'evaluation.json').exists(): raise SystemExit('Use a fresh output directory')
    import torch
    from transformers import AutoTokenizer,AutoProcessor,AutoModelForCausalLM,AutoModelForImageTextToText,BitsAndBytesConfig
    from peft import LoraConfig,PeftModel,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict,prepare_model_for_kbit_training
    from omnimind.adapter_store import validate_run
    if not torch.cuda.is_available(): raise SystemExit('Use Kaggle CUDA GPU')
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed); torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(2); dtype=torch.float16 if torch.cuda.get_device_capability(0)[0]<8 else torch.bfloat16
    model_id,revision=(QWEN,QREV) if a.task=='squad' else (VLM,VREV)
    ds,train,val,test=dataset_rows(a.task,a.train,a.validation,a.test,a.seed,a.image_edge); print('Split:',ds,len(train),len(val),len(test),flush=True)
    kwargs=dict(revision=revision,trust_remote_code=False,torch_dtype=dtype,device_map={'':0},attn_implementation='sdpa',use_safetensors=True)
    if a.qlora: kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    if a.task=='squad':
        proc=AutoTokenizer.from_pretrained(model_id,revision=revision); base=AutoModelForCausalLM.from_pretrained(model_id,**kwargs); decoder=proc
    else:
        proc=AutoProcessor.from_pretrained(model_id,revision=revision,size={'longest_edge':a.image_edge}); base=AutoModelForImageTextToText.from_pretrained(model_id,**kwargs); decoder=proc.tokenizer
    def encode(row,training=False):
        target=str(collections.Counter(row['refs']).most_common(1)[0][0])
        if a.task=='squad':
            msgs=[{'role':'system','content':QA_SYSTEM},{'role':'user','content':qa_user(row['question'],row['context'])}]
            def enc(msgs,gen): return proc(proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=gen),return_tensors='pt',add_special_tokens=False)
            assistant={'role':'assistant','content':target}
        else:
            prefix='Answer the chart question briefly. Question: ' if a.task=='chartqa' else 'Answer the image question briefly. Question: '
            msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prefix+row['question']}]}]
            def enc(msgs,gen): return proc(text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=gen),images=[row['image']],return_tensors='pt')
            assistant={'role':'assistant','content':[{'type':'text','text':target}]}
        pre=enc(msgs,True)
        if not training: return pre
        full=enc(msgs+[assistant],False); n=pre['input_ids'].shape[1]
        if not torch.equal(pre['input_ids'],full['input_ids'][:,:n]): raise RuntimeError('Answer-only token prefix mismatch')
        labels=full['input_ids'].clone(); labels[:,:n]=-100; labels[full['attention_mask']==0]=-100
        if not (labels!=-100).any(): raise RuntimeError('Empty answer labels')
        full['labels']=labels; return full
    def move(batch): return {k:v.to('cuda:0') for k,v in batch.items()}
    def eval_rows(model,rows,keep=False):
        model.eval(); model.config.use_cache=True; results=[]; start=time.perf_counter()
        with torch.inference_mode():
            for r in rows:
                b=move(encode(r)); n=b['input_ids'].shape[1]; z=model.generate(**b,max_new_tokens=48,do_sample=False); pred=decoder.decode(z[0,n:],skip_special_tokens=True).strip(); m=score(pred,r['refs'],a.task)
                results.append({'group':r['group'],'question':r['question'],'pred':pred,'references':r['refs'],**m})
        keys=score('',rows[0]['refs'],a.task); result={k:sum(r[k] for r in results)/len(results) for k in keys}; result.update(n=len(rows),seconds=time.perf_counter()-start)
        if keep: result['examples']=results
        return result
    # Baseline on held-out test is not used to select model or hyperparameters.
    if a.qlora: base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    initial = validate_run(a.init_run,a.task,model_id,revision)[0] if a.init_run else None
    if initial:
        model = PeftModel.from_pretrained(base, str(initial), is_trainable=True, local_files_only=True)
        before=eval_rows(model,test,True)
    else:
        before=eval_rows(base,test,True)
    print('Before:',{k:v for k,v in before.items() if k!='examples'},flush=True)
    if a.task=='squad': targets=['q_proj','k_proj','v_proj','o_proj']
    else:
        groups={'vision':[],'connector':[],'language':[]}
        for name,mod in base.named_modules():
            if not isinstance(mod,torch.nn.Linear): continue
            parts=name.split('.'); attn=name.endswith(('q_proj','k_proj','v_proj','o_proj','out_proj'))
            if 'connector' in parts: groups['connector'].append(name)
            elif 'vision_model' in parts and attn: groups['vision'].append(name)
            elif ('text_model' in parts or 'language_model' in parts) and attn: groups['language'].append(name)
        if not all(groups.values()): raise RuntimeError('Vision/connector/language targets missing')
        targets=sum(groups.values(),[])
    if not initial:
        model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets))
    model.print_trainable_parameters()
    params=[v for v in model.parameters() if v.requires_grad]; opt=torch.optim.AdamW(params,lr=1e-4); scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16); history=[]; best=-1.; best_state=None; best_epoch=0; key='vqa_consensus' if a.task=='textvqa' else 'relaxed' if a.task=='chartqa' else 'f1'; out.mkdir(parents=True,exist_ok=True)
    for ep in range(a.epochs):
        model.train(); model.config.use_cache=False; order=list(range(len(train))); random.Random(a.seed+ep).shuffle(order); losses=[]; opt.zero_grad(set_to_none=True)
        for i,j in enumerate(order):
            b=move(encode(train[j],True)); denom=min(4,len(order)-(i//4)*4)
            with torch.autocast('cuda',dtype=dtype): loss=model(**b).loss
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            scaler.scale(loss/denom).backward(); losses.append(float(loss.detach()))
            if (i+1)%4==0 or i+1==len(order):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params,1.); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if (i+1)%40==0: print(f'Epoch {ep+1} {i+1}/{len(order)} loss {sum(losses[-40:])/len(losses[-40:]):.4f}',flush=True)
        v=eval_rows(model,val); row={'epoch':ep+1,'train_loss':sum(losses)/len(losses),'validation':v}; history.append(row); print(row,flush=True)
        if v[key]>best:
            best=v[key]; best_epoch=ep+1; best_state={k:t.detach().cpu().clone() for k,t in get_peft_model_state_dict(model).items()}
            model.save_pretrained(out/'adapter',safe_serialization=True); proc.save_pretrained(out/'adapter')
        (out/'progress.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    set_peft_model_state_dict(model,best_state); model.eval(); after=eval_rows(model,test,True)
    model.save_pretrained(out/'adapter',safe_serialization=True); proc.save_pretrained(out/'adapter')
    report={'task':a.task,'dataset':ds,'model':model_id,'revision':revision,'method':'QLoRA' if a.qlora else 'LoRA','train':len(train),'validation':len(val),'test':len(test),'best_epoch':best_epoch,'selection_metric':key,'before':{k:v for k,v in before.items() if k!='examples'},'after':{k:v for k,v in after.items() if k!='examples'},'examples':{'before':before['examples'],'after':after['examples']},'history':history,'group_counts':{'train':len(set(r['group'] for r in train)),'val':len(set(r['group'] for r in val)),'test':len(set(r['group'] for r in test))},'peak_cuda_bytes':torch.cuda.max_memory_allocated(0),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'scope':'Sampled public data; held-out exact groups, not full official benchmark; base pretraining contamination unknown; no guarantee of improvement.'}
    report.update(seed=a.seed,image_edge=a.image_edge,baseline='imported adapter' if initial else 'pretrained base')
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8'); print('Saved:',out/'evaluation.json',flush=True)
if __name__=='__main__': main()
