"""SmolVLM image+text LoRA SFT recipe. Requires CUDA and network.
Run: python -m research.finetune_vlm --epochs 1 --train-limit 80 --eval-limit 20
"""
import argparse
from pathlib import Path
import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import LoraConfig,get_peft_model
from .cloud_common import pairs,answer,gpu,train_steps,evaluate,save_report
from omnimind.vision import chart

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='HuggingFaceTB/SmolVLM-256M-Instruct'); p.add_argument('--revision',default='main'); p.add_argument('--output',type=Path,default=Path('cloud_runs/smolvlm')); p.add_argument('--epochs',type=int,default=1); p.add_argument('--train-limit',type=int,default=80); p.add_argument('--eval-limit',type=int,default=20); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); dtype=gpu(a.seed); a.output.mkdir(parents=True,exist_ok=True)
    tr,te=pairs(a.seed); tr=tr[:max(1,a.train_limit)]; te=te[:max(1,a.eval_limit)]; proc=AutoProcessor.from_pretrained(a.model,revision=a.revision,trust_remote_code=False); model=AutoModelForImageTextToText.from_pretrained(a.model,revision=a.revision,trust_remote_code=False,torch_dtype=dtype,device_map={'':0},attn_implementation='sdpa')
    def msgs(): return [{'role':'user','content':[{'type':'image'},{'type':'text','text':'Read the two bar values. Return only JSON with integer sum, integer largest and parity (even or odd).'}]}]
    def encode(x,y): return proc(text=proc.apply_chat_template(msgs(),tokenize=False,add_generation_prompt=True),images=[chart(x,y)],return_tensors='pt')
    def collate(row):
        x,y=row; pref=encode(x,y); full=proc(text=proc.apply_chat_template(msgs()+[{'role':'assistant','content':[{'type':'text','text':answer(x,y)}]}],tokenize=False,add_generation_prompt=False),images=[chart(x,y)],return_tensors='pt'); n=pref['input_ids'].shape[1]
        if not torch.equal(full['input_ids'][:,:n],pref['input_ids']): raise RuntimeError('Chat prefix mismatch; inspect processor template')
        labels=full['input_ids'].clone(); labels[:,:n]=-100; full['labels']=labels; return full
    before=evaluate(model,te,encode,lambda x:proc.tokenizer.decode(x,skip_special_tokens=True));
    # Only language attention is adapted. Avoid accidentally adapting the vision tower.
    candidates=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and ('text_model' in n or 'language_model' in n) and n.endswith(('q_proj','v_proj'))]
    if not candidates: raise RuntimeError('No expected language attention projections found; inspect model architecture')
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=candidates)); model.print_trainable_parameters()
    hist=train_steps(model,tr,collate,a.epochs,1e-4); after=evaluate(model,te,encode,lambda x:proc.tokenizer.decode(x,skip_special_tokens=True)); model.save_pretrained(a.output/'adapter',safe_serialization=True); proc.save_pretrained(a.output/'adapter'); save_report(a.output,a.model,model,hist,before,after,tr,te,a.seed,'VLM language-attention LoRA')
if __name__=='__main__':main()
