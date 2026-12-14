"""Actual answer-only LoRA / QLoRA SFT recipe. Requires CUDA and network.
Run: python -m research.finetune_qwen --epochs 2 --train-limit 180 --eval-limit 40
"""
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,TaskType
from .cloud_common import pairs,answer,gpu,train_steps,evaluate,save_report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--revision',default='main'); p.add_argument('--output',type=Path,default=Path('cloud_runs/qwen')); p.add_argument('--epochs',type=int,default=2); p.add_argument('--train-limit',type=int,default=180); p.add_argument('--eval-limit',type=int,default=40); p.add_argument('--seed',type=int,default=42); p.add_argument('--qlora',action='store_true'); a=p.parse_args(); dtype=gpu(a.seed); a.output.mkdir(parents=True,exist_ok=True)
    tr,te=pairs(a.seed); tr=tr[:max(1,a.train_limit)]; te=te[:max(1,a.eval_limit)]; tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False); tok.pad_token=tok.eos_token
    config={'revision':a.revision,'trust_remote_code':False,'torch_dtype':dtype,'device_map':{'':0}}
    if a.qlora: config['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(a.model,**config)
    def messages(x,y): return [{'role':'system','content':'Return only a JSON object with integer sum, integer largest, and parity (even or odd).'}, {'role':'user','content':f'The two observed bar values are {x} and {y}. Compute the report.'}]
    def encode(x,y): return tok(tok.apply_chat_template(messages(x,y),tokenize=False,add_generation_prompt=True),return_tensors='pt',add_special_tokens=False)
    def collate(row):
        x,y=row; pref=encode(x,y); full=tok(tok.apply_chat_template(messages(x,y)+[{'role':'assistant','content':answer(x,y)}],tokenize=False,add_generation_prompt=False),return_tensors='pt',add_special_tokens=False)
        n=pref['input_ids'].shape[1]
        if not torch.equal(full['input_ids'][:,:n],pref['input_ids']): raise RuntimeError('Chat prefix mismatch; inspect tokenizer template')
        labels=full['input_ids'].clone(); labels[:,:n]=-100; full['labels']=labels; return full
    before=evaluate(model,te,encode,lambda x:tok.decode(x,skip_special_tokens=True));
    if a.qlora: model=prepare_model_for_kbit_training(model)
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'])); model.print_trainable_parameters()
    hist=train_steps(model,tr,collate,a.epochs,2e-4); after=evaluate(model,te,encode,lambda x:tok.decode(x,skip_special_tokens=True)); model.save_pretrained(a.output/'adapter',safe_serialization=True); tok.save_pretrained(a.output/'adapter'); save_report(a.output,a.model,model,hist,before,after,tr,te,a.seed,'QLoRA NF4' if a.qlora else 'LoRA')
if __name__=='__main__':main()
