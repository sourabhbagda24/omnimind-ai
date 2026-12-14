"""Isolated, single-model CPU inference for the saved Kaggle adapters."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'qwen': ('qwen-qlora', 'Qwen/Qwen2.5-0.5B-Instruct'),
          'vlm': ('vlm-v2', 'HuggingFaceTB/SmolVLM-256M-Instruct')}
VLM_PROMPT = ('Read the heights of bar A (left) and bar B (right) from the vertical scale. '
              'Each is an integer from 0 to 19. Return only JSON with keys a and b, in that order. '
              'Do not add or calculate anything.')
QWEN_SYSTEM = 'Return only a JSON object with integer sum, integer largest, and parity (even or odd).'


def metadata(kind, root=ROOT):
    folder, expected = MODELS[kind]
    run = root / 'cloud_runs' / folder
    adapter = run / 'adapter'
    for p in (run/'evaluation.json', adapter/'adapter_config.json', adapter/'adapter_model.safetensors', adapter/'tokenizer_config.json'):
        if not p.is_file() or not p.stat().st_size:
            raise ValueError('Missing or empty model file: ' + str(p.relative_to(root)))
    if kind == 'vlm' and not (adapter/'preprocessor_config.json').is_file():
        raise ValueError('Missing VLM preprocessor_config.json')
    report = json.loads((run/'evaluation.json').read_text(encoding='utf-8'))
    config = json.loads((adapter/'adapter_config.json').read_text(encoding='utf-8'))
    if report.get('model') != expected or config.get('base_model_name_or_path') != expected:
        raise ValueError('Saved adapter and evaluation report must match the expected model.')
    if config.get('peft_type') != 'LORA':
        raise ValueError('Expected a LoRA adapter.')
    revision = report.get('revision') or config.get('revision')
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('No immutable model revision in the saved report; inspect the Kaggle evaluation.json.')
    if report.get('smoke') is True:
        raise ValueError('Smoke-test VLM adapter is not the full training result.')
    return adapter, expected, revision, report


def arithmetic(a, b):
    return {'sum': a+b, 'largest': max(a,b), 'parity': 'even' if (a+b)%2 == 0 else 'odd'}


def parse_result(kind, raw):
    # Exact JSON object, no code fences or silent correction.
    try:
        obj = json.loads(raw.strip())
        if not isinstance(obj, dict):
            return None
        if kind == 'qwen':
            if (set(obj) == {'sum','largest','parity'} and type(obj['sum']) is int and
                type(obj['largest']) is int and 0 <= obj['sum'] <= 38 and
                0 <= obj['largest'] <= 19 and obj['parity'] in ('even','odd')):
                return obj
        elif (set(obj) == {'a','b'} and all(type(obj[k]) is int and 0 <= obj[k] <= 19 for k in ('a','b'))):
            return obj
    except (ValueError, TypeError):
        pass
    return None


def result(kind, a, b, raw):
    parsed = parse_result(kind, raw)
    expected = arithmetic(a,b) if kind == 'qwen' else {'a':a,'b':b}
    report = parsed if kind == 'qwen' else (arithmetic(parsed['a'],parsed['b']) if parsed else None)
    return {'raw':raw, 'parsed':parsed, 'expected':expected, 'exact_match':parsed == expected,
            'generated_report':report, 'expected_report':arithmetic(a,b),
            'report_exact_match':report == arithmetic(a,b),
            'report_source':'neural generation' if kind == 'qwen' else 'deterministic arithmetic from VLM-predicted values only'}


def infer(kind, a, b, compare=False):
    adapter, model_id, revision, _ = metadata(kind)
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoProcessor, AutoModelForCausalLM, AutoModelForImageTextToText
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dtype = torch.float16 if kind == 'vlm' else torch.float32
    common = dict(revision=revision, trust_remote_code=False, torch_dtype=dtype,
                  low_cpu_mem_usage=True, use_safetensors=True, attn_implementation='sdpa')
    started = time.perf_counter()
    if kind == 'qwen':
        tok = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=False, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(model_id, **common)
        messages = [{'role':'system','content':QWEN_SYSTEM}, {'role':'user','content':f'The two observed bar values are {a} and {b}. Compute the report.'}]
        batch = tok(tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True),return_tensors='pt',add_special_tokens=False)
        decoder = tok
        max_tokens = 80
    else:
        from .vision import chart
        proc = AutoProcessor.from_pretrained(str(adapter), trust_remote_code=False, local_files_only=True, size={'longest_edge':512})
        base = AutoModelForImageTextToText.from_pretrained(model_id, local_files_only=True, **common)
        msgs = [{'role':'user','content':[{'type':'image'},{'type':'text','text':VLM_PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        batch = proc(text=text,images=[chart(a,b)],return_tensors='pt')
        decoder = proc.tokenizer
        max_tokens = 32
    # No 4-bit runtime dependency on the user's integrated-GPU Windows machine.
    # Qwen uses FP32; SmolVLM uses the locally verified FP16 configuration.
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache=True
    load_ms = round((time.perf_counter()-started)*1000,2)
    prefix = batch['input_ids'].shape[1]
    def generate():
        t = time.perf_counter()
        with torch.inference_mode():
            options = {'max_new_tokens': max_tokens, 'do_sample': False}
            if kind == 'qwen':
                options['pad_token_id'] = decoder.eos_token_id
            output = model.generate(**batch, **options)
        row = result(kind,a,b,decoder.decode(output[0,prefix:],skip_special_tokens=True))
        row['generation_ms'] = round((time.perf_counter()-t)*1000,2)
        return row
    if compare:
        with model.disable_adapter():
            before = generate()
    else:
        before = None
    return {'model':model_id,'revision':revision,'device':'CPU','dtype':str(dtype).replace('torch.',''),
            'load_ms':load_ms,'base':before,'adapted':generate(),
            'scope':'Synthetic values 0–19. QLoRA-trained adapter on FP32 base, not 4-bit CPU inference.' if kind=='qwen' else 'Original synthetic chart template only. SmolVLM FP16 CPU inference; not general image reasoning.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind',choices=MODELS)
    parser.add_argument('--a',type=int,default=3)
    parser.add_argument('--b',type=int,default=10)
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if not (0 <= args.a <= 19 and 0 <= args.b <= 19):
        parser.error('Use numbers from 0 to 19')
    if args.prepare:
        from huggingface_hub import snapshot_download
        _, model_id, rev, _ = metadata(args.kind)
        snapshot_download(model_id, revision=rev, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],max_workers=2)
        print('Prepared:',model_id,rev,flush=True)
    else:
        print('OMNI_RESULT='+json.dumps(infer(args.kind,args.a,args.b,args.compare)),flush=True)


if __name__=='__main__':
    main()
