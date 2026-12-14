"""Compare the imported ChartQA adapter at fixed processor resolutions on real charts."""

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from omnimind.realworld_worker import vlm_answer, vlm_load
from research.realworld_finetune import score


def distinct_images(folder, excluded):
    rows = json.loads((folder/'samples.json').read_text(encoding='utf-8'))
    selected = []
    for row in rows:
        if row['sha256'] in excluded:
            continue
        excluded.add(row['sha256'])
        selected.append(row)
    return selected


def measure(folder, rows, processor, model, edge):
    processor.image_processor.size = {'longest_edge':edge}
    results = []
    for row in rows:
        started = time.perf_counter()
        with Image.open(folder/row['file']) as source:
            answer = vlm_answer(processor,model,source.convert('RGB'),
                                'Answer the chart question briefly. Question: '+row['query'],48)
        metrics = score(answer,row['label'],'chartqa')
        results.append({'row':row['row'],'sha256':row['sha256'],'answer':answer,
                        'latency_ms':(time.perf_counter()-started)*1000,**metrics})
        if len(results) % 4 == 0:
            print(f'{folder.name} {edge}px {len(results)}/{len(rows)}',flush=True)
    return {'n':len(results), **{key:sum(item[key] for item in results)/len(results)
                                for key in ('exact','relaxed','f1','latency_ms')}, 'rows':results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation',type=Path)
    parser.add_argument('heldout',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--selection-limit',type=int)
    parser.add_argument('--test-limit',type=int)
    parser.add_argument('--precision',choices=('fp16','fp32'),default='fp32')
    parser.add_argument('--candidate-edge',type=int,choices=(768,1024),default=768)
    parser.add_argument('--baseline-evidence',type=Path,
                        help='Reuse a completed baseline on identical sample IDs and precision.')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    seen = set()
    val = distinct_images(args.validation, seen)
    test = distinct_images(args.heldout, seen)
    def pick(rows,limit):
        return [rows[i*len(rows)//limit] for i in range(limit)] if limit and 0<limit<len(rows) else rows
    val,test = pick(val,args.selection_limit),pick(test,args.test_limit)
    cached = (json.loads(args.baseline_evidence.read_text(encoding='utf-8'))
              if args.baseline_evidence else None)
    processor, model = vlm_load('chartqa',precision=args.precision)
    baseline = processor.image_processor.size['longest_edge']
    candidates = (baseline,args.candidate_edge)
    def trial(section, folder, rows, edge):
        if cached and edge == baseline:
            previous = cached[section][str(edge)]
            prior_ids = [(row['row'],row['sha256']) for row in previous['rows']]
            if cached['model_precision'] != args.precision.upper()+' CPU' or prior_ids != [(row['row'],row['sha256']) for row in rows]:
                raise ValueError('Cached baseline differs in precision or evaluation rows.')
            return previous
        return measure(folder,rows,processor,model,edge)
    selection = {}
    for edge in dict.fromkeys(candidates):
        selection[edge] = trial('selection',args.validation,val,edge)
        print('selection',edge,{k:v for k,v in selection[edge].items() if k!='rows'},flush=True)
    best = max(selection,key=lambda edge:(selection[edge]['relaxed'],selection[edge]['exact']))
    evaluation = {}
    for edge in dict.fromkeys((baseline, best)):
        evaluation[edge] = trial('test',args.heldout,test,edge)
        print('held out',edge,{k:v for k,v in evaluation[edge].items() if k!='rows'},flush=True)
    report = {'dataset':'HuggingFaceM4/ChartQA official val and test, first question per distinct sampled chart',
              'model_precision':args.precision.upper()+' CPU', 'selection':selection, 'selected_edge':best, 'test':evaluation}
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
