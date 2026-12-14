"""Test OCR-conditioned ChartQA prompts against the same cached baseline charts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from omnimind.realworld_core import ocr_lines
from omnimind.realworld_worker import ocr_engine, vlm_answer, vlm_load
from research.realworld_finetune import score


def comparisons(fixtures, baseline):
    for name, section in (('selection','chart_val'),('test','chart_test')):
        folder = fixtures/section
        matching = {row['row']:row for row in json.loads((folder/'samples.json').read_text(encoding='utf-8'))}
        rows = []
        for reference in baseline[name]['512']['rows']:
            row = matching[reference['row']]
            if row['sha256'] != reference['sha256'] or hashlib.sha256((folder/row['file']).read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('Chart image differs from the baseline evidence.')
            rows.append((folder/row['file'],row,reference))
        yield name, rows


def extract(rows):
    engine = ocr_engine()
    evidence = {}
    for _,chart_rows in rows:
        for path,row,_ in chart_rows:
            started = time.perf_counter()
            with Image.open(path) as image:
                lines = ocr_lines(image.convert('RGB'),engine)
            snippets = [line['text'].strip().replace('\n',' ') for line in lines
                        if line['score'] >= .6 and line['text'].strip()]
            evidence[row['sha256']] = {'text':' | '.join(dict.fromkeys(snippets))[:450],
                                        'ocr_ms':(time.perf_counter()-started)*1000}
    return evidence


def measure(rows, evidence, processor, model):
    outputs = []
    for path,row,reference in rows:
        details = evidence[row['sha256']]
        prompt = 'Answer the chart question briefly. Question: '+row['query']
        if details['text']:
            prompt += '\nVisible text from OCR (may be inaccurate): '+details['text']
            prompt += '\nUse the chart to check the text. Return only the short answer.'
        started = time.perf_counter()
        with Image.open(path) as image:
            answer = vlm_answer(processor,model,image.convert('RGB'),prompt,48)
        outputs.append({'row':row['row'],'sha256':row['sha256'],'answer':answer,
                        **score(answer,row['label'],'chartqa'),'baseline_exact':reference['exact'],
                        'baseline_relaxed':reference['relaxed'],'total_ms':details['ocr_ms']+(time.perf_counter()-started)*1000})
        if len(outputs)%4==0:
            print(f'Chart candidates {len(outputs)}/{len(rows)}',flush=True)
    return {'n':len(outputs), **{key:sum(x[key] for x in outputs)/len(outputs)
                                 for key in ('exact','relaxed','baseline_exact','baseline_relaxed','total_ms')},'rows':outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('ocr_file',type=Path)
    parser.add_argument('--output',type=Path,help='Write measurements using previously saved OCR')
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding='utf-8'))
    rows = dict(comparisons(args.fixtures,baseline))
    if args.output is None:
        with args.ocr_file.open('x',encoding='utf-8') as stream:
            json.dump(extract(rows.items()),stream,indent=2,ensure_ascii=False)
        return
    evidence = json.loads(args.ocr_file.read_text(encoding='utf-8'))
    processor, model = vlm_load('chartqa',longest_edge=512)
    selection = measure(rows['selection'], evidence, processor, model)
    promote = (selection['relaxed'],selection['exact']) > (selection['baseline_relaxed'],selection['baseline_exact'])
    print('Selection:',{key:value for key,value in selection.items() if key!='rows'},flush=True)
    result = {'selection':selection,'selected_on_validation':promote}
    if promote:
        result['heldout'] = measure(rows['test'], evidence, processor, model)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False)


if __name__ == '__main__':
    main()
