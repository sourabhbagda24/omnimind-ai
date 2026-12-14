"""Exercise a running v5 server with local public-dataset fixtures over HTTP."""

import argparse
import base64
import io
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from omnimind.realworld_core import qa_metrics
from research.realworld_finetune import score


def pdf_bytes(text):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    def literal(value):
        return value.replace('\\','\\\\').replace('(','\\(').replace(')','\\)')

    writer = PdfWriter()
    page = writer.add_blank_page(width=612,height=792)
    font = DictionaryObject({NameObject('/Type'):NameObject('/Font'),
                             NameObject('/Subtype'):NameObject('/Type1'),
                             NameObject('/BaseFont'):NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):font})})
    content = DecodedStreamObject()
    content.set_data(('BT /F1 10 Tf 36 720 Td ('+literal(text)+') Tj ET').encode('latin-1',errors='replace'))
    page[NameObject('/Contents')] = writer._add_object(content)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


def test(base, fixtures, output, heavy, repeats=0, photo_backend='onnx_resnet20', tasks=None):
    checks = {}

    def log(name, body, verify, expected=200, stream=True):
        start = time.perf_counter()
        path = 'stream' if stream else 'run'
        req = urllib.request.Request(base+'/real-world/api/'+path,
                                     data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=240) as response:
                first_token_ms = None
                if stream:
                    events = []
                    for line in response:
                        event = json.loads(line)
                        if first_token_ms is None and event['type']=='token' and event['data'].strip():
                            first_token_ms = (time.perf_counter()-start)*1000
                        events.append(event)
                    end = events[-1]
                    status = end['data'].get('status',200)
                    value = end['data'].get('result',end['data'])
                    tokens = ''.join(event['data'] for event in events if event['type']=='token')
                    cached = end['data'].get('cache_hit',False)
                else:
                    data = json.load(response)
                    status,value,tokens = response.status,data['result'],''
                    cached = data.get('cache_hit',False)
            passed = status==expected and verify(value,value.get('answer','') if cached else tokens)
            checks[name] = {'pass':passed,'status':status,'wall_ms':(time.perf_counter()-start)*1000,
                            'first_token_ms':first_token_ms,'text_fragments':tokens,
                            'result':value,'cache_hit':cached}
        except (OSError,ValueError,KeyError,IndexError) as exc:
            checks[name]={'pass':False,'detail':str(exc)}
        print(name, 'PASS' if checks[name]['pass'] else 'FAIL',flush=True)
        output.write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding='utf-8')

    def log_generation(name, request):
        log(name,request,lambda result,tokens: bool(tokens.strip()) and tokens.strip()==result.get('answer'))
        if repeats and checks[name]['pass']:
            expected = checks[name]['result']['answer']
            keys = [f'{name}_repeat_{i + 1}' for i in range(repeats)]
            for key in keys:
                log(key,request,lambda result,tokens: result.get('answer')==expected)
                checks[key]['pass'] &= checks[key].get('cache_hit',False)
            successful = [checks[key]['wall_ms'] for key in keys if checks[key]['pass']]
            if successful:
                checks[name]['repeat_median_ms'] = statistics.median(successful)

    def sample(group):
        return json.loads((fixtures/group/'samples.json').read_text(encoding='utf-8'))[0]

    def file_request(group,row,extension):
        data=(fixtures/group/row['file']).read_bytes()
        return {'file':base64.b64encode(data).decode(),'filename':'sample.'+extension}

    photo=sample('photo_test')
    photo_input={'task':'photo',**file_request('photo_test',photo,'png')}
    for pass_name in ('first','repeat'):
        log('photo_'+pass_name,photo_input,lambda result,tokens: result.get('backend')==photo_backend)
    checks['photo_label']={'row':photo['row'],'class_index':photo['label']}
    row=sample('squad_test')
    pdf=base64.b64encode(pdf_bytes(row['context'])).decode()
    log('pdf_text',{'task':'ocr','file':pdf,'filename':'source.pdf'},
        lambda result,tokens: row['context'][:35] in result.get('text',''))
    scene=sample('textvqa_test')
    scene_request={'task':'textvqa','question':scene['question'],**file_request('textvqa_test',scene,'jpg')}
    with urllib.request.urlopen(base+'/real-world/api/status',timeout=15) as registry:
        textvqa = json.load(registry)['textvqa']['status']
    if textvqa == 'not_trained':
        log('missing_textvqa',scene_request,lambda result,tokens: 'adapter first' in result.get('detail',''),422)
    elif heavy and (tasks is None or 'textvqa' in tasks):
        log_generation('textvqa_stream',scene_request)
        if checks['textvqa_stream']['pass']:
            checks['textvqa_stream']['quality']=score(checks['textvqa_stream']['result']['answer'],scene['answers'],'textvqa')
    else:
        checks['textvqa_registry']={'pass':textvqa=='files_present_not_live_verified','status':textvqa}
    if heavy and (tasks is None or 'squad' in tasks):
        log_generation('squad_stream',{'task':'qa','backend':'squad','text':row['context'],'question':row['question']})
        if checks['squad_stream']['pass']:
            checks['squad_stream']['quality']=qa_metrics(checks['squad_stream']['result']['answer'],row['answers']['text'])
    if heavy and (tasks is None or 'chartqa' in tasks):
        chart=sample('chart_test')
        log_generation('chart_stream',{'task':'chartqa','question':chart['query'],**file_request('chart_test',chart,'png')})
        if checks['chart_stream']['pass']:
            checks['chart_stream']['quality']=score(checks['chart_stream']['result']['answer'],chart['label'],'chartqa')
    output.write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding='utf-8')
    return all(item.get('pass',True) for item in checks.values())


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixtures',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--base',default='http://127.0.0.1:8000')
    p.add_argument('--heavy',action='store_true')
    p.add_argument('--repeats',type=int,default=0,help='Verify this many cache hits per heavyweight request')
    p.add_argument('--photo-backend',default='onnx_resnet20')
    p.add_argument('--tasks',nargs='+',choices=('squad','chartqa','textvqa'),help='Heavyweight tasks to run with --heavy')
    args=p.parse_args()
    raise SystemExit(not test(args.base.rstrip('/'),args.fixtures,args.output,args.heavy,args.repeats,args.photo_backend,args.tasks))
